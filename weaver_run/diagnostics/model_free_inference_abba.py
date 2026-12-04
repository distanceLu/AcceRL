"""Measure fixed-shape policy service on a saved EGL panel under a queue lease."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import signal
import subprocess
import sys
import time


def choose_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["prompt_length"]].setdefault(row["input_sha256"], row)
    group = max(groups.values(), key=len, default={})
    if len(group) < 4:
        raise ValueError("Need four distinct captured observations with the same prompt length")
    return list(group.values())[:4]


def contrast_schedule(blocks):
    return list("ABBA") * blocks


def drift(reference, result):
    import torch
    a, va = reference
    b, vb = result
    if a.shape != b.shape or va.shape != vb.shape:
        raise ValueError("Policy output shapes differ")
    if not all(torch.isfinite(t).all() for t in (a, b, va, vb)):
        raise ValueError("Nonfinite policy output")
    p, q = a.float().log_softmax(-1), b.float().log_softmax(-1)
    return dict(exact=torch.equal(a,b) and torch.equal(va,vb),
                kl_nats_per_token=float((p.exp()*(p-q)).sum(-1).mean()),
                top1_flip_fraction=float((a.argmax(-1)!=b.argmax(-1)).float().mean()),
                max_abs_logit=float((a.float()-b.float()).abs().max()),
                max_abs_value=float((va.float()-vb.float()).abs().max()))


def bookend(handle):
    if handle is None:
        return None
    import pynvml as nv
    return dict(unix_ns=time.time_ns(), board_W=nv.nvmlDeviceGetPowerUsage(handle)/1000,
                sm_MHz=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM),
                temp_C=nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU))


def contrast(arms, handle):
    import torch
    timings = []
    for phase in contrast_schedule(2):
        capture, batches = arms[phase]
        before = bookend(handle)
        start = time.perf_counter()
        for _ in range(2):
            for batch in batches:
                capture.replay(batch)
        torch.cuda.synchronize()
        dt = time.perf_counter()-start
        timings.append(dict(arm=phase, ms_per_chunk=1000*dt/8, ms_per_dispatch=1000*dt/(2*len(batches)),
                            before=before, after=bookend(handle)))
    med = {arm:statistics.median(t["ms_per_chunk"] for t in timings if t["arm"]==arm) for arm in arms}
    return dict(blocks=timings, median_ms_per_chunk=med, service_speedup_A_over_B=med["A"]/med["B"])


def run(plan):
    import torch
    from compiled_policy_inference import _CapturedForward, unpadded_action_layout
    from trainer_compile import compile_policy_trainer, compile_counters
    from weaver_run.diagnostics.fp8_kl_causal import _restore_role_model, _atomic_json, _hash_wire_inputs
    from weaver_run.diagnostics.model_free_cuda_parity import assets
    out = Path(plan["output"])/"inference_abba.json"
    _, payload, evidence = assets(plan)
    panel = torch.load(plan["panel"], map_location="cpu", weights_only=False, mmap=True)
    rows = choose_rows(panel["panel_samples"])
    model, _, _, recipe = _restore_role_model(payload, "bf16_fwd_fp8_bwd", "inference")
    inputs = [row["inputs"] for row in rows]
    for row,wire in zip(rows,inputs):
        if _hash_wire_inputs(wire) != row["input_sha256"] or not unpadded_action_layout(wire,model,wire["input_ids"].shape):
            raise ValueError("Expected verified unpadded real observation")
    handle = None
    power_error = None
    try:
        import pynvml as nv
        nv.nvmlInit()
        handle = nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"].encode())
        bookend(handle)
    except Exception as exc:
        power_error = repr(exc)
        handle = None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(scope="Isolated fixed-shape policy service; GPU inputs prepared, no Trainer, simulation, queue wait, sampling or IPC.",
                  git_commit=plan["git_commit"],checkpoint_sha256=evidence["checkpoint_sha256"],
                  benchmark=evidence["benchmark"],base=evidence["base"], panel_sha256=evidence["panel_sha256"],
                  panel_indices=[r["panel_index"] for r in rows], prompt_length=rows[0]["prompt_length"],
                  input_sha256=[r["input_sha256"] for r in rows], inference_recipe=recipe,
                  gpu=os.environ["CUDA_VISIBLE_DEVICES"], power_bookend_error=power_error, comparisons={})
    _atomic_json(out,report)
    with torch.inference_mode():
        batches = {size:[model.prepare_inputs_batch(inputs[i:i+size]) for i in range(0,4,size)]
                   for size in (1,2)}

        def collect(fn, batch_list):
            pairs = [fn(batch) for batch in batch_list]
            return tuple(torch.cat(group).cpu() for group in zip(*pairs))

        def capture(size):
            return _CapturedForward(model,batches[size][0],"full_logits_value","elided_all_valid")

        original = {size:collect(model,batch_list) for size,batch_list in batches.items()}
        base = capture(1)
        base_arm = base,batches[1]
        report["B1_graph_to_eager"] = drift(original[1],collect(base.replay,batches[1]))
        if not report["B1_graph_to_eager"]["exact"]:
            _atomic_json(out,report)
            raise ValueError("Production B1 graph failed eager oracle")
        candidate = capture(2)
        outputs = collect(candidate.replay,batches[2])
        report["comparisons"]["graph_B1_vs_graph_B2"] = dict(to_same_batch_eager=drift(original[2],outputs),
            to_single_request_eager=drift(original[1],outputs),timing=contrast({"A":base_arm,"B":(candidate,batches[2])},handle))
        _atomic_json(out,report)
        del candidate
        before = compile_counters()
        t0 = time.perf_counter()
        compiled = compile_policy_trainer(model,enabled=True,dynamic=False)
        # The shared block-registration helper sets trainer TF32. Match the production inference math before lazy execution.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not compiled["compiled"] or not compiled["llama_layers"]:
            raise RuntimeError("No decoder blocks compiled")
        # Warm the compilation outside CUDA graph capture.
        eager = collect(model,batches[1])
        candidate = capture(1)
        outputs = collect(candidate.replay,batches[1])
        counters = {k:v-before[k] for k,v in compile_counters().items()}
        if counters["unique_graphs"] <= 0:
            raise RuntimeError("No observed inference compiler graphs")
        report["comparisons"]["graph_B1_vs_inductor_graph_B1"] = dict(
            compiler=compiled, counters=counters, compile_warm_capture_s=time.perf_counter()-t0,
            to_compiled_eager=drift(eager,outputs), to_single_request_eager=drift(original[1],outputs),
            timing=contrast({"A":base_arm,"B":(candidate,batches[1])},handle))
    report["complete"] = True
    _atomic_json(out,report)


def run_limited(argv, seconds):
    process = subprocess.Popen(argv, start_new_session=True)
    try:
        return process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        # Inductor worker processes can retain device and file handles.
        os.killpg(process.pid, signal.SIGTERM)
        time.sleep(1)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return 124


def run_both(plan_path, plan):
    from fp8_kl_causal import _atomic_json
    root = Path(plan["output"])
    deadline = time.monotonic()+plan["queue_seconds"]-15
    parity = [sys.executable,str(Path(__file__).with_name("model_free_cuda_parity.py")),"run","--plan",str(plan_path)]
    numeric_code = run_limited(parity, min(350, deadline-time.monotonic()))
    inference_code = run_limited([sys.executable,__file__,"inference","--plan",str(plan_path)],
                                 max(1,deadline-time.monotonic()))
    receipts = {}
    for key, file in (("numeric_parity","numeric_parity.json"), ("inference_abba","inference_abba.json")):
        if (root/file).exists():
            receipts[key] = json.loads((root/file).read_bytes())
    valid = (numeric_code==0 and inference_code==0 and receipts.get("numeric_parity",{}).get("passed")
             and receipts.get("inference_abba",{}).get("complete"))
    _atomic_json(root/"result.json",dict(passed=bool(valid),numeric_exit=numeric_code,inference_exit=inference_code,
                                         git_commit=plan["git_commit"],files=list(receipts)))
    if not valid:
        raise RuntimeError("Paired diagnostics incomplete; see the independent section receipts")


def main():
    import torch
    from fp8_kl_causal import _setup_sys_path, _configure_cache_env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["run","inference"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--validate-only",action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    _setup_sys_path(Path(plan["repo_root"]))
    if args.validate_only:
        from weaver_run.diagnostics.model_free_cuda_parity import assets
        _, _, evidence = assets(plan)
        panel = torch.load(plan["panel"], map_location="cpu", weights_only=False, mmap=True)
        chosen = choose_rows(panel["panel_samples"])
        print(json.dumps(dict(valid=True,cuda_initialized=torch.cuda.is_initialized(),assets=evidence,
                              inference_abba_indices=[r["panel_index"] for r in chosen])))
        return
    from weaver_run.reference_site.legacy_baseline import GPUS
    devices = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if not os.environ.get("EXPERIMENT_QUEUE_JOB_ID") or devices != list(GPUS):
        raise RuntimeError("Inference ABBA requires the official GPU4-7 queue lease")
    if args.mode == "run":
        run_both(args.plan,plan)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    _configure_cache_env(Path(plan["output"]), "inference_abba")
    torch.cuda.set_device(0)
    run(plan)


if __name__ == "__main__":
    main()
