"""Independent single-device paired numerical check under the official GPU4–7 lease."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import time


def diagnostic_plan(commit, runtime, root, sid):
    from weaver_run.diagnostics.fp8_kl_queue import DEFAULT_TRAJ1_CKPT
    panel = Path(DEFAULT_TRAJ1_CKPT).parents[4] / "fp8-kl-causal-20261202-a/panels/traj1_panel.pt"
    return dict(protocol="accerl_mf_cuda_parity_v1", git_commit=commit, repo_root=str(runtime),
                output=str(root), submission_id=sid, checkpoint=DEFAULT_TRAJ1_CKPT, panel=str(panel),
                panel_indices=[0, 20, 40, 60], layer_index=0, seed=261204, queue_seconds=600)


def compare(reference, candidate):
    import torch
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError("Tensor shape/dtype mismatch")
    a, b = reference.reshape(-1).float(), candidate.reshape(-1).float()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Nonfinite numerical parity tensor")
    delta = b-a
    norm_a, norm_b = float(a.norm()), float(b.norm())
    rel = float(delta.norm()) / max(norm_a, 1e-12)
    cosine = (float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30))
              if norm_a and norm_b else float(not norm_a and not norm_b))
    return dict(dtype=str(reference.dtype), shape=list(reference.shape), exact=torch.equal(reference, candidate),
                max_abs=float(delta.abs().max()), rel_l2=rel, cosine=cosine, reference_l2=norm_a,
                within_tolerance=rel <= .01 and cosine >= .999)


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def assets(plan):
    import torch
    from frozen_policy_eval import validate_checkpoint_payload
    from weaver_run.diagnostics.fp8_kl_causal import _hash_wire_inputs
    panel_path, ckpt = Path(plan["panel"]), Path(plan["checkpoint"])
    origin = json.loads((panel_path.parent.parent/"plan.json").read_bytes())
    if Path(origin["checkpoints"]["traj1"]).resolve() != ckpt.resolve():
        raise ValueError("Panel capture and probe checkpoints differ")
    panel = torch.load(panel_path, map_location="cpu", weights_only=False, mmap=True)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    meta = validate_checkpoint_payload(payload)
    if (panel["ckpt_key"] != "traj1" or meta["policy_step"] != 0 or not meta["args"]["use_bf16"]
            or not panel["renderers"] or any(r["backend"] != "egl" or "NVIDIA" not in r["actual"]["vendor"]
                                           for r in panel["renderers"])):
        raise ValueError("Expected captured traj1 P0 BF16 policy")
    samples = [panel["panel_samples"][i] for i in plan["panel_indices"]]
    for i, sample in zip(plan["panel_indices"], samples):
        if sample["panel_index"] != i or _hash_wire_inputs(sample["inputs"]) != sample["input_sha256"]:
            raise ValueError("Captured EGL sample identity mismatch")
    evidence = dict(checkpoint=str(ckpt), checkpoint_sha256=sha(ckpt), manifest_sha256=meta["manifest_sha256"],
                    training_run_id=meta["training_run_id"], panel=str(panel_path),
                    panel_sha256=sha(panel_path), policy_step=meta["policy_step"], base=meta["args"]["pretrained_checkpoint"],
                    benchmark=meta["args"]["benchmark"], renderers=panel["renderers"],
                    input_samples=[{k:s[k] for k in ("panel_index","task_id","phase","input_sha256")} for s in samples])
    return samples, payload, evidence


def capture_inputs(model, layer, samples, prefetch):
    import torch
    from model_free_micro_optimization import SelectedMicroH2D
    from weaver_run.diagnostics.fp8_kl_causal import _hash_wire_inputs
    hidden, values, hashes = [], [], []
    def capture(_, args):
        hidden.append(args[0][:, -32:, :].detach().clone().contiguous().cpu())
    hook = layer.mlp.register_forward_pre_hook(capture)
    mover = SelectedMicroH2D("cuda:0") if prefetch else None
    def stage(i):
        rows = model.prepare_inputs_batch([samples[i]["inputs"]], device="cpu")
        mover.stage(i, rows, lookahead=i > 0)
    try:
        with torch.no_grad():
            if mover:
                stage(0)
            for i, sample in enumerate(samples):
                batch = mover.take(i) if mover else model.prepare_inputs_batch([sample["inputs"]])
                if mover and i+1 < len(samples):
                    stage(i+1)
                hashes.append((_hash_wire_inputs(batch), getattr(batch, "unpadded_action_layout", None)))
                logits, value = model(batch)
                values.extend((logits.detach().cpu(), value.detach().cpu()))
    finally:
        hook.remove()
    if len(hidden) != len(samples):
        raise ValueError("Expected one first-layer activation per complete policy forward")
    return hidden, values, hashes, mover.receipt if mover else None


def backward_replay(call, mlp, hidden, seed):
    import torch
    mlp.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(0)
    tensors = {}
    for i, h in enumerate(hidden):
        x = h.to("cuda:0").detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with retained_forward_activations(mlp) if i == 0 else nullcontext() as saved:
                y = call(x)
            if i == 0:
                saved_bytes = sum(saved.values())
            # A fixed scalar objective probes the complete MLP Jacobian on real hidden states.
            loss = y.float().square().mean()
        loss.backward()
        tensors[f"out_{i}"] = y.detach().cpu()
        tensors[f"dx_{i}"] = x.grad.detach().cpu()
        tensors[f"loss_{i}"] = loss.detach().cpu()
    for name, p in mlp.named_parameters():
        if p.requires_grad:
            if "lora_" not in name or p.grad is None:
                raise ValueError(f"Missing or unexpected MLP gradient: {name}")
            tensors["grad/"+name] = p.grad.detach().cpu().clone()
        elif p.grad is not None:
            raise ValueError(f"Frozen parameter accumulated gradient: {name}")
    names = [k for k in tensors if k.startswith("grad/")]
    if not names or not any(torch.count_nonzero(tensors[k]) for k in names):
        raise ValueError("Missing nonzero LoRA gradient")
    mlp.zero_grad(set_to_none=True)
    return tensors, saved_bytes, dict(cpu_unchanged=torch.equal(cpu_rng, torch.get_rng_state()),
                         cuda_unchanged=torch.equal(cuda_rng, torch.cuda.get_rng_state(0)),
                         grad_slots_restored=all(p.grad is None for p in mlp.parameters()))


def confirm_fp8_dx(mlp, hidden):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []
    class ObserveScaledMM(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._scaled_mm.default:
                a, b = args[:2]
                calls.append(dict(phase=phase, a=list(a.shape), b=list(b.shape), device=str(a.device),
                                  dtypes=[str(a.dtype), str(b.dtype)]))
            return func(*args, **(kwargs or {}))

    if hidden.dtype != torch.bfloat16:
        raise ValueError("Expected an actual BF16 first-MLP activation")
    x = hidden.to("cuda:0").detach().requires_grad_()
    phase = "forward"
    with ObserveScaledMM(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = mlp(x)
        phase = "backward"
        torch.autograd.grad(y.float().square().mean(), x)
    torch.cuda.synchronize()
    if len(calls) != 3 or any(c["phase"] != "backward" or c["device"] != "cuda:0"
                              or c["dtypes"] != ["torch.float8_e4m3fn"]*2 for c in calls):
        raise ValueError(f"Actual eager Llama scaled_mm dispatch mismatched: {calls}")
    return calls


@contextmanager
def retained_forward_activations(mlp):
    import torch
    permanent = {p.untyped_storage().data_ptr() for p in mlp.parameters()}
    for m in mlp.modules():
        for field in ("_w_bf16", "_w_t_fp8", "_w_t_scale", "_w_fp8", "_w_scale"):
            tensor = getattr(m, field, None)
            if isinstance(tensor, torch.Tensor):
                permanent.add(tensor.untyped_storage().data_ptr())
    saved = {}
    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in permanent:
            saved[storage.data_ptr()] = storage.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t):
        yield saved


def measure_eager_recompute(mlp, hidden):
    """Observe an inner projection running again during backward, plus saved activation storage."""
    import torch
    if mlp.training or not torch.is_grad_enabled():
        raise ValueError("Expected the trainer's eval-mode backbone with selected autograd enabled")
    calls = []
    hook = mlp.gate_proj.register_forward_pre_hook(lambda *_: calls.append(phase))
    try:
        x = hidden.to("cuda:0").detach().requires_grad_()
        phase = "forward"
        with retained_forward_activations(mlp) as saved, torch.autocast("cuda", dtype=torch.bfloat16):
            y = mlp(x)
        phase = "backward"
        torch.autograd.grad(y.float().square().mean(), x)
        torch.cuda.synchronize()
    finally:
        hook.remove()
    return dict(gate_projection_calls=calls, saved_nonparameter_storage_bytes=sum(saved.values()),
                mlp_training=mlp.training, grad_enabled=torch.is_grad_enabled())


def execute(plan, samples, payload, evidence):
    import torch
    from fp8_base_linear import FrozenFP8Linear
    from model_free_micro_optimization import install_mlp_recompute
    from trainer_compile import _unwrap_vla
    from weaver_run.diagnostics.fp8_kl_causal import _restore_role_model
    t0 = time.monotonic()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(.7, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, _, _, recipe = _restore_role_model(payload, "bf16_fwd_fp8_bwd", "trainer")
    layers = _unwrap_vla(model).language_model.model.layers
    layer = layers[plan["layer_index"]]
    mlp = layer.mlp
    # The generic archived-checkpoint loader calls model.train(). Restore the
    # current trainer's frozen VLA eval mode, retaining all LoRA autograd flags.
    _unwrap_vla(model).eval()
    frozen = {k:v for k,v in mlp.named_modules() if isinstance(v, FrozenFP8Linear)}
    projections = {part for k in frozen for part in k.split(".") if part in {"gate_proj","up_proj","down_proj"}}
    if projections != {"gate_proj","up_proj","down_proj"} or len(frozen) != 3:
        raise ValueError("Missing real Llama frozen MLP projections")
    if any(not m.bf16_forward or m._w_bf16.dtype != torch.bfloat16 or not m._w_bf16.is_cuda
           or m._w_t_fp8.dtype != torch.float8_e4m3fn or not m._w_t_fp8.is_cuda or m._scaled_mm_fn is not None
           or m._w_t_fp8.requires_grad or m._w_bf16.requires_grad for m in frozen.values()):
        raise ValueError("Unexpected frozen BF16-forward/native FP8-dX recipe")
    base_h, base_values, base_hashes, _ = capture_inputs(model, layer, samples, False)
    pinned_h, pinned_values, pinned_hashes, receipt = capture_inputs(model, layer, samples, True)
    if base_hashes != pinned_hashes or not all(torch.equal(a,b) for a,b in zip(base_h,pinned_h)):
        raise ValueError("H2D changed policy input or captured Llama activation")
    if not all(torch.isfinite(x).all() for x in base_values+pinned_values):
        raise ValueError("Nonfinite full-policy forward")
    policy_equal = all(torch.equal(a,b) for a,b in zip(base_values,pinned_values))
    native_dx_calls = confirm_fp8_dx(mlp, base_h[0])
    if any(p.grad is not None for p in mlp.parameters()):
        raise ValueError("Expected fresh frozen-policy gradient slots")
    cpu_before, cuda_before = torch.get_rng_state(), torch.cuda.get_rng_state(0)
    with torch.random.fork_rng(devices=[0]):
        before_recompute = measure_eager_recompute(mlp, base_h[0])
        baseline = torch.compile(mlp, backend="inductor", dynamic=False, fullgraph=True)
        base, base_bytes, rng = backward_replay(baseline, mlp, base_h, plan["seed"])
        repeat, repeat_bytes, rng2 = backward_replay(baseline, mlp, base_h, plan["seed"])
        staged, staged_bytes, rng3 = backward_replay(baseline, mlp, pinned_h, plan["seed"])
        install_mlp_recompute([layer])
        after_recompute = measure_eager_recompute(mlp, base_h[0])
        checked = torch.compile(mlp, backend="inductor", dynamic=False, fullgraph=True)
        optimized, optimized_bytes, rng4 = backward_replay(checked, mlp, pinned_h, plan["seed"])
    all_rng = dict(base=rng, base_repeat=rng2, prefetched=rng3, recomputed=rng4)
    all_rng["restored_after_comparison"] = dict(cpu=torch.equal(cpu_before,torch.get_rng_state()),
                                                cuda=torch.equal(cuda_before,torch.cuda.get_rng_state(0)))
    comparisons = {}
    for name, cand in (("base_repeat", repeat), ("prefetched", staged), ("prefetched_recomputed", optimized)):
        if cand.keys() != base.keys():
            raise ValueError("Gradient inventory mismatch")
        comparisons[name] = {k:compare(v,cand[k]) for k,v in base.items()}
    recomputed = (before_recompute["gate_projection_calls"] == ["forward"]
                  and after_recompute["gate_projection_calls"] == ["forward", "backward"]
                  and after_recompute["saved_nonparameter_storage_bytes"] < before_recompute["saved_nonparameter_storage_bytes"])
    compiled_storage_reduced = optimized_bytes < base_bytes == repeat_bytes == staged_bytes
    passed = (recomputed and compiled_storage_reduced and policy_equal and all(all(r.values()) for r in all_rng.values())
              and all(v["within_tolerance"] for arm in comparisons.values() for v in arm.values())
              and all(v["exact"] for name in ("base_repeat","prefetched") for v in comparisons[name].values()))
    return dict(passed=passed, scope="Full eager frozen forward on 4 EGL inputs; fullgraph Inductor and local Jacobian on one real MLP (last 32 tokens). No optimizer step.",
                threshold=dict(max_rel_l2=.01, min_cosine=.999, base_repeat_and_h2d_exact=True),
                git_commit=plan["git_commit"], assets=evidence, fp8_receipt=recipe, layer=plan["layer_index"],
                total_llama_layers=len(layers), trained_parameter_names=[n for n,p in mlp.named_parameters() if p.requires_grad],
                verified_frozen_projections=sorted(frozen), eager_native_scaled_mm_dispatch=native_dx_calls,
                fixed_rng_seed=plan["seed"], device=torch.cuda.get_device_name(0),
                visible_uuid=os.environ["CUDA_VISIBLE_DEVICES"], peak_vram_MiB=torch.cuda.max_memory_allocated()/2**20,
                elapsed_seconds=time.monotonic()-t0, full_policy_logits_values_exact=policy_equal, h2d=receipt,
                cpu_cuda_rng=all_rng, eager_recompute_proven=recomputed,
                eager_before=before_recompute, eager_after=after_recompute,
                compiled_saved_nonparameter_storage_bytes=dict(base=base_bytes,base_repeat=repeat_bytes,
                                                               prefetched=staged_bytes,recomputed=optimized_bytes),
                compiled_storage_reduced=compiled_storage_reduced, comparisons=comparisons)


def main():
    import torch
    from fp8_kl_causal import _setup_sys_path, _configure_cache_env, _atomic_json
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    _setup_sys_path(Path(plan["repo_root"]))
    if plan.get("protocol") != "accerl_mf_cuda_parity_v1":
        raise ValueError("Expected standalone ModelFree CUDA parity plan")
    samples, payload, evidence = assets(plan)
    if args.validate_only:
        print(json.dumps(dict(valid=True, cuda_initialized=torch.cuda.is_initialized(), assets=evidence)))
        return
    from weaver_run.reference_site.legacy_baseline import GPUS
    devices = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if not os.environ.get("EXPERIMENT_QUEUE_JOB_ID") or devices != list(GPUS) or torch.cuda.is_initialized():
        raise RuntimeError("Independent diagnostic requires the official GPU4-7 lease")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    _configure_cache_env(Path(plan["output"]), "cuda-parity")
    try:
        report = execute(plan, samples, payload, evidence)
    except Exception as exc:
        report = dict(passed=False,error=repr(exc),assets=evidence)
        _atomic_json(Path(plan["output"])/"numeric_parity.json",report)
        _atomic_json(Path(plan["output"])/"result.json",report)
        raise
    _atomic_json(Path(plan["output"])/"numeric_parity.json",report)
    _atomic_json(Path(plan["output"])/"result.json",report)
    if not report["passed"]:
        raise RuntimeError("GPU numerical parity checks failed; see result.json")


if __name__ == "__main__":
    main()
