"""First-frame diagnostics for a single isolated GPU. No rollouts, training or score."""
from __future__ import annotations

import os
import time
import json
from contextlib import nullcontext

import numpy as np
import torch

from weaver_run.reference_site.first_action_trace import array_sha256, model_sha256


def selected_cases(cases, order):
    """Keep the production shard; reverse task order, not the actual cases."""
    if order not in ("forward", "reverse"):
        raise ValueError("Unexpected task order")
    targets = {5: (3, 27, 24), 7: (43,), 8: (17,)}
    groups = {}
    for task, preferred in targets.items():
        available = [c for c in cases if c["mode"] == "greedy" and c["task_id"] == task]
        chosen = sorted(available, key=lambda c: (preferred.index(c["initial_state_id"])
                                                 if c["initial_state_id"] in preferred else len(preferred)))
        count = 2 if task == 5 else 1
        if len(chosen) < count or not all(c["deterministic"] for c in chosen[:count]):
            raise ValueError(f"Insufficient greedy cases for T{task}")
        groups[task] = chosen[:count]
    tids = (5, 7, 8) if order == "forward" else (7, 8, 5)
    return [case for tid in tids for case in groups[tid]]


def attributes(value):
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError("Unexpected policy input type")
    return dict(sha256=array_sha256(value), dtype=str(value.dtype), shape=list(value.shape),
                stride=list(value.stride()), device=str(value.device), offset=value.storage_offset())


def batch_snapshot(batch):
    return dict(tensors={name: attributes(value) for name, value in batch.items()},
                unpadded=getattr(batch, "unpadded_action_layout", None),
                indices=attributes(getattr(batch, "action_token_indices", None)))


def freeze_batch(batch):
    """CPU artifact. Save tensor data and layout attributes, not model objects."""
    return dict(tensors={k: None if v is None else v.detach().cpu().clone() for k, v in batch.items()},
                unpadded=bool(getattr(batch, "unpadded_action_layout", False)),
                indices=(batch.action_token_indices.detach().cpu().clone()
                         if getattr(batch, "action_token_indices", None) is not None else None))


def score_logits(logits):
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[-1] < 2 or not torch.isfinite(logits).all():
        raise ValueError("Invalid single-item action logits")
    values = logits.detach().float().cpu()
    top = values.topk(2, dim=-1).values
    return dict(sha256=array_sha256(logits), dtype=str(logits.dtype), shape=list(logits.shape),
                argmax=values.argmax(-1).flatten().tolist(), min_top2_gap=float((top[..., 0] - top[..., 1]).min()))


def restore_batch(payload, device, cls):
    """Reconstruct the exact unpadded flag and index tensor, not just a plain dict."""
    idx = payload["indices"]
    result = cls(unpadded_action_layout=payload["unpadded"],
                 action_token_indices=None if idx is None else idx.to(device))
    result.update({k: None if x is None else x.to(device) for k, x in payload["tensors"].items()})
    return result


def probe_forwards(policy, batch, seed, trace_factory):
    """Reuse one immutable prepared GPU batch. No hooks in either control pass."""
    before = batch_snapshot(batch)
    results = []
    with torch.inference_mode():
        for name in ("plain", "repeat", "traced"):
            torch.manual_seed(seed)
            context = trace_factory(policy) if name == "traced" else nullcontext()
            with context as trace:
                logits, _ = policy(batch)
            result = score_logits(logits)
            result["name"] = name
            result["max_abs_vs_plain"] = 0.0
            if name == "plain":
                values = logits.detach().float().cpu().clone()
            else:
                result["max_abs_vs_plain"] = float((values - logits.detach().float().cpu()).abs().max())
            results.append(result)
    if batch_snapshot(batch) != before:
        raise RuntimeError("A forward modified the prepared input batch")
    return dict(batch=before, passes=results, layers=trace.summary(),
                within_process_exact=results[0]["sha256"] == results[1]["sha256"],
                instrumented_exact=results[0]["sha256"] == results[2]["sha256"]), values.numpy()


def run_probe_shard(args, policy, cfg, dtype, cases, reference_hashes, result,
                    wrapper, prepare, verify_renderer, save):
    from initial_state_env import reset_with_initial_state
    from weaver_run.reference_site.replay_layers import LayerTrace

    if policy.training:
        raise ValueError("Probe requires an evaluation model")
    examples = selected_cases(cases, args.probe_order)
    path = args.output
    # Preserve the identity of the parent plan but never report these as full episodes.
    result.pop("rows")
    result.update(protocol="spatial_fixed_forward_v1", order=args.probe_order, profile=args.probe_profile,
                  pid=os.getpid(), model_sha256=model_sha256(policy), probes=[],
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                               deterministic=torch.are_deterministic_algorithms_enabled(),
                               cudnn_deterministic=torch.backends.cudnn.deterministic,
                               cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
                               flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                               math_sdp=torch.backends.cuda.math_sdp_enabled(),
                               cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
                               hash_seed=os.getenv("PYTHONHASHSEED"),
                               matmul_precision=torch.get_float32_matmul_precision()))
    result["identity"]["parent_protocol"] = result["identity"].pop("protocol")
    save(path, result)
    directory = path.parent / f"inputs_shard{args.shard_index}"
    directory.mkdir(exist_ok=False)
    seed_records = {}
    capture = args.probe_capture
    if capture is not None:
        if capture != path.parent.parent / "capture" or capture.resolve(strict=True) != capture:
            raise ValueError("Fixed inputs must belong to this probe")
        original = json.loads((capture / path.name).read_bytes())
        if (not original["complete"] or original["load_audit"] != result["load_audit"]
                or original["gpu"] != result["gpu"] or original["model_sha256"] != result["model_sha256"]):
            raise ValueError("Capture does not match model and device")
        seed_records = {x["pair_id"]: x for x in original["probes"]}
        if set(seed_records) != {x["pair_id"] for x in examples}:
            raise ValueError("Capture roster differs")
    result["input_source"] = "fixed_batch" if capture else "simulator"
    envs = {}
    try:
        for case in examples:
            tid = case["task_id"]
            file = f"t{tid}_s{case['initial_state_id']}"
            if capture is not None:
                from rl.utils import _PreparedBatch
                seed = seed_records[case["pair_id"]]
                artifact = capture / directory.name / (file + ".pt")
                payload = torch.load(artifact, map_location="cpu", weights_only=True)
                if payload["case"] != case or seed["initial_state_hash"] != reference_hashes[case["pair_id"]]:
                    raise ValueError("Invalid captured case")
                with torch.inference_mode():
                    batch = restore_batch(payload["batch"], policy.device, _PreparedBatch)
                    if batch_snapshot(batch) != seed["batch"]:
                        raise ValueError("Reconstructed batch differs from the simulator capture")
                    item, values = probe_forwards(policy, batch, case["action_seed"], LayerTrace)
                fast = getattr(policy, "_can_use_action_only_fast_path", None)
                for field in ("pair_id", "task", "initial_state_id", "initial_state_hash", "env_seed",
                              "action_seed", "processed", "image_sha256", "file"):
                    item[field] = seed[field]
                item["action_only"] = bool(fast(batch)) if fast is not None else None
                np.save(directory / (file + ".npy"), values, allow_pickle=False)
                result["probes"].append(item)
                save(path, result)
                continue
            if tid not in envs:
                envs[tid] = wrapper(benchmark_name="libero_spatial", task_id=tid, image_size=224,
                                    render_mode="rgb_array")
                if "renderer" not in result:
                    result["renderer"] = verify_renderer()
            env = envs[tid]
            obs, reset = reset_with_initial_state(env, case["initial_state_id"], case["env_seed"])
            if (reset["initial_state_hash"] != reference_hashes[case["pair_id"]] or
                    reset["reset_env_steps"] != 10 or env.max_episode_steps != 220):
                raise ValueError("Case identity or simulator mismatch")
            torch.manual_seed(case["action_seed"])
            inputs = prepare(cfg, policy.processor, obs, env.task_description, dtype)
            before = batch_snapshot(inputs)
            with torch.inference_mode():
                batch = policy.prepare_inputs_batch([inputs])
                item, values = probe_forwards(policy, batch, case["action_seed"], LayerTrace)
            np.save(directory / (file + ".npy"), values, allow_pickle=False)
            # These are CPU tensors only. Order changes will be checked against these fingerprints.
            torch.save(dict(processed=freeze_batch(inputs), batch=freeze_batch(batch), case=case),
                       directory / (file + ".pt"))
            fast = getattr(policy, "_can_use_action_only_fast_path", None)
            item.update(pair_id=case["pair_id"], task=tid, initial_state_id=case["initial_state_id"],
                        action_only=bool(fast(batch)) if fast is not None else None,
                        initial_state_hash=reset["initial_state_hash"], env_seed=case["env_seed"],
                        action_seed=case["action_seed"], processed=before, file=file,
                        image_sha256=array_sha256(obs["full_image"]))
            result["probes"].append(item)
            save(path, result)
        result.update(complete=True, finished_unix=time.time())
        save(path, result)
    finally:
        for env in envs.values():
            env.close()
