"""Real-EGL paired replay and one/multi-step counterfactual FP8-KL causal probe.

Designed for 4xH20-3e under the reference-site GPU queue:
  Phase 1A: Real hardware EGL rollouts for traj1 (P0) and trajall (critic50),
            covering Tasks 0..9, success & failure episodes, early/mid/contact phases.
  Phase 1B: Factorized paired forward replay on identical weights & real EGL inputs
            across BF16, Raw FP8, and candidate FP8 numerical fixes, isolating
            MPS quota, CUDA Graph, TF32, train/eval path, batch size, mixed length,
            and torch.compile, plus decoded robot displacement & gripper flips.
  Phase 2A: Exact one-step counterfactual updates (kl_only, policy_only, full_gipo)
            on identical batch & optimizer state using production ReverseGAE,
            masked_policy_loss (jit_gae.py), and gradient norms/cosines
            (learning_metrics.py).
  Phase 2B: 20-step iterative counterfactuals comparing Fixed Teacher vs
            Refreshed 100%-MPS Rollout Teacher vs Divergent-Path Mixture Teacher,
            directly testing the falsifiable cross-dimension entropy-growth prediction.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


RECIPES: Dict[str, Dict[str, Any]] = {
    "bf16": {
        "fp8_enabled": False,
        "bf16_forward": False,
        "fast_accum": None,
        "exclude_prefixes": (),
        "exclude_contains": (),
        "description": "BF16 reference (no FP8)",
    },
    "fp8_raw": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": True,
        "exclude_prefixes": (),
        "exclude_contains": (),
        "description": "Production FP8 (rowwise, fast_accum=True, all 436 frozen linears)",
    },
    "bf16_fwd_fp8_bwd": {
        "fp8_enabled": True,
        "bf16_forward": True,
        "fast_accum": True,
        "exclude_prefixes": (),
        "exclude_contains": (),
        "description": "Co-designed fix: exact BF16 forward (inference + trainer) + FP8 backward dX",
    },
    "fp8_keep_vision_down_proj_no_fast": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": False,
        "exclude_prefixes": ("vision_backbone", "projector"),
        "exclude_contains": ("down_proj",),
        "description": "Outlier-layer ablation: keep vision+projector+mlp.down_proj in BF16, fast_accum=False",
    },
    "fp8_no_fast": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": False,
        "exclude_prefixes": (),
        "exclude_contains": (),
        "description": "Single-factor fix: FP8 rowwise with use_fast_accum=False",
    },
    "fp8_keep_vision": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": True,
        "exclude_prefixes": ("vision_backbone", "projector"),
        "exclude_contains": (),
        "description": "Single-factor fix: keep vision_backbone+projector in BF16, Llama FP8 fast_accum=True",
    },
    "fp8_keep_vision_no_fast": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": False,
        "exclude_prefixes": ("vision_backbone", "projector"),
        "exclude_contains": (),
        "description": "Combined fix: keep vision_backbone+projector in BF16, Llama FP8 fast_accum=False",
    },
    "fp8_keep_vision_tail4_no_fast": {
        "fp8_enabled": True,
        "bf16_forward": False,
        "fast_accum": False,
        "exclude_prefixes": (
            "vision_backbone",
            "projector",
            "language_model.model.layers.28",
            "language_model.model.layers.29",
            "language_model.model.layers.30",
            "language_model.model.layers.31",
        ),
        "exclude_contains": (),
        "description": "Extended fix: keep vision+projector+last-4 Llama layers in BF16, fast_accum=False",
    },
}

COUNTERFACTUAL_ARMS = (
    "kl_only_fixed_teacher",
    "kl_only_refreshed_teacher",
    "kl_only_mixture_teacher",
    "policy_only_refreshed",
    "full_gipo_fixed_teacher",
    "full_gipo_refreshed_teacher",
)


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _setup_sys_path(repo_root: Path) -> None:
    for p in (repo_root, repo_root / "weaver_run", repo_root / "weaver_run" / "engine"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _configure_cache_env(work_dir: Path, gpu_tag: str) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", "/mnt/data/lcx1/yiqinworkspace/cache/hf")
    os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"] + "/transformers")
    cache_root = work_dir / ".cache" / gpu_tag
    for env_key, sub in (
        ("XDG_CACHE_HOME", "xdg"),
        ("TORCH_HOME", "torch"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("MPLCONFIGDIR", "mpl"),
        ("NUMBA_CACHE_DIR", "numba"),
        ("TMPDIR", "tmp"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        d = cache_root / sub
        d.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(d)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")


def _build_unnormalize_fn(action_stats: Optional[Dict[str, Any]]):
    """Exact OpenVLA-OFT q01/q99 action unnormalization matching model.vla._unnormalize_actions."""
    if not action_stats:
        return None
    q01 = np.asarray(action_stats["q01"], dtype=np.float64)
    q99 = np.asarray(action_stats["q99"], dtype=np.float64)
    mask = np.asarray(action_stats.get("mask", np.ones_like(q01, dtype=bool)), dtype=bool)
    high = q99
    low = q01

    def _unnorm(norm_actions: np.ndarray) -> np.ndarray:
        a = np.asarray(norm_actions, dtype=np.float64)
        scaled = 0.5 * (a + 1.0) * (high - low + 1e-8) + low
        return np.where(mask, scaled, a)

    return _unnorm


def _restore_role_model(payload: Dict[str, Any], recipe_name: str, role: str):
    """Restore Policy checkpoint with production trainable inventory & recipe FP8."""
    import torch
    from frozen_policy_eval import restore_policy
    from fp8_base_linear import enable_frozen_base_fp8
    from jit_gae_runtime import _deterministic_module

    recipe = RECIPES[recipe_name]
    model, cfg, dtype = restore_policy(payload, math.inf)
    trainable_names = set(payload["models"]["policy"]["trainable_names"])
    for name, param in model.named_parameters():
        param.requires_grad_(name in trainable_names)
    actual = {n for n, p in model.named_parameters() if p.requires_grad}
    if actual != trainable_names:
        raise RuntimeError(f"Restored trainable parameter inventory mismatch ({len(actual)} vs {len(trainable_names)})")

    if role == "trainer":
        model.train()
        _deterministic_module(model)
    else:
        model.eval()

    receipt = enable_frozen_base_fp8(
        model,
        role=role,
        enabled=bool(recipe["fp8_enabled"]),
        fast_accum=recipe["fast_accum"],
        exclude_prefixes=tuple(recipe.get("exclude_prefixes", ())),
        exclude_contains=tuple(recipe.get("exclude_contains", ())),
        bf16_forward=bool(recipe.get("bf16_forward", False)),
    )
    expected_converted = bool(recipe["fp8_enabled"]) and not (
        bool(recipe.get("bf16_forward", False)) and role == "inference"
    )
    if bool(receipt["converted"]) != expected_converted:
        raise RuntimeError(f"Unexpected FP8 conversion receipt for {recipe_name}/{role}: {receipt}")
    return model, cfg, dtype, receipt


def _extract_unnorm_stats(model, cfg) -> Tuple[np.ndarray, Dict[str, Any]]:
    bin_centers = np.asarray(model.bin_centers, dtype=np.float64).copy()
    raw = model.vla.norm_stats[cfg.unnorm_key]["action"]
    stats = {
        "unnorm_key": str(cfg.unnorm_key),
        "n_action_bins": int(model.n_action_bins),
        "q01": [float(x) for x in raw["q01"]],
        "q99": [float(x) for x in raw["q99"]],
        "mask": [bool(x) for x in raw.get("mask", [True] * len(raw["q01"]))],
    }
    return bin_centers, stats


def _compute_batch_plans(samples: Sequence[Dict[str, Any]]) -> Dict[str, List[Tuple[List[int], int]]]:
    by_len: Dict[int, List[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_len[int(s["prompt_length"])].append(i)

    def _pack(order: Sequence[int]) -> List[Tuple[List[int], int]]:
        batches = []
        for start in range(0, len(order), 16):
            ids = list(order[start : start + 16])
            actual = len(ids)
            if actual < 16:
                ids = ids + [order[k % len(order)] for k in range(16 - actual)]
            batches.append((ids, actual))
        return batches

    same = [b for ids in by_len.values() for b in _pack(ids)]
    max_len = max(len(v) for v in by_len.values())
    mixed_order = [ids[i] for i in range(max_len) for ids in by_len.values() if i < len(ids)]
    return {
        "b1": [([i], 1) for i in range(len(samples))],
        "b16_same_len": same,
        "b16_mixed": _pack(mixed_order),
    }


def _hash_wire_inputs(wire: Dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for key in sorted(wire.keys()):
        tensor = wire[key]
        if not isinstance(tensor, torch.Tensor):
            continue
        h.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Phase 1A: Real hardware EGL trajectory capture worker (1 GPU per worker)
# ---------------------------------------------------------------------------
def _run_capture_worker(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.plan).read_bytes())
    repo_root = Path(plan["repo_root"])
    work_dir = Path(plan["output"])
    _setup_sys_path(repo_root)
    _configure_cache_env(work_dir, f"capture_{args.ckpt_key}_s{args.shard}")

    selected_gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ["ACCERL_ENV_RENDER_BACKEND"] = "egl"
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    from environment_rendering import prepare_evaluation_renderer, verify_environment_renderer

    prepare_evaluation_renderer(selected_gpu)

    import torch
    from compiled_policy_inference import CompiledPolicyInference
    from weaver_run.diagnostics.fp8_kl_metrics import action_mask_from_executed
    from initial_state_env import reset_with_initial_state
    from rl.libero_env import LiberoEnvWrapper
    from rl.utils import prepare_one_obs

    ckpt_path = Path(plan["checkpoints"][args.ckpt_key])
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    policy_step = int(payload["manifest"]["steps"]["policy"])

    # Capture real EGL trajectories under exact production Raw FP8 + CUDA Graph!
    model, cfg, dtype, fp8_receipt = _restore_role_model(payload, "fp8_raw", "inference")
    bin_centers, action_stats = _extract_unnorm_stats(model, cfg)
    graph = CompiledPolicyInference(model, lambda *_: None)

    task_ids = [int(x) for x in args.tasks.split(",") if x.strip()]
    episodes_per_task = int(args.episodes_per_task)
    horizon = int(plan.get("horizon_action_steps", 520))
    seed_base = int(plan.get("seed", 20261202))

    recorded_episodes: List[Dict[str, Any]] = []
    renderer_info: Optional[Dict[str, Any]] = None
    n_success = 0
    n_fail = 0

    def _run_one_episode(env, task_id: int, init_state_id: int, ep_serial: int) -> Dict[str, Any]:
        env_seed = (seed_base + task_id * 1009 + init_state_id * 37 + ep_serial * 7) % (2**31)
        act_seed = (seed_base + 99991 + task_id * 2017 + init_state_id * 53 + ep_serial * 13) % (2**31)
        obs, init_info = reset_with_initial_state(env, init_state_id, env_seed)
        torch.manual_seed(act_seed)
        torch.cuda.manual_seed_all(act_seed)
        chunks = []
        steps_total = 0
        success = False
        while True:
            wire = prepare_one_obs(cfg, model.processor, obs, env.task_description, dtype)
            # Keep only exact production tensor keys on CPU.
            clean_wire = {
                k: wire[k].detach().cpu().contiguous()
                for k in ("input_ids", "attention_mask", "labels", "pixel_values", "proprio")
                if wire.get(k) is not None
            }
            with torch.inference_mode():
                batch = model.prepare_inputs_batch([clean_wire])
                logits_t, value_t = graph(batch, policy_step, original=clean_wire)
                _, act_tokens_t, norm_actions = model.post_process(logits_t, deterministic=[False])
                actions_env = model.vla._unnormalize_actions(norm_actions[0], cfg.unnorm_key).astype(np.float32)

            logits_np = logits_t.detach().float().reshape(8, 7, -1).cpu().numpy().astype(np.float16)
            tokens_np = act_tokens_t.detach().reshape(8, 7).cpu().numpy().astype(np.int64)
            value_f = float(value_t.detach().float().reshape(()).cpu().item())

            executed = 0
            term = False
            trunc = False
            step_success = False
            for i in range(len(actions_env)):
                obs, _, term, trunc, info = env.step(actions_env[i])
                executed += 1
                steps_total += 1
                if bool(info.get("is_success", False)):
                    step_success = True
                if term or trunc or steps_total >= horizon:
                    if steps_total >= horizon and not term:
                        trunc = True
                    break

            done = bool(term or trunc)
            if done:
                success = bool(step_success)
            chunks.append(
                {
                    "inputs": clean_wire,
                    "input_sha256": _hash_wire_inputs(clean_wire),
                    "prompt_length": int(clean_wire["input_ids"].shape[-1]),
                    "action_tokens": tokens_np,
                    "behavior_logits_f16": logits_np,
                    "behavior_value": value_f,
                    "behavior_actions_env": actions_env.copy(),
                    "executed_actions": int(executed),
                    "action_mask": action_mask_from_executed(executed),
                    "reward": float(1.0 if step_success else 0.0),
                    "terminated": bool(term),
                    "truncated": bool(trunc),
                    "service_version": policy_step,
                }
            )
            if done:
                break

        return {
            "ckpt_key": args.ckpt_key,
            "episode_id": f"{args.ckpt_key}_s{args.shard}_t{task_id}_i{init_state_id}_n{ep_serial}",
            "task_id": int(task_id),
            "task_description": str(env.task_description),
            "initial_state_id": int(init_state_id),
            "initial_state_hash": str(init_info["initial_state_hash"]),
            "env_seed": int(env_seed),
            "action_seed": int(act_seed),
            "success": bool(success),
            "steps": int(steps_total),
            "service_version": policy_step,
            "chunks": chunks,
        }

    ep_serial = 0
    for tid in task_ids:
        env = LiberoEnvWrapper(benchmark_name="libero_10", task_id=tid, image_size=224, render_mode="rgb_array")
        try:
            if renderer_info is None:
                renderer_info = verify_environment_renderer()
            for k in range(episodes_per_task):
                init_id = (tid * 7 + k * 5) % 50
                ep = _run_one_episode(env, tid, init_id, ep_serial)
                ep_serial += 1
                recorded_episodes.append(ep)
                if ep["success"]:
                    n_success += 1
                else:
                    n_fail += 1
        finally:
            env.close()

    # If a shard happens to have 0 successes or 0 failures, run up to 6 targeted bonus episodes.
    if (n_success == 0 or n_fail == 0) and task_ids:
        bonus_tid = task_ids[0]
        if n_success == 0:
            # Tasks 2 and 5 historically have the highest traj1 success rates.
            for preferred in (2, 5, 0, 7):
                if preferred in task_ids:
                    bonus_tid = preferred
                    break
        elif n_fail == 0:
            # Tasks 8 and 3 historically have the highest trajall failure rates.
            for preferred in (8, 3, 6, 4):
                if preferred in task_ids:
                    bonus_tid = preferred
                    break
        env = LiberoEnvWrapper(benchmark_name="libero_10", task_id=bonus_tid, image_size=224, render_mode="rgb_array")
        try:
            for extra in range(6):
                init_id = (bonus_tid * 11 + (episodes_per_task + extra) * 7) % 50
                ep = _run_one_episode(env, bonus_tid, init_id, ep_serial)
                ep_serial += 1
                recorded_episodes.append(ep)
                if ep["success"]:
                    n_success += 1
                else:
                    n_fail += 1
                if n_success > 0 and n_fail > 0:
                    break
        finally:
            env.close()

    out_path = work_dir / "capture" / f"{args.ckpt_key}_shard{args.shard}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ckpt_key": args.ckpt_key,
            "shard": int(args.shard),
            "gpu": selected_gpu,
            "renderer": renderer_info,
            "fp8_receipt": fp8_receipt,
            "graph_summary": graph.summary(),
            "bin_centers": bin_centers,
            "action_stats": action_stats,
            "episodes": recorded_episodes,
        },
        out_path,
    )
    _atomic_json(
        work_dir / "capture" / f"{args.ckpt_key}_shard{args.shard}_meta.json",
        {
            "ckpt_key": args.ckpt_key,
            "shard": int(args.shard),
            "episodes": len(recorded_episodes),
            "successes": n_success,
            "failures": n_fail,
            "total_chunks": sum(len(e["chunks"]) for e in recorded_episodes),
            "renderer": renderer_info,
        },
    )


def _merge_captured_panels(plan: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from weaver_run.diagnostics.fp8_kl_metrics import classify_phase, select_stratified_panel

    work_dir = Path(plan["output"])
    target_chunks = int(plan.get("panel_chunks", 64))
    summary = {}
    for ckpt_key in ("traj1", "trajall"):
        episodes = []
        renderers = []
        bin_centers = None
        action_stats = None
        for shard in (0, 1):
            blob = torch.load(work_dir / "capture" / f"{ckpt_key}_shard{shard}.pt", map_location="cpu", weights_only=False)
            episodes.extend(blob["episodes"])
            renderers.append(blob["renderer"])
            if bin_centers is None:
                bin_centers = blob["bin_centers"]
                action_stats = blob["action_stats"]

        picks = select_stratified_panel(episodes, target_chunks=target_chunks)
        picked_ep_indices = sorted({ep_i for ep_i, _ in picks})
        ep_remap = {old_i: new_i for new_i, old_i in enumerate(picked_ep_indices)}

        panel_samples = []
        for idx, (ep_i, c_i) in enumerate(picks):
            ep = episodes[ep_i]
            ch = ep["chunks"][c_i]
            total = len(ep["chunks"])
            panel_samples.append(
                {
                    "panel_index": idx,
                    "episode_local_idx": ep_remap[ep_i],
                    "episode_id": ep["episode_id"],
                    "chunk_idx": int(c_i),
                    "total_chunks": int(total),
                    "task_id": int(ep["task_id"]),
                    "success": bool(ep["success"]),
                    "phase": classify_phase(c_i, total),
                    "service_version": int(ch["service_version"]),
                    "prompt_length": int(ch["prompt_length"]),
                    "input_sha256": str(ch["input_sha256"]),
                    "inputs": ch["inputs"],
                    "action_tokens": ch["action_tokens"],
                    "behavior_logits_f16": ch["behavior_logits_f16"],
                    "behavior_value": float(ch["behavior_value"]),
                    "action_mask": ch["action_mask"],
                    "executed_actions": int(ch["executed_actions"]),
                    "reward": float(ch["reward"]),
                    "terminated": bool(ch["terminated"]),
                    "truncated": bool(ch["truncated"]),
                }
            )

        # Keep full contiguous chunks of the episodes referenced by the panel for exact ReverseGAE.
        gae_episodes = []
        for old_i in picked_ep_indices:
            ep = episodes[old_i]
            gae_episodes.append(
                {
                    "episode_id": ep["episode_id"],
                    "task_id": int(ep["task_id"]),
                    "success": bool(ep["success"]),
                    "steps": int(ep["steps"]),
                    "chunks": [
                        {
                            "inputs": c["inputs"],
                            "prompt_length": int(c["prompt_length"]),
                            "reward": float(c["reward"]),
                            "terminated": bool(c["terminated"]),
                            "truncated": bool(c["truncated"]),
                            "behavior_value": float(c["behavior_value"]),
                        }
                        for c in ep["chunks"]
                    ],
                }
            )

        panel_path = work_dir / "panels" / f"{ckpt_key}_panel.pt"
        panel_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ckpt_key": ckpt_key,
                "bin_centers": bin_centers,
                "action_stats": action_stats,
                "renderers": renderers,
                "panel_samples": panel_samples,
                "gae_episodes": gae_episodes,
            },
            panel_path,
        )
        # Drop large raw shard captures after verified panel persistence? Keep compact summary only.
        phase_counts = defaultdict(int)
        task_counts = defaultdict(int)
        outcome_counts = defaultdict(int)
        for s in panel_samples:
            phase_counts[s["phase"]] += 1
            task_counts[str(s["task_id"])] += 1
            outcome_counts["success" if s["success"] else "failure"] += 1
        summary[ckpt_key] = {
            "captured_episodes": len(episodes),
            "captured_successes": sum(1 for e in episodes if e["success"]),
            "captured_failures": sum(1 for e in episodes if not e["success"]),
            "panel_chunks": len(panel_samples),
            "gae_episodes": len(gae_episodes),
            "gae_total_chunks": sum(len(e["chunks"]) for e in gae_episodes),
            "by_phase": dict(phase_counts),
            "by_task": dict(task_counts),
            "by_outcome": dict(outcome_counts),
            "renderers": renderers,
        }
        # Free raw capture shards to save disk.
        for shard in (0, 1):
            p = work_dir / "capture" / f"{ckpt_key}_shard{shard}.pt"
            if p.exists():
                p.unlink()
    _atomic_json(work_dir / "panels" / "panel_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 1B: Factorized paired forward replay worker (sub-modes: mps100 / mps95)
# ---------------------------------------------------------------------------
def _eval_plan_forward(model, samples, plan_batches, *, graph=None, trainer=False, policy_step=0):
    import torch

    rows: Dict[int, np.ndarray] = {}
    vals: Dict[int, float] = {}
    ctx = torch.enable_grad() if trainer else torch.inference_mode()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with ctx:
        for indices, actual in plan_batches:
            wire_list = [samples[i]["inputs"] for i in indices]
            batch = model.prepare_inputs_batch(wire_list)
            if graph is not None:
                logits_t, val_t = graph(batch, policy_step, original=wire_list[0])
            else:
                logits_t, val_t = model.forward(batch)
            if trainer and not logits_t.requires_grad:
                raise RuntimeError("Trainer forward logits unexpectedly detached from trainable parameters")
            logits_np = logits_t.detach().float().reshape(len(indices), 8, 7, -1).cpu().numpy()
            val_np = val_t.detach().float().reshape(len(indices)).cpu().numpy()
            for pos, idx in enumerate(indices[:actual]):
                rows[idx] = logits_np[pos].copy()
                vals[idx] = float(val_np[pos])
            del logits_t, val_t, batch
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logits_all = np.stack([rows[i] for i in range(len(samples))], axis=0)
    vals_all = np.asarray([vals[i] for i in range(len(samples))], dtype=np.float32)
    return logits_all, vals_all, float(elapsed)


def _time_trainer_fwd_bwd(model, samples, b16_batches) -> float:
    """Measure steady-state compiled trainer full-7B forward+backward seconds per B16 microbatch."""
    import torch
    from jit_gae import masked_policy_loss

    beh_tokens_all = np.stack([s["action_tokens"] for s in samples], axis=0)
    masks_all = np.stack([s["action_mask"] for s in samples], axis=0)
    num_micros = max(len(b16_batches), 1)

    # Warmup 1 microbatch (compiles full policy+value backward), then time steady-state microbatches.
    times = []
    for bi, (indices, _) in enumerate(b16_batches):
        model.zero_grad(set_to_none=True)
        wire_list = [samples[i]["inputs"] for i in indices]
        batch = model.prepare_inputs_batch(wire_list)
        act_t = torch.as_tensor(beh_tokens_all[indices], dtype=torch.long, device="cuda")
        msk_t = torch.as_tensor(masks_all[indices], dtype=torch.bool, device="cuda")
        tw_t = torch.as_tensor(_micro_token_weights(masks_all[indices], num_micros), dtype=torch.float32, device="cuda")
        adv_t = torch.ones((len(indices),), dtype=torch.float32, device="cuda")
        ret_t = torch.zeros((len(indices),), dtype=torch.float32, device="cuda")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits_t, val_t = model.forward(batch)
        old_t = logits_t.detach().float().reshape(len(indices), 8, 7, -1)
        loss, _ = masked_policy_loss(
            logits_t,
            val_t,
            act_t,
            old_t,
            adv_t,
            ret_t,
            msk_t,
            tw_t,
            vf_coef=0.5 / float(num_micros),
            ent_coef=0.0,
            kl_coef=0.1,
            clip_mode="gipo",
            clip_eps=0.2,
            actor_enabled=True,
            action_tokens_checked=True,
        )
        loss.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if bi == 0:
            has_backbone_grad = any(
                (p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0)
                for n, p in model.named_parameters()
                if p.requires_grad and "language_model" in n
            )
            if not has_backbone_grad:
                raise RuntimeError("Trainer timing pass failed to backpropagate through Llama backbone")
        else:
            times.append(dt)
        model.zero_grad(set_to_none=True)
        del logits_t, val_t, old_t, loss, batch, act_t, msk_t, tw_t, adv_t, ret_t
    return float(np.mean(times)) if times else 0.0


def _run_replay_worker(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.plan).read_bytes())
    repo_root = Path(plan["repo_root"])
    work_dir = Path(plan["output"])
    recipe_name = args.recipe
    mps_mode = args.mps_mode  # "mps100" or "mps95"
    ckpt_key = args.ckpt_key  # "traj1" or "trajall"
    _setup_sys_path(repo_root)
    _configure_cache_env(work_dir, f"replay_{recipe_name}_{mps_mode}_{ckpt_key}")

    import torch
    from compiled_policy_inference import CompiledPolicyInference
    from trainer_compile import compile_policy_trainer

    out_dir = work_dir / "replay" / recipe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    panel_blob = torch.load(work_dir / "panels" / f"{ckpt_key}_panel.pt", map_location="cpu", weights_only=False)
    samples = panel_blob["panel_samples"]
    plans = _compute_batch_plans(samples)
    payload = torch.load(Path(plan["checkpoints"][ckpt_key]), map_location="cpu", weights_only=False)
    policy_step = int(payload["manifest"]["steps"]["policy"])

    ck_info: Dict[str, Any] = {"arms": {}}

    if mps_mode == "mps100":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _, _, fp8_rec = _restore_role_model(payload, recipe_name, "inference")
        graph = CompiledPolicyInference(model, lambda *_: None)
        # Warmup capture once on each prompt length, then measure steady-state replay.
        _eval_plan_forward(model, samples, plans["b1"], graph=graph, trainer=False, policy_step=policy_step)
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b1"], graph=graph, trainer=False, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_rollout_100mps_graph_b1.npz", logits=logits.astype(np.float32), values=vals)
        ck_info["inference_fp8_receipt"] = fp8_rec
        ck_info["graph_summary"] = graph.summary()
        ck_info["arms"]["rollout_100mps_graph_b1"] = {
            "seconds": sec,
            "ms_per_chunk": 1000.0 * sec / max(len(samples), 1),
        }
        del graph, model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        # --- Inference arms at 95% MPS ---
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _, _, fp8_inf = _restore_role_model(payload, recipe_name, "inference")
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b1"], trainer=False, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_rollout_95mps_eager_b1.npz", logits=logits.astype(np.float32), values=vals)
        ck_info["arms"]["rollout_95mps_eager_b1"] = {"seconds": sec, "ms_per_chunk": 1000.0 * sec / max(len(samples), 1)}

        graph = CompiledPolicyInference(model, lambda *_: None)
        _eval_plan_forward(model, samples, plans["b1"], graph=graph, trainer=False, policy_step=policy_step)
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b1"], graph=graph, trainer=False, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_rollout_95mps_graph_b1.npz", logits=logits.astype(np.float32), values=vals)
        ck_info["arms"]["rollout_95mps_graph_b1"] = {"seconds": sec, "ms_per_chunk": 1000.0 * sec / max(len(samples), 1)}
        del graph
        gc.collect()
        torch.cuda.empty_cache()

        # Isolate allow_tf32=True on exact same inference model!
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b1"], trainer=False, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_rollout_95mps_eager_b1_tf32.npz", logits=logits.astype(np.float32), values=vals)
        ck_info["arms"]["rollout_95mps_eager_b1_tf32"] = {"seconds": sec, "ms_per_chunk": 1000.0 * sec / max(len(samples), 1)}
        ck_info["inference_fp8_receipt"] = fp8_inf
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # --- Trainer arms at 95% MPS ---
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, _, _, fp8_tr = _restore_role_model(payload, recipe_name, "trainer")
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b1"], trainer=True, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_trainer_95mps_eager_b1_notf32.npz", logits=logits.astype(np.float32), values=vals)
        ck_info["arms"]["trainer_95mps_eager_b1_notf32"] = {"seconds": sec}

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        for pkey, aname in (
            ("b1", "trainer_95mps_eager_b1"),
            ("b16_same_len", "trainer_95mps_eager_b16_same_len"),
            ("b16_mixed", "trainer_95mps_eager_b16_mixed"),
        ):
            logits, vals, sec = _eval_plan_forward(model, samples, plans[pkey], trainer=True, policy_step=policy_step)
            np.savez(out_dir / f"{ckpt_key}_{aname}.npz", logits=logits.astype(np.float32), values=vals)
            ck_info["arms"][aname] = {"seconds": sec}
        gc.collect()
        torch.cuda.empty_cache()

        comp_rec = compile_policy_trainer(model, enabled=True, rank=0)
        if not comp_rec.get("compiled"):
            raise RuntimeError(f"Trainer compile failed for {recipe_name}: {comp_rec}")
        # Warmup compile + measure production compiled b16_mixed!
        logits, vals, sec = _eval_plan_forward(model, samples, plans["b16_mixed"], trainer=True, policy_step=policy_step)
        np.savez(out_dir / f"{ckpt_key}_trainer_95mps_compiled_b16_mixed.npz", logits=logits.astype(np.float32), values=vals)
        fwd_bwd_s = _time_trainer_fwd_bwd(model, samples, plans["b16_mixed"])
        ck_info["trainer_fp8_receipt"] = fp8_tr
        ck_info["trainer_compile_receipt"] = comp_rec
        ck_info["arms"]["trainer_95mps_compiled_b16_mixed"] = {
            "seconds": sec,
            "fwd_bwd_s_per_b16_micro": fwd_bwd_s,
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    ck_info["peak_cuda_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    ck_info["peak_cuda_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    receipts: Dict[str, Any] = {
        "recipe": recipe_name,
        "mps_mode": mps_mode,
        "ckpt_key": ckpt_key,
        "mps_env": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
        "checkpoints": {ckpt_key: ck_info},
    }
    _atomic_json(out_dir / f"receipt_{mps_mode}_{ckpt_key}.json", receipts)


def _analyze_replay_results(plan: Dict[str, Any], recipe_names: Sequence[str]) -> Dict[str, Any]:
    import torch
    from weaver_run.diagnostics.fp8_kl_metrics import summarize_paired_report

    work_dir = Path(plan["output"])
    replay_summary: Dict[str, Any] = {"recipes": {}, "cross_recipe_vs_bf16": {}, "speed_table": {}}

    factor_pairs = [
        ("end_to_end_prod", "rollout_100mps_graph_b1", "trainer_95mps_compiled_b16_mixed"),
        ("factor_mps_100_vs_95", "rollout_100mps_graph_b1", "rollout_95mps_graph_b1"),
        ("factor_cuda_graph", "rollout_95mps_eager_b1", "rollout_95mps_graph_b1"),
        ("factor_tf32_infer", "rollout_95mps_eager_b1", "rollout_95mps_eager_b1_tf32"),
        ("factor_eval_vs_train_b1", "rollout_95mps_eager_b1", "trainer_95mps_eager_b1_notf32"),
        ("factor_tf32_trainer_b1", "trainer_95mps_eager_b1_notf32", "trainer_95mps_eager_b1"),
        ("factor_batch_1_to_16", "trainer_95mps_eager_b1", "trainer_95mps_eager_b16_same_len"),
        ("factor_mixed_length", "trainer_95mps_eager_b16_same_len", "trainer_95mps_eager_b16_mixed"),
        ("factor_torch_compile", "trainer_95mps_eager_b16_mixed", "trainer_95mps_compiled_b16_mixed"),
        ("rollout95_vs_trainer_compiled", "rollout_95mps_graph_b1", "trainer_95mps_compiled_b16_mixed"),
    ]

    for ckpt_key in ("traj1", "trajall"):
        panel_blob = torch.load(work_dir / "panels" / f"{ckpt_key}_panel.pt", map_location="cpu", weights_only=False)
        samples = panel_blob["panel_samples"]
        bin_centers = panel_blob["bin_centers"]
        action_stats = panel_blob["action_stats"]
        unnorm_fn = _build_unnormalize_fn(action_stats)
        beh_tokens = np.stack([s["action_tokens"] for s in samples], axis=0)
        n_bins = int(action_stats["n_action_bins"])

        def _load_arm(recipe: str, arm: str) -> Tuple[np.ndarray, np.ndarray]:
            with np.load(work_dir / "replay" / recipe / f"{ckpt_key}_{arm}.npz") as data:
                return data["logits"].astype(np.float64), data["values"].astype(np.float64)

        bf16_roll = _load_arm("bf16", "rollout_100mps_graph_b1")
        bf16_tr = _load_arm("bf16", "trainer_95mps_compiled_b16_mixed")

        for recipe in recipe_names:
            rdir = work_dir / "replay" / recipe
            p100 = rdir / f"receipt_mps100_{ckpt_key}.json"
            p95 = rdir / f"receipt_mps95_{ckpt_key}.json"
            rec100 = json.loads((p100 if p100.is_file() else rdir / "receipt_mps100.json").read_bytes())
            rec95 = json.loads((p95 if p95.is_file() else rdir / "receipt_mps95.json").read_bytes())
            replay_summary["speed_table"].setdefault(recipe, {})[ckpt_key] = {
                "rollout_100mps_ms_per_chunk": rec100["checkpoints"][ckpt_key]["arms"]["rollout_100mps_graph_b1"]["ms_per_chunk"],
                "trainer_95mps_compiled_fwd_bwd_s_per_b16": rec95["checkpoints"][ckpt_key]["arms"]["trainer_95mps_compiled_b16_mixed"]["fwd_bwd_s_per_b16_micro"],
                "trainer_peak_cuda_alloc_gib": rec95["checkpoints"][ckpt_key].get("peak_cuda_alloc_gib"),
                "fp8_receipt": rec95["checkpoints"][ckpt_key]["trainer_fp8_receipt"],
            }

            per_recipe = replay_summary["recipes"].setdefault(recipe, {}).setdefault(ckpt_key, {})
            cache = {}
            for pair_name, left_arm, right_arm in factor_pairs:
                if left_arm not in cache:
                    cache[left_arm] = _load_arm(recipe, left_arm)
                if right_arm not in cache:
                    cache[right_arm] = _load_arm(recipe, right_arm)
                l_log, l_val = cache[left_arm]
                r_log, r_val = cache[right_arm]
                rep = summarize_paired_report(
                    l_log,
                    r_log,
                    samples,
                    behavior_tokens=beh_tokens,
                    old_values=l_val,
                    new_values=r_val,
                    n_action_bins=n_bins,
                    bin_centers=bin_centers,
                    unnormalize_fn=unnorm_fn,
                )
                per_recipe[pair_name] = rep

            # Compare against BF16 gold standard.
            if recipe != "bf16":
                r_roll = cache["rollout_100mps_graph_b1"]
                r_tr = cache["trainer_95mps_compiled_b16_mixed"]
                replay_summary["cross_recipe_vs_bf16"].setdefault(recipe, {})[ckpt_key] = {
                    "rollout_vs_bf16_rollout": summarize_paired_report(
                        bf16_roll[0], r_roll[0], samples, behavior_tokens=beh_tokens,
                        old_values=bf16_roll[1], new_values=r_roll[1],
                        n_action_bins=n_bins, bin_centers=bin_centers, unnormalize_fn=unnorm_fn,
                    )["summary"],
                    "trainer_vs_bf16_trainer": summarize_paired_report(
                        bf16_tr[0], r_tr[0], samples, behavior_tokens=beh_tokens,
                        old_values=bf16_tr[1], new_values=r_tr[1],
                        n_action_bins=n_bins, bin_centers=bin_centers, unnormalize_fn=unnorm_fn,
                    )["summary"],
                }

    _atomic_json(work_dir / "replay" / "replay_analysis.json", replay_summary)
    return replay_summary


# ---------------------------------------------------------------------------
# Phase 2: One-Step & 20-Step Counterfactual Worker (1 GPU per recipe)
# ---------------------------------------------------------------------------
def _run_teacher_server(args: argparse.Namespace) -> None:
    """Persistent 100%-MPS rollout helper synced via trainable weights file."""
    ipc_out = sys.stdout
    sys.stdout = sys.stderr

    def _send_ipc(obj: Dict[str, Any]) -> None:
        ipc_out.write("TEACHER_IPC:" + json.dumps(obj) + "\n")
        ipc_out.flush()

    plan = json.loads(Path(args.plan).read_bytes())
    repo_root = Path(plan["repo_root"])
    work_dir = Path(plan["output"])
    _setup_sys_path(repo_root)
    _configure_cache_env(work_dir, f"teacher_{args.recipe}_{args.ckpt_key}")

    import torch
    from compiled_policy_inference import CompiledPolicyInference

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    panel_blob = torch.load(work_dir / "panels" / f"{args.ckpt_key}_panel.pt", map_location="cpu", weights_only=False)
    samples = panel_blob["panel_samples"]
    plans = _compute_batch_plans(samples)
    payload = torch.load(Path(plan["checkpoints"][args.ckpt_key]), map_location="cpu", weights_only=False)
    policy_step = int(payload["manifest"]["steps"]["policy"])

    model, _, _, _ = _restore_role_model(payload, args.recipe, "inference")
    graph = CompiledPolicyInference(model, lambda *_: None)
    # Warmup capture once before signaling ready.
    _eval_plan_forward(model, samples, plans["b1"], graph=graph, trainer=False, policy_step=policy_step)

    _send_ipc({"ready": True})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        if op == "quit":
            _send_ipc({"ok": True})
            break
        if op == "eval":
            wpath = req.get("weights_path")
            req_ver = int(req.get("version", policy_step))
            if wpath:
                sd = torch.load(wpath, map_location="cuda", weights_only=True)
                with torch.no_grad():
                    params = dict(model.named_parameters())
                    for k, v in sd.items():
                        params[k].copy_(v)
                del sd
            logits, vals, sec = _eval_plan_forward(
                model, samples, plans["b1"], graph=graph, trainer=False, policy_step=req_ver
            )
            out_npz = Path(req["out_npz"])
            np.savez(out_npz, logits=logits.astype(np.float32), values=vals)
            _send_ipc({"ok": True, "seconds": sec})


def _compute_panel_gae_targets(model, panel_blob: Dict[str, Any], *, gamma: float = 0.99, gae_lambda: float = 0.95):
    """Evaluate exact ReverseGAE over the full real-EGL episodes for all panel chunks."""
    import torch
    from weaver_run.diagnostics.fp8_kl_metrics import compute_segment_gae
    from trainer_compile import eager_inference_context

    gae_eps = panel_blob["gae_episodes"]
    samples = panel_blob["panel_samples"]

    ep_advs: Dict[int, np.ndarray] = {}
    ep_rets: Dict[int, np.ndarray] = {}

    with torch.no_grad(), eager_inference_context():
        for ep_idx, ep in enumerate(gae_eps):
            chunks = ep["chunks"]
            # Evaluate values in mini-batches of 16 (eager context avoids compile churn).
            vals = []
            for st in range(0, len(chunks), 16):
                wires = [c["inputs"] for c in chunks[st : st + 16]]
                batch = model.prepare_inputs_batch(wires)
                _, v = model.forward(batch)
                vals.extend(v.detach().float().reshape(-1).cpu().tolist())
                del batch, v
            adv, ret = compute_segment_gae(
                [c["reward"] for c in chunks],
                [c["terminated"] for c in chunks],
                [c["truncated"] for c in chunks],
                vals,
                gamma=gamma,
                gae_lambda=gae_lambda,
            )
            ep_advs[ep_idx] = adv
            ep_rets[ep_idx] = ret
    torch.cuda.empty_cache()

    panel_adv = np.asarray([ep_advs[s["episode_local_idx"]][s["chunk_idx"]] for s in samples], dtype=np.float32)
    panel_ret = np.asarray([ep_rets[s["episode_local_idx"]][s["chunk_idx"]] for s in samples], dtype=np.float32)
    # Match production global advantage normalization across the batch.
    mean = float(panel_adv.mean())
    std = float(panel_adv.std())
    norm_adv = (panel_adv - mean) / (std + 1e-8)
    return norm_adv.astype(np.float32), panel_ret.astype(np.float32)


def _build_adamw(model, *, policy_lr: float = 1e-5, value_lr: float = 1e-4):
    import torch

    val_params, pol_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "value_head" in name or "attn_pool" in name:
            val_params.append(p)
        else:
            pol_params.append(p)
    groups = []
    if pol_params:
        groups.append({"params": pol_params, "lr": policy_lr})
    if val_params:
        groups.append({"params": val_params, "lr": value_lr})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)


def _snapshot_trainables_cpu(model) -> Dict[str, Any]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def _restore_trainables_from_cpu(model, snap: Dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(p.device, dtype=p.dtype))


def _micro_token_weights(masks_b16: np.ndarray, num_micros: int, base_micro: int = 8) -> np.ndarray:
    """Match batch_loss.token_mean_preserving_groups + GAS division in jit_gae.masked_policy_loss."""
    bsz = masks_b16.shape[0]
    groups = max(1, bsz // base_micro)
    weights = np.zeros((bsz,), dtype=np.float32)
    for g in range(groups):
        sl = slice(g * base_micro, (g + 1) * base_micro)
        denom = max(int(masks_b16[sl].sum()), 1)
        weights[sl] = 1.0 / (float(num_micros * groups) * float(denom))
    return weights


def compare_grad_dicts(
    ref_grads: Dict[str, Dict[str, Any]],
    cand_grads: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare Phase 2A decomposed & full GIPO gradient vectors against BF16 reference."""
    import torch

    ref_names = sorted(ref_grads["actor"].keys())
    cand_names = sorted(cand_grads["actor"].keys())
    if ref_names != cand_names:
        raise ValueError(f"Trainable parameter inventory mismatch in gradient comparison ({len(ref_names)} vs {len(cand_names)})")

    out: Dict[str, Any] = {"trainable_tensors": len(ref_names)}
    for comp in ("actor", "kl", "critic", "full"):
        ref_sq = 0.0
        cand_sq = 0.0
        dot = 0.0
        diff_sq = 0.0
        for name in ref_names:
            if comp == "full":
                r = (
                    ref_grads["actor"][name].to(torch.float64)
                    + ref_grads["kl"][name].to(torch.float64)
                    + ref_grads["critic"][name].to(torch.float64)
                )
                c = (
                    cand_grads["actor"][name].to(torch.float64)
                    + cand_grads["kl"][name].to(torch.float64)
                    + cand_grads["critic"][name].to(torch.float64)
                )
            else:
                r = ref_grads[comp][name].to(torch.float64)
                c = cand_grads[comp][name].to(torch.float64)
            ref_sq += float(r.square().sum().item())
            cand_sq += float(c.square().sum().item())
            dot += float((r * c).sum().item())
            diff_sq += float((c - r).square().sum().item())
        ref_norm = math.sqrt(ref_sq)
        cand_norm = math.sqrt(cand_sq)
        diff_norm = math.sqrt(diff_sq)
        out[comp] = {
            "cos_vs_bf16": float(dot / max(ref_norm * cand_norm, 1e-18)),
            "rel_l2_vs_bf16": float(diff_norm / max(ref_norm, 1e-18)),
            "norm_ratio_vs_bf16": float(cand_norm / max(ref_norm, 1e-18)),
            "ref_norm": float(ref_norm),
            "cand_norm": float(cand_norm),
        }
    return out


def _run_counterfactual_worker(args: argparse.Namespace) -> None:
    plan = json.loads(Path(args.plan).read_bytes())
    repo_root = Path(plan["repo_root"])
    work_dir = Path(plan["output"])
    recipe_name = args.recipe
    ckpt_key = args.ckpt_key
    n_steps = int(plan.get("counterfactual_steps", 20))
    _setup_sys_path(repo_root)
    _configure_cache_env(work_dir, f"cf_{recipe_name}_{ckpt_key}")

    import torch
    from weaver_run.diagnostics.learning_metrics import loss_gradients
    from weaver_run.diagnostics.fp8_kl_metrics import compare_distributions, cross_dim_correlation, summarize_paired_report
    from jit_gae import masked_policy_loss
    from trainer_compile import compile_policy_trainer, eager_inference_context

    # Production hyperparameters from weaver_run/recipe/argv.json
    kl_coef = 0.1
    vf_coef = 0.5
    ent_coef = 0.0
    clip_mode = "gipo"
    clip_eps = 0.2
    policy_lr = 1e-5
    value_lr = 1e-4
    max_grad_norm = 1.0

    out_dir = work_dir / "counterfactual" / recipe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    panel_blob = torch.load(work_dir / "panels" / f"{ckpt_key}_panel.pt", map_location="cpu", weights_only=False)
    samples = panel_blob["panel_samples"]
    plans = _compute_batch_plans(samples)
    b16_batches = plans["b16_mixed"]
    num_micros = len(b16_batches)
    masks_all = np.stack([s["action_mask"] for s in samples], axis=0)
    beh_tokens_all = np.stack([s["action_tokens"] for s in samples], axis=0)
    bin_centers = panel_blob["bin_centers"]
    action_stats = panel_blob["action_stats"]
    unnorm_fn = _build_unnormalize_fn(action_stats)
    n_bins = int(action_stats["n_action_bins"])

    payload = torch.load(Path(plan["checkpoints"][ckpt_key]), map_location="cpu", weights_only=False)
    policy_step = int(payload["manifest"]["steps"]["policy"])

    # Launch persistent 100%-MPS rollout teacher helper on this same physical GPU!
    teacher_env = dict(
        os.environ,
        CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="100",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    teacher_cmd = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        "teacher-server",
        "--plan",
        str(args.plan),
        "--recipe",
        recipe_name,
        "--ckpt-key",
        ckpt_key,
    ]
    teacher_proc = subprocess.Popen(
        teacher_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=open(out_dir / f"teacher_{ckpt_key}.stderr.log", "w"),
        text=True,
        env=teacher_env,
    )
    def _read_teacher_ipc() -> Dict[str, Any]:
        for raw in teacher_proc.stdout:
            line = raw.strip()
            if line.startswith("TEACHER_IPC:"):
                return json.loads(line[len("TEACHER_IPC:") :])
        raise RuntimeError(
            f"Teacher server exited before IPC reply for {recipe_name}/{ckpt_key} "
            f"(rc={teacher_proc.poll()}, see {out_dir / f'teacher_{ckpt_key}.stderr.log'})"
        )

    ready_msg = _read_teacher_ipc()
    if not ready_msg.get("ready"):
        teacher_proc.terminate()
        raise RuntimeError(f"Teacher server failed to start for {recipe_name}/{ckpt_key}: {ready_msg!r}")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"cf_{recipe_name}_{ckpt_key}_", dir="/dev/shm"))

    def _query_rollout_teacher(
        model_obj, tag: str, sync_weights: bool = True, version: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        wpath = None
        if sync_weights:
            wpath = str(tmp_dir / f"w_{tag}.pt")
            torch.save({n: p.detach().cpu() for n, p in model_obj.named_parameters() if p.requires_grad}, wpath)
        out_npz = str(tmp_dir / f"out_{tag}.npz")
        req_payload = {"op": "eval", "weights_path": wpath, "out_npz": out_npz}
        if version is not None:
            req_payload["version"] = int(version)
        teacher_proc.stdin.write(json.dumps(req_payload) + "\n")
        teacher_proc.stdin.flush()
        resp = _read_teacher_ipc()
        if not resp.get("ok"):
            raise RuntimeError(f"Teacher eval failed: {resp}")
        with np.load(out_npz) as data:
            res = (data["logits"].astype(np.float32).copy(), data["values"].astype(np.float32).copy())
        for p_str in (wpath, out_npz):
            if p_str and os.path.exists(p_str):
                os.unlink(p_str)
        return res

    try:
        # Build production 95%-MPS compiled trainer model!
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model, _, _, _ = _restore_role_model(payload, recipe_name, "trainer")
        comp_rec = compile_policy_trainer(model, enabled=True, rank=0)
        if not comp_rec.get("compiled"):
            raise RuntimeError(f"Trainer compile failed in Phase 2: {comp_rec}")
        p0_snap = _snapshot_trainables_cpu(model)

        # Baseline P0 rollout (100% MPS) and trainer (95% MPS compiled) logits + initial GAE.
        p0_roll_logits, p0_roll_vals = _query_rollout_teacher(model, "p0", sync_weights=False)
        p0_tr_logits, p0_tr_vals, _ = _eval_plan_forward(
            model, samples, b16_batches, trainer=True, policy_step=policy_step
        )
        p0_mismatch = summarize_paired_report(
            p0_roll_logits,
            p0_tr_logits,
            samples,
            behavior_tokens=beh_tokens_all,
            old_values=p0_roll_vals,
            new_values=p0_tr_vals,
            n_action_bins=n_bins,
            bin_centers=bin_centers,
            unnormalize_fn=unnorm_fn,
        )
        p0_path_kl_by_dim = [float(d["kl_old_new"]) for d in p0_mismatch["by_action_dim"]]
        p0_norm_adv, p0_ret = _compute_panel_gae_targets(model, panel_blob)

        # --- Phase 2A: Exact Gradient Decomposition (separate compiled forwards, no retain_graph) ---
        named_trainables = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        grad_acc = {k: {n: torch.zeros(p.shape, dtype=torch.float64) for n, p in named_trainables}
                    for k in ("actor", "kl", "critic")}
        for indices, _ in b16_batches:
            wire_list = [samples[i]["inputs"] for i in indices]
            batch = model.prepare_inputs_batch(wire_list)
            act_t = torch.as_tensor(beh_tokens_all[indices], dtype=torch.long, device="cuda")
            old_t = torch.as_tensor(p0_roll_logits[indices], dtype=torch.float32, device="cuda")
            adv_t = torch.as_tensor(p0_norm_adv[indices], dtype=torch.float32, device="cuda")
            ret_t = torch.as_tensor(p0_ret[indices], dtype=torch.float32, device="cuda")
            msk_t = torch.as_tensor(masks_all[indices], dtype=torch.bool, device="cuda")
            tw_t = torch.as_tensor(_micro_token_weights(masks_all[indices], num_micros), dtype=torch.float32, device="cuda")

            for key in ("actor", "kl", "critic"):
                logits_t, val_t = model.forward(batch)
                if key == "actor":
                    loss_obj = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, adv_t, ret_t, msk_t, tw_t,
                        vf_coef=0.0, ent_coef=0.0, kl_coef=0.0, clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=True, action_tokens_checked=True,
                    )[0]
                elif key == "kl":
                    loss_obj = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, torch.zeros_like(adv_t), ret_t, msk_t, tw_t,
                        vf_coef=0.0, ent_coef=0.0, kl_coef=kl_coef, clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=True, action_tokens_checked=True,
                    )[0]
                else:
                    loss_obj = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, adv_t, ret_t, msk_t, tw_t,
                        vf_coef=vf_coef / float(num_micros), ent_coef=0.0, kl_coef=0.0,
                        clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=False, action_tokens_checked=True,
                    )[0]
                gmap = loss_gradients(
                    loss_obj, named_trainables, retain_graph=False, storage_device="cpu", storage_dtype=torch.float64
                )
                for n, g in gmap.items():
                    grad_acc[key][n].add_(g)
                del logits_t, val_t, loss_obj, gmap
            del batch
        torch.cuda.empty_cache()

        def _vec_norm(gmap: Dict[str, Any]) -> float:
            return float(math.sqrt(sum(float(t.square().sum().item()) for t in gmap.values())))

        def _vec_dot(a: Dict[str, Any], b: Dict[str, Any]) -> float:
            return float(sum(float((a[n] * b[n]).sum().item()) for n in a))

        n_actor = _vec_norm(grad_acc["actor"])
        n_kl = _vec_norm(grad_acc["kl"])
        n_critic = _vec_norm(grad_acc["critic"])
        cos_actor_kl = _vec_dot(grad_acc["actor"], grad_acc["kl"]) / max(n_actor * n_kl, 1e-18)
        grad_decomp = {
            "grad_norm_actor": n_actor,
            "grad_norm_kl": n_kl,
            "grad_norm_critic": n_critic,
            "kl_to_actor_norm_ratio": n_kl / max(n_actor, 1e-18),
            "cos_actor_kl": float(cos_actor_kl),
        }
        # Persist float32 decomposed gradients for cross-recipe cosine comparison vs BF16.
        torch.save(
            {
                comp: {n: t.to(torch.float32) for n, t in gmap.items()}
                for comp, gmap in grad_acc.items()
            },
            out_dir / f"grads_{ckpt_key}.pt",
        )
        del grad_acc

        def _run_step(
            opt,
            old_logits_a: np.ndarray,
            norm_adv_arr: np.ndarray,
            ret_arr: np.ndarray,
            *,
            mode: str,
            old_logits_b: Optional[np.ndarray] = None,
        ) -> Dict[str, float]:
            opt.zero_grad(set_to_none=True)
            tot_kl, tot_ent, tot_pl, tot_vl = 0.0, 0.0, 0.0, 0.0
            torch.cuda.synchronize()
            t_step0 = time.perf_counter()
            for indices, _ in b16_batches:
                wire_list = [samples[i]["inputs"] for i in indices]
                batch = model.prepare_inputs_batch(wire_list)
                act_t = torch.as_tensor(beh_tokens_all[indices], dtype=torch.long, device="cuda")
                old_t = torch.as_tensor(old_logits_a[indices], dtype=torch.float32, device="cuda")
                adv_t = torch.as_tensor(norm_adv_arr[indices], dtype=torch.float32, device="cuda")
                ret_t = torch.as_tensor(ret_arr[indices], dtype=torch.float32, device="cuda")
                msk_t = torch.as_tensor(masks_all[indices], dtype=torch.bool, device="cuda")
                tw_t = torch.as_tensor(_micro_token_weights(masks_all[indices], num_micros), dtype=torch.float32, device="cuda")

                logits_t, val_t = model.forward(batch)
                if mode == "kl_only":
                    loss, stats = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, torch.zeros_like(adv_t), ret_t, msk_t, tw_t,
                        vf_coef=0.0, ent_coef=0.0, kl_coef=kl_coef, clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=True, action_tokens_checked=True,
                    )
                elif mode == "kl_mixture":
                    old_t2 = torch.as_tensor(old_logits_b[indices], dtype=torch.float32, device="cuda")
                    l1, s1 = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, torch.zeros_like(adv_t), ret_t, msk_t, tw_t * 0.5,
                        vf_coef=0.0, ent_coef=0.0, kl_coef=kl_coef, clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=True, action_tokens_checked=True,
                    )
                    l2, s2 = masked_policy_loss(
                        logits_t, val_t, act_t, old_t2, torch.zeros_like(adv_t), ret_t, msk_t, tw_t * 0.5,
                        vf_coef=0.0, ent_coef=0.0, kl_coef=kl_coef, clip_mode=clip_mode, clip_eps=clip_eps,
                        actor_enabled=True, action_tokens_checked=True,
                    )
                    loss = l1 + l2
                    stats = s1 + s2
                elif mode == "policy_only":
                    loss, stats = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, adv_t, ret_t, msk_t, tw_t,
                        vf_coef=vf_coef / float(num_micros), ent_coef=ent_coef, kl_coef=0.0,
                        clip_mode=clip_mode, clip_eps=clip_eps, actor_enabled=True, action_tokens_checked=True,
                    )
                elif mode == "full_gipo":
                    loss, stats = masked_policy_loss(
                        logits_t, val_t, act_t, old_t, adv_t, ret_t, msk_t, tw_t,
                        vf_coef=vf_coef / float(num_micros), ent_coef=ent_coef, kl_coef=kl_coef,
                        clip_mode=clip_mode, clip_eps=clip_eps, actor_enabled=True, action_tokens_checked=True,
                    )
                else:
                    raise ValueError(mode)
                loss.backward()
                tot_pl += float(stats[1].item())
                tot_vl += float(stats[2].item())
                tot_ent += float(stats[5].item())
                tot_kl += float(stats[6].item())
                del logits_t, val_t, loss, stats, batch

            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_grad_norm
            ).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_seconds = time.perf_counter() - t_step0
            return {
                "train_policy_loss": tot_pl,
                "train_value_loss": tot_vl,
                "train_entropy": tot_ent,
                "train_kl": tot_kl,
                "grad_norm": grad_norm,
                "step_seconds": float(step_seconds),
                "s_per_b16_micro": float(step_seconds / max(num_micros, 1)),
            }

        def _measure_state(curr_roll: np.ndarray, curr_tr: np.ndarray) -> Dict[str, Any]:
            # Compare current trainer against P0 trainer (drift), and current rollout against current trainer (mismatch).
            vs_p0_tr = summarize_paired_report(
                p0_tr_logits, curr_tr, samples, behavior_tokens=beh_tokens_all,
                n_action_bins=n_bins, bin_centers=bin_centers, unnormalize_fn=unnorm_fn,
            )
            vs_p0_roll = summarize_paired_report(
                p0_roll_logits, curr_roll, samples, behavior_tokens=beh_tokens_all,
                n_action_bins=n_bins, bin_centers=bin_centers, unnormalize_fn=unnorm_fn,
            )
            curr_pair = summarize_paired_report(
                curr_roll, curr_tr, samples, behavior_tokens=beh_tokens_all,
                n_action_bins=n_bins, bin_centers=bin_centers, unnormalize_fn=unnorm_fn,
            )
            return {
                "entropy_trainer": float(vs_p0_tr["summary"]["entropy_new"]),
                "entropy_delta_trainer_vs_p0": float(vs_p0_tr["summary"]["entropy_delta"]),
                "entropy_rollout": float(vs_p0_roll["summary"]["entropy_new"]),
                "entropy_delta_rollout_vs_p0": float(vs_p0_roll["summary"]["entropy_delta"]),
                "kl_roll_to_tr": float(curr_pair["summary"]["kl_old_new"]),
                "behavior_abs_log_ratio": float(curr_pair["summary"]["behavior_abs_log_ratio"]),
                "gipo_coeff_mean": float(curr_pair["summary"]["gipo_coeff_mean"]),
                "top1_flip_vs_p0_rollout": float(vs_p0_roll["summary"]["top1_flip"]),
                "pos_l2_vs_p0_rollout": float(vs_p0_roll["summary"]["pos_l2_mean"]),
                "rot_l2_vs_p0_rollout": float(vs_p0_roll["summary"]["rot_l2_mean"]),
                "gripper_flip_vs_p0_rollout": float(vs_p0_roll["summary"]["gripper_flip_rate"]),
                "entropy_delta_by_dim_trainer": [float(d["entropy_delta"]) for d in vs_p0_tr["by_action_dim"]],
                "entropy_delta_by_dim_rollout": [float(d["entropy_delta"]) for d in vs_p0_roll["by_action_dim"]],
            }

        # --- Run 2A (1-step) & 2B (20-step) across all 6 counterfactual arms ---
        arm_trajectories: Dict[str, Any] = {}
        one_step_summary: Dict[str, Any] = {}

        for arm_idx, arm_name in enumerate(COUNTERFACTUAL_ARMS):
            _restore_trainables_from_cpu(model, p0_snap)
            opt = _build_adamw(model, policy_lr=policy_lr, value_lr=value_lr)

            mode_map = {
                "kl_only_fixed_teacher": ("kl_only", False),
                "kl_only_refreshed_teacher": ("kl_only", True),
                "kl_only_mixture_teacher": ("kl_mixture", True),
                "policy_only_refreshed": ("policy_only", True),
                "full_gipo_fixed_teacher": ("full_gipo", False),
                "full_gipo_refreshed_teacher": ("full_gipo", True),
            }
            step_mode, refresh_teacher = mode_map[arm_name]

            curr_roll = p0_roll_logits
            curr_tr = p0_tr_logits
            curr_adv, curr_ret = p0_norm_adv, p0_ret
            history = [{"step": 0, **_measure_state(curr_roll, curr_tr)}]

            for step_idx in range(1, n_steps + 1):
                # In kl_only_mixture_teacher, mix live rollout(theta_t) with stale P0 rollout(theta_0)
                # to faithfully model multi-version replay-buffer forward-KL mode-covering.
                old_b = p0_roll_logits if step_mode == "kl_mixture" else None
                train_stats = _run_step(opt, curr_roll, curr_adv, curr_ret, mode=step_mode, old_logits_b=old_b)
                # Evaluate updated weights on fixed EGL panel.
                need_full_eval = (step_idx == 1) or (step_idx == n_steps) or (step_idx % 5 == 0) or refresh_teacher
                if need_full_eval:
                    curr_tr, _, _ = _eval_plan_forward(model, samples, b16_batches, trainer=True, policy_step=policy_step)
                    pub_ver = policy_step + arm_idx * 1000 + step_idx
                    new_roll, _ = _query_rollout_teacher(
                        model, f"{arm_name}_s{step_idx}", sync_weights=True, version=pub_ver
                    )
                    meas = _measure_state(new_roll, curr_tr)
                    history.append({"step": step_idx, **train_stats, **meas})
                    if refresh_teacher:
                        curr_roll = new_roll
                        if step_mode in ("policy_only", "full_gipo"):
                            curr_adv, curr_ret = _compute_panel_gae_targets(model, panel_blob)
                    if step_idx == 1 and arm_name in ("kl_only_fixed_teacher", "policy_only_refreshed", "full_gipo_fixed_teacher"):
                        key_map = {
                            "kl_only_fixed_teacher": "kl_only",
                            "policy_only_refreshed": "policy_only",
                            "full_gipo_fixed_teacher": "full_gipo",
                        }
                        one_step_summary[key_map[arm_name]] = {
                            **train_stats,
                            **meas,
                            "corr_path_kl_vs_delta_h_dim": cross_dim_correlation(
                                p0_path_kl_by_dim, meas["entropy_delta_by_dim_rollout"]
                            ),
                        }
                else:
                    history.append({"step": step_idx, **train_stats})

            final_entry = history[-1]
            arm_trajectories[arm_name] = {
                "history": history,
                "final_step": final_entry,
                "corr_path_kl_vs_final_delta_h_trainer": cross_dim_correlation(
                    p0_path_kl_by_dim, final_entry["entropy_delta_by_dim_trainer"]
                ),
                "corr_path_kl_vs_final_delta_h_rollout": cross_dim_correlation(
                    p0_path_kl_by_dim, final_entry["entropy_delta_by_dim_rollout"]
                ),
            }
            del opt
            gc.collect()
            torch.cuda.empty_cache()

        cf_ck_result = {
            "recipe": recipe_name,
            "ckpt_key": ckpt_key,
            "steps": n_steps,
            "peak_cuda_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            "p0_mismatch_summary": p0_mismatch["summary"],
            "p0_path_kl_by_dim": p0_path_kl_by_dim,
            "p0_gradient_decomposition": grad_decomp,
            "one_step_counterfactual": one_step_summary,
            "multistep_counterfactual": arm_trajectories,
        }
        del model, p0_snap
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        try:
            teacher_proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            teacher_proc.stdin.flush()
            teacher_proc.wait(timeout=30)
        except Exception:
            teacher_proc.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _atomic_json(out_dir / f"counterfactual_{ckpt_key}.json", cf_ck_result)


# ---------------------------------------------------------------------------
# Report writer & Coordinator
# ---------------------------------------------------------------------------
def _render_summary_md(result: Dict[str, Any]) -> str:
    lines = [
        "# FP8–KL 真实 EGL 配对回放与反事实因果诊断报告",
        "",
        f"- **Git Commit**: `{result['git_commit']}`",
        f"- **完成时间**: `{result['finished_at']}`",
        f"- **总耗时**: `{result['elapsed_seconds']:.1f} s`",
        "",
        "## 1. 真实 EGL 采样面板概况（零 OSMesa）",
        "",
    ]
    for ck in ("traj1", "trajall"):
        ps = result["panel_summary"][ck]
        lines.append(
            f"- **`{ck}`**: 采集 `{ps['captured_episodes']}` 局（成功 `{ps['captured_successes']}` / 失败 `{ps['captured_failures']}`），"
            f"分层抽样 `{ps['panel_chunks']}` chunks；阶段 `{ps['by_phase']}`；成败 `{ps['by_outcome']}`。"
        )
    lines.extend(["", "## 2. Phase 1B：同权重真实 EGL 因子拆解与候选修复对比", ""])
    for ck in ("traj1", "trajall"):
        lines.append(f"### `{ck}` 端到端推训失配（`rollout_100mps_graph_b1` vs `trainer_95mps_compiled_b16_mixed`）")
        lines.append("")
        lines.append("| 配方 | `KL(p‖q)` | `KL p95` | `top1_flip` | `|log r|` | `GIPO coeff` | `ΔH` | `pos_L2` | `rot_L2` | `grip_flip` | 推理 `ms/chunk` | 训练 `s/micro` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rname, rdata in result["replay_analysis"]["recipes"].items():
            s = rdata[ck]["end_to_end_prod"]["summary"]
            sp = result["replay_analysis"]["speed_table"][rname][ck]
            lines.append(
                f"| `{rname}` | {s['kl_old_new']:.5f} | {s['kl_p95']:.5f} | {s['top1_flip']*100:.2f}% | "
                f"{s['behavior_abs_log_ratio']:.4f} | {s['gipo_coeff_mean']:.4f} | {s['entropy_delta']:+.5f} | "
                f"{s['pos_l2_mean']:.4f} | {s['rot_l2_mean']:.4f} | {s['gripper_flip_rate']*100:.2f}% | "
                f"{sp['rollout_100mps_ms_per_chunk']:.1f} | {sp['trainer_95mps_compiled_fwd_bwd_s_per_b16']:.3f} |"
            )
        lines.append("")
        lines.append(f"#### `{ck}` 核心配方单因素逐层拆解（vs `bf16`）")
        lines.append("")
        preferred_factor_cols = [
            rn
            for rn in ("bf16", "fp8_raw", "bf16_fwd_fp8_bwd", "fp8_keep_vision_down_proj_no_fast")
            if rn in result["replay_analysis"]["recipes"]
        ]
        if not preferred_factor_cols:
            preferred_factor_cols = list(result["replay_analysis"]["recipes"].keys())[:4]
        lines.append("| 因子环节 | " + " | ".join(f"`{rn}` KL" for rn in preferred_factor_cols) + " |")
        lines.append("|---|" + "|".join("---:" for _ in preferred_factor_cols) + "|")
        for factor in (
            "factor_mps_100_vs_95",
            "factor_cuda_graph",
            "factor_tf32_infer",
            "factor_eval_vs_train_b1",
            "factor_tf32_trainer_b1",
            "factor_batch_1_to_16",
            "factor_mixed_length",
            "factor_torch_compile",
            "end_to_end_prod",
        ):
            vals = []
            for rn in preferred_factor_cols:
                v = result["replay_analysis"]["recipes"][rn][ck][factor]["summary"]["kl_old_new"]
                vals.append(f"{v:.5f}")
            lines.append(f"| `{factor}` | " + " | ".join(vals) + " |")
        lines.append("")

    lines.extend(["## 3. Phase 2：一步梯度拆解、跨配方梯度一致性与 20 步反事实", ""])
    grad_vs_bf16 = result.get("cross_recipe_grad_vs_bf16") or {}
    for ck in ("traj1", "trajall"):
        lines.append(f"### `{ck}`")
        lines.append("")
        if grad_vs_bf16:
            lines.append("#### 跨配方梯度一致性（vs `bf16` 金标准）")
            lines.append("")
            lines.append("| 配方 | `cos(g_full, g_bf16)` | `rel_L2(full)` | `‖g_full‖/‖g_bf16‖` | `cos(g_actor)` | `cos(g_kl)` | `cos(g_critic)` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for rn, by_ck in grad_vs_bf16.items():
                if ck not in by_ck:
                    continue
                g = by_ck[ck]
                lines.append(
                    f"| `{rn}` | {g['full']['cos_vs_bf16']:+.5f} | {g['full']['rel_l2_vs_bf16']:.4f} | "
                    f"{g['full']['norm_ratio_vs_bf16']:.3f} | {g['actor']['cos_vs_bf16']:+.5f} | "
                    f"{g['kl']['cos_vs_bf16']:+.5f} | {g['critic']['cos_vs_bf16']:+.5f} |"
                )
            lines.append("")
        lines.append("| 配方 | `‖g_actor‖` | `‖g_kl‖` | `‖g_kl‖/‖g_actor‖` | `cos(g_a,g_kl)` | 1步 `kl_only ΔH` | 1步 `policy_only ΔH` | 1步 `full_gipo ΔH` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rn, cf in result["counterfactual"].items():
            ckd = cf["checkpoints"][ck]
            gd = ckd["p0_gradient_decomposition"]
            os1 = ckd["one_step_counterfactual"]
            lines.append(
                f"| `{rn}` | {gd['grad_norm_actor']:.4f} | {gd['grad_norm_kl']:.4f} | "
                f"{gd['kl_to_actor_norm_ratio']:.2f} | {gd['cos_actor_kl']:+.4f} | "
                f"{os1['kl_only']['entropy_delta_rollout_vs_p0']:+.5f} | "
                f"{os1['policy_only']['entropy_delta_rollout_vs_p0']:+.5f} | "
                f"{os1['full_gipo']['entropy_delta_rollout_vs_p0']:+.5f} |"
            )
        lines.append("")
        lines.append("| 配方 | 反事实臂（20步） | 终点 `H_roll` | `ΔH_20 (roll)` | 终点 `KL` | `top1_flip vs P0` | `pos_L2 vs P0` | `corr(KL_d, ΔH_d)` (Pearson / Spearman) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for rn, cf in result["counterfactual"].items():
            ckd = cf["checkpoints"][ck]
            for arm in COUNTERFACTUAL_ARMS:
                ad = ckd["multistep_counterfactual"][arm]
                f = ad["final_step"]
                cr = ad["corr_path_kl_vs_final_delta_h_rollout"]
                pr = "n/a" if cr["pearson_r"] is None else f"{cr['pearson_r']:+.3f}"
                sr = "n/a" if cr["spearman_rho"] is None else f"{cr['spearman_rho']:+.3f}"
                lines.append(
                    f"| `{rn}` | `{arm}` | {f['entropy_rollout']:.4f} | {f['entropy_delta_rollout_vs_p0']:+.5f} | "
                    f"{f['kl_roll_to_tr']:.5f} | {f['top1_flip_vs_p0_rollout']*100:.2f}% | "
                    f"{f['pos_l2_vs_p0_rollout']:.4f} | `{pr} / {sr}` |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def _spawn_wave(jobs: List[Tuple[str, List[str], Dict[str, str], Path]]) -> None:
    procs = []
    handles = []
    try:
        for label, cmd, env, log_path in jobs:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            fh = log_path.open("w", encoding="utf-8", buffering=1)
            handles.append(fh)
            procs.append((label, subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)))
        failed = []
        for label, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((label, rc))
        if failed:
            raise RuntimeError(f"Subprocess wave failed: {failed}")
    finally:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        for fh in handles:
            fh.close()


def _child_gpu_env(gpu: str, mps_pct: int) -> Dict[str, str]:
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(mps_pct),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )


def _validate_only(plan_path: Path) -> Dict[str, Any]:
    plan = json.loads(plan_path.read_bytes())
    repo_root = Path(plan["repo_root"])
    _setup_sys_path(repo_root)
    import torch
    from frozen_policy_eval import validate_checkpoint_payload
    import fp8_base_linear
    from weaver_run.diagnostics import fp8_kl_metrics

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU admission unexpectedly initialized CUDA")
    ckpt_meta = {}
    for key in ("traj1", "trajall"):
        p = Path(plan["checkpoints"][key])
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint {key}: {p}")
        payload = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        ckpt_meta[key] = validate_checkpoint_payload(payload)
    replay_recipes = list(plan.get("replay_recipes", list(RECIPES.keys())))
    for rname in replay_recipes:
        if rname not in RECIPES:
            raise ValueError(f"Unknown recipe: {rname}")
    cf_recipes = plan.get("counterfactual_recipes")
    if cf_recipes is not None:
        if len(cf_recipes) == 0 or len(cf_recipes) > 4:
            raise ValueError(f"counterfactual_recipes must contain 1..4 recipes, got {cf_recipes}")
        for rname in cf_recipes:
            if rname not in RECIPES:
                raise ValueError(f"Unknown counterfactual recipe: {rname}")
    reuse_dir = plan.get("reuse_panels_dir")
    reused_panels = None
    if reuse_dir:
        rpath = Path(reuse_dir)
        for req_name in ("traj1_panel.pt", "trajall_panel.pt", "panel_summary.json"):
            if not (rpath / req_name).is_file():
                raise FileNotFoundError(f"reuse_panels_dir missing {req_name}: {rpath}")
        ps = json.loads((rpath / "panel_summary.json").read_bytes())
        if "traj1" not in ps or "trajall" not in ps:
            raise ValueError(f"Invalid panel_summary.json in {rpath}")
        reused_panels = str(rpath)
    reuse_replay_dir = plan.get("reuse_replay_dir")
    reused_replay = None
    if reuse_replay_dir:
        rr = Path(reuse_replay_dir)
        ra = rr / "replay_analysis.json"
        if not ra.is_file():
            raise FileNotFoundError(f"reuse_replay_dir missing replay_analysis.json: {rr}")
        rad = json.loads(ra.read_bytes())
        missing = [r for r in replay_recipes if r not in rad.get("recipes", {})]
        if missing:
            raise ValueError(f"reuse_replay_dir missing recipes {missing} in {ra}")
        reused_replay = str(rr)
    return {
        "valid": True,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "recipes": replay_recipes,
        "counterfactual_recipes": list(cf_recipes) if cf_recipes is not None else None,
        "reuse_panels_dir": reused_panels,
        "reuse_replay_dir": reused_replay,
        "checkpoints": {k: v["policy_step"] for k, v in ckpt_meta.items()},
        "metrics_module": fp8_kl_metrics.__name__,
        "fp8_module": fp8_base_linear.__name__,
    }


def _coordinate(plan_path: Path) -> None:
    if not os.environ.get("EXPERIMENT_QUEUE_JOB_ID"):
        raise RuntimeError("GPU causal probe requires a reference-site queue lease")
    plan = json.loads(plan_path.read_bytes())
    repo_root = Path(plan["repo_root"])
    work_dir = Path(plan["output"])
    _setup_sys_path(repo_root)
    if plan.get("mps_pipe_dir"):
        os.environ.setdefault("CUDA_MPS_PIPE_DIRECTORY", str(plan["mps_pipe_dir"]))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(visible) != 4:
        raise RuntimeError(f"Expected 4 admitted GPUs, got {visible}")

    t_start = time.monotonic()
    script = str(Path(__file__).resolve())
    py = sys.executable

    def _status(stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload = {"stage": stage, "elapsed_seconds": round(time.monotonic() - t_start, 2), "gpus": visible}
        if extra:
            payload.update(extra)
        _atomic_json(work_dir / "progress.json", payload)

    # --- Phase 1A: Reuse existing real-EGL panels or capture fresh on 4 GPUs ---
    reuse_dir = plan.get("reuse_panels_dir")
    if reuse_dir:
        src_panels = Path(reuse_dir)
        dst_panels = work_dir / "panels"
        dst_panels.mkdir(parents=True, exist_ok=True)
        for ck in ("traj1", "trajall"):
            src_pt = (src_panels / f"{ck}_panel.pt").resolve()
            dst_pt = dst_panels / f"{ck}_panel.pt"
            if not dst_pt.exists():
                try:
                    dst_pt.symlink_to(src_pt)
                except OSError:
                    shutil.copy2(src_pt, dst_pt)
        panel_summary = json.loads((src_panels / "panel_summary.json").read_bytes())
        _atomic_json(dst_panels / "panel_summary.json", panel_summary)
        _status("phase1a_capture_reused", {"reuse_panels_dir": str(src_panels), "panel_summary": panel_summary})
    else:
        _status("phase1a_capture_running")
        ep_per_task_t1 = int(plan.get("traj1_episodes_per_task", 4))
        ep_per_task_ta = int(plan.get("trajall_episodes_per_task", 3))
        capture_specs = [
            ("traj1", 0, "0,2,4,6,8", ep_per_task_t1, visible[0]),
            ("traj1", 1, "1,3,5,7,9", ep_per_task_t1, visible[1]),
            ("trajall", 0, "0,2,4,6,8", ep_per_task_ta, visible[2]),
            ("trajall", 1, "1,3,5,7,9", ep_per_task_ta, visible[3]),
        ]
        capture_jobs = []
        for ck, shard, tasks_csv, n_ep, gpu in capture_specs:
            env = _child_gpu_env(gpu, 100)
            cmd = [
                py, "-B", "-u", script, "capture-worker",
                "--plan", str(plan_path), "--ckpt-key", ck, "--shard", str(shard),
                "--tasks", tasks_csv, "--episodes-per-task", str(n_ep),
            ]
            capture_jobs.append((f"capture_{ck}_s{shard}", cmd, env, work_dir / "logs" / f"capture_{ck}_s{shard}.log"))
        _spawn_wave(capture_jobs)
        panel_summary = _merge_captured_panels(plan)
        _status("phase1a_capture_done", {"panel_summary": panel_summary})

    # --- Phase 1B: Reuse verified replay_analysis.json or run factorized paired replay ---
    replay_recipes = list(plan.get("replay_recipes", list(RECIPES.keys())))
    reuse_replay_dir = plan.get("reuse_replay_dir")
    if reuse_replay_dir:
        src_ra = Path(reuse_replay_dir) / "replay_analysis.json"
        replay_analysis = json.loads(src_ra.read_bytes())
        _atomic_json(work_dir / "replay" / "replay_analysis.json", replay_analysis)
        _status("phase1b_replay_reused", {"reuse_replay_dir": str(reuse_replay_dir), "recipes": replay_recipes})
    else:
        _status("phase1b_replay_running", {"recipes": replay_recipes})
        for wave_idx in range(0, len(replay_recipes), 4):
            batch_recipes = replay_recipes[wave_idx : wave_idx + 4]
            for ckpt_key in ("traj1", "trajall"):
                # Sub-wave 1: 100% MPS rollout
                jobs_100 = []
                for gi, rn in enumerate(batch_recipes):
                    env = _child_gpu_env(visible[gi], 100)
                    cmd = [
                        py, "-B", "-u", script, "replay-worker",
                        "--plan", str(plan_path), "--recipe", rn, "--mps-mode", "mps100", "--ckpt-key", ckpt_key,
                    ]
                    jobs_100.append((f"replay_{rn}_{ckpt_key}_100", cmd, env, work_dir / "logs" / f"replay_{rn}_{ckpt_key}_mps100.log"))
                _spawn_wave(jobs_100)
                # Sub-wave 2: 95% MPS factorized rollout + trainer
                jobs_95 = []
                for gi, rn in enumerate(batch_recipes):
                    env = _child_gpu_env(visible[gi], 95)
                    cmd = [
                        py, "-B", "-u", script, "replay-worker",
                        "--plan", str(plan_path), "--recipe", rn, "--mps-mode", "mps95", "--ckpt-key", ckpt_key,
                    ]
                    jobs_95.append((f"replay_{rn}_{ckpt_key}_95", cmd, env, work_dir / "logs" / f"replay_{rn}_{ckpt_key}_mps95.log"))
                _spawn_wave(jobs_95)

        replay_analysis = _analyze_replay_results(plan, replay_recipes)

    # Select 4 recipes for Phase 2 counterfactuals (explicit plan list preferred).
    if plan.get("counterfactual_recipes"):
        cf_recipes = list(plan["counterfactual_recipes"])
    else:
        structural_pool = [r for r in replay_recipes if r not in ("bf16", "fp8_raw", "bf16_fwd_fp8_bwd")]
        if structural_pool:
            best_structural = min(
                structural_pool,
                key=lambda r: (
                    replay_analysis["recipes"][r]["traj1"]["end_to_end_prod"]["summary"]["kl_old_new"]
                    + replay_analysis["recipes"][r]["trajall"]["end_to_end_prod"]["summary"]["kl_old_new"]
                ),
            )
            cf_recipes = ["bf16", "fp8_raw", "bf16_fwd_fp8_bwd", best_structural]
        else:
            cf_recipes = replay_recipes[:4]

    _status("phase2_counterfactual_running", {"cf_recipes": cf_recipes})
    for ckpt_key in ("traj1", "trajall"):
        cf_jobs = []
        for gi, rn in enumerate(cf_recipes):
            env = _child_gpu_env(visible[gi], 95)
            cmd = [
                py, "-B", "-u", script, "counterfactual-worker",
                "--plan", str(plan_path), "--recipe", rn, "--ckpt-key", ckpt_key,
            ]
            cf_jobs.append((f"cf_{rn}_{ckpt_key}", cmd, env, work_dir / "logs" / f"cf_{rn}_{ckpt_key}.log"))
        _spawn_wave(cf_jobs)

    cf_data: Dict[str, Any] = {}
    for rn in cf_recipes:
        rdir = work_dir / "counterfactual" / rn
        merged = {
            "recipe": rn,
            "steps": int(plan.get("counterfactual_steps", 20)),
            "checkpoints": {},
        }
        for ckpt_key in ("traj1", "trajall"):
            ck_blob = json.loads((rdir / f"counterfactual_{ckpt_key}.json").read_bytes())
            merged["checkpoints"][ckpt_key] = ck_blob
        _atomic_json(rdir / "counterfactual.json", merged)
        cf_data[rn] = merged

    # Compute exact cross-recipe gradient cosine vs BF16 reference, then remove temp gradient tensors.
    import torch

    cross_recipe_grad_vs_bf16: Dict[str, Any] = {}
    if "bf16" in cf_recipes:
        for ckpt_key in ("traj1", "trajall"):
            bf16_grad_path = work_dir / "counterfactual" / "bf16" / f"grads_{ckpt_key}.pt"
            if not bf16_grad_path.is_file():
                continue
            ref_grads = torch.load(bf16_grad_path, map_location="cpu", weights_only=True)
            for rn in cf_recipes:
                if rn == "bf16":
                    continue
                cand_path = work_dir / "counterfactual" / rn / f"grads_{ckpt_key}.pt"
                if not cand_path.is_file():
                    continue
                cand_grads = torch.load(cand_path, map_location="cpu", weights_only=True)
                cross_recipe_grad_vs_bf16.setdefault(rn, {})[ckpt_key] = compare_grad_dicts(ref_grads, cand_grads)
                del cand_grads
            del ref_grads
    for rn in cf_recipes:
        for ckpt_key in ("traj1", "trajall"):
            gp = work_dir / "counterfactual" / rn / f"grads_{ckpt_key}.pt"
            if gp.exists():
                gp.unlink()

    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    final_result = {
        "protocol": "accerl_fp8_kl_causal_probe_v2",
        "git_commit": plan["git_commit"],
        "finished_at": finished_at,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "reuse_panels_dir": reuse_dir,
        "panel_summary": panel_summary,
        "replay_recipes": replay_recipes,
        "counterfactual_recipes": cf_recipes,
        "replay_analysis": replay_analysis,
        "cross_recipe_grad_vs_bf16": cross_recipe_grad_vs_bf16,
        "counterfactual": cf_data,
    }
    _atomic_json(work_dir / "result.json", final_result)
    (work_dir / "summary.md").write_text(_render_summary_md(final_result), encoding="utf-8")
    _status("completed", {"cf_recipes": cf_recipes, "result": str(work_dir / "result.json")})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--plan", required=True)
    p_run.add_argument("--validate-only", action="store_true")

    p_cap = sub.add_parser("capture-worker")
    p_cap.add_argument("--plan", required=True)
    p_cap.add_argument("--ckpt-key", choices=("traj1", "trajall"), required=True)
    p_cap.add_argument("--shard", type=int, required=True)
    p_cap.add_argument("--tasks", required=True)
    p_cap.add_argument("--episodes-per-task", type=int, default=4)

    p_rep = sub.add_parser("replay-worker")
    p_rep.add_argument("--plan", required=True)
    p_rep.add_argument("--recipe", choices=tuple(RECIPES.keys()), required=True)
    p_rep.add_argument("--mps-mode", choices=("mps100", "mps95"), required=True)
    p_rep.add_argument("--ckpt-key", choices=("traj1", "trajall"), required=True)

    p_cf = sub.add_parser("counterfactual-worker")
    p_cf.add_argument("--plan", required=True)
    p_cf.add_argument("--recipe", choices=tuple(RECIPES.keys()), required=True)
    p_cf.add_argument("--ckpt-key", choices=("traj1", "trajall"), required=True)

    p_ts = sub.add_parser("teacher-server")
    p_ts.add_argument("--plan", required=True)
    p_ts.add_argument("--recipe", choices=tuple(RECIPES.keys()), required=True)
    p_ts.add_argument("--ckpt-key", choices=("traj1", "trajall"), required=True)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        if args.validate_only:
            print(json.dumps(_validate_only(Path(args.plan)), ensure_ascii=False))
            return 0
        _coordinate(Path(args.plan))
        return 0
    if args.cmd == "capture-worker":
        _run_capture_worker(args)
        return 0
    if args.cmd == "replay-worker":
        _run_replay_worker(args)
        return 0
    if args.cmd == "counterfactual-worker":
        _run_counterfactual_worker(args)
        return 0
    if args.cmd == "teacher-server":
        _run_teacher_server(args)
        return 0
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
