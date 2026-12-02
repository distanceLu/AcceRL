"""Pure-math metrics, stratified EGL panel selection, decoded robot action deltas,
and production ReverseGAE helpers for FP8/KL causal diagnosis.

No GPU or simulator imports at module load; every helper is CPU-testable.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ACTION_DIM_NAMES = ("dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper")
PHASES = ("early", "mid", "contact_late")


def classify_phase(chunk_idx: int, total_chunks: int) -> str:
    """Classify a chunk into early / mid / contact_late trajectory phase."""
    if total_chunks <= 1:
        return "early"
    frac = float(chunk_idx) / float(total_chunks - 1)
    if frac < 0.25:
        return "early"
    if frac < 0.65:
        return "mid"
    return "contact_late"


def action_mask_from_executed(executed_actions: int, num_actions_chunk: int = 8, action_dim: int = 7) -> np.ndarray:
    """Build the exact boolean (chunk, dim) mask matching RolloutWorkerActor."""
    valid_steps = max(0, min(int(executed_actions), num_actions_chunk))
    mask = np.zeros((num_actions_chunk, action_dim), dtype=bool)
    if valid_steps > 0:
        mask[:valid_steps, :] = True
    return mask


def select_stratified_panel(
    episodes: Sequence[Dict[str, Any]],
    *,
    target_chunks: int = 64,
) -> List[Tuple[int, int]]:
    """Select ``target_chunks`` (episode_idx, chunk_idx) pairs stratified across
    outcomes (success/failure), trajectory phases (early/mid/contact_late), and tasks.

    Returns a deterministic list of unique ``(ep_idx, chunk_idx)`` tuples.
    Raises ValueError if fewer than ``target_chunks`` total chunks exist.
    """
    if target_chunks <= 0 or target_chunks % 16 != 0:
        raise ValueError(f"target_chunks must be a positive multiple of 16, got {target_chunks}")

    all_candidates: List[Tuple[int, int]] = []
    buckets: Dict[Tuple[bool, str, int], List[Tuple[int, int]]] = defaultdict(list)

    for ep_idx, ep in enumerate(episodes):
        chunks = ep["chunks"]
        total = len(chunks)
        success = bool(ep["success"])
        task_id = int(ep["task_id"])
        for c_idx in range(total):
            key = (ep_idx, c_idx)
            all_candidates.append(key)
            phase = classify_phase(c_idx, total)
            buckets[(success, phase, task_id)].append(key)

    if len(all_candidates) < target_chunks:
        raise ValueError(
            f"Only {len(all_candidates)} total chunks available across {len(episodes)} episodes; "
            f"need at least {target_chunks}"
        )

    # Round-robin across outcomes x phases x tasks so both success and failure,
    # all three phases, and all represented tasks receive balanced coverage.
    outcomes = sorted({k[0] for k in buckets}, reverse=True)  # True, False
    tasks = sorted({k[2] for k in buckets})
    cursors: Dict[Tuple[bool, str, int], int] = {}
    ordered_buckets: Dict[Tuple[bool, str, int], List[Tuple[int, int]]] = {}
    for k, items in buckets.items():
        # Spread picks within each bucket evenly from start to end of the bucket.
        n = len(items)
        order = []
        used = set()
        step_order = [int(round(i * (n - 1) / max(n - 1, 1))) for i in range(n)] if n > 1 else [0]
        # Interleave middle, start, end for maximum diversity.
        lo, hi = 0, n - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if mid not in used:
                order.append(items[mid])
                used.add(mid)
            if lo not in used:
                order.append(items[lo])
                used.add(lo)
            if hi not in used:
                order.append(items[hi])
                used.add(hi)
            lo += 1
            hi -= 1
        for idx in step_order:
            if idx not in used:
                order.append(items[idx])
                used.add(idx)
        ordered_buckets[k] = order
        cursors[k] = 0

    selected: List[Tuple[int, int]] = []
    seen = set()

    # Phase 1: Interleave (outcome, phase) strata, cycling through tasks in each stratum.
    task_offset = 0
    while len(selected) < target_chunks:
        progressed = False
        for outcome in outcomes:
            for phase in PHASES:
                # Try to pick 1 chunk from this (outcome, phase) across rotating tasks.
                picked = False
                for t_shift in range(len(tasks)):
                    task_id = tasks[(task_offset + t_shift) % len(tasks)]
                    bkey = (outcome, phase, task_id)
                    if bkey not in ordered_buckets:
                        continue
                    cur = cursors[bkey]
                    items = ordered_buckets[bkey]
                    while cur < len(items) and items[cur] in seen:
                        cur += 1
                    cursors[bkey] = cur
                    if cur < len(items):
                        item = items[cur]
                        cursors[bkey] = cur + 1
                        seen.add(item)
                        selected.append(item)
                        progressed = True
                        picked = True
                        task_offset = (task_offset + t_shift + 1) % max(len(tasks), 1)
                        break
                if len(selected) >= target_chunks:
                    break
                if not picked:
                    continue
            if len(selected) >= target_chunks:
                break
        if not progressed:
            break

    if len(selected) < target_chunks:
        for item in all_candidates:
            if item not in seen:
                seen.add(item)
                selected.append(item)
                if len(selected) >= target_chunks:
                    break

    return selected


def decode_tokens_to_env_actions(
    tokens: np.ndarray,
    *,
    n_action_bins: int = 256,
    bin_centers: Optional[np.ndarray] = None,
    unnormalize_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Decode discrete action token IDs ``(..., 8, 7)`` into continuous env actions."""
    tok = np.asarray(tokens, dtype=np.int64)
    if bin_centers is None:
        # Standard OpenVLA uniform bin centers in [-1, 1].
        edges = np.linspace(-1.0, 1.0, n_action_bins + 1, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
    else:
        centers = np.asarray(bin_centers, dtype=np.float64)
    actions_from_tokens = (n_action_bins - 1) - tok
    clipped = np.clip(actions_from_tokens, 0, centers.shape[0] - 1)
    norm_actions = centers[clipped]
    if unnormalize_fn is None:
        return norm_actions.astype(np.float64, copy=False)
    orig_shape = norm_actions.shape
    flat = norm_actions.reshape(-1, orig_shape[-1])
    unnorm = np.asarray(unnormalize_fn(flat), dtype=np.float64)
    return unnorm.reshape(orig_shape)


def _logsoftmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def compare_distributions(
    old_logits: np.ndarray,
    new_logits: np.ndarray,
    masks: np.ndarray,
    *,
    behavior_tokens: Optional[np.ndarray] = None,
    n_action_bins: int = 256,
    bin_centers: Optional[np.ndarray] = None,
    unnormalize_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Compute per-token distribution & physical robot-command parity arrays in float64.

    Shapes:
      old_logits, new_logits: (N, 8, 7, V)
      masks:                  (N, 8, 7) bool
      behavior_tokens:        optional (N, 8, 7) int64 real executed action tokens
    """
    old = np.asarray(old_logits, dtype=np.float64)
    new = np.asarray(new_logits, dtype=np.float64)
    mask = np.asarray(masks, dtype=bool)
    if old.shape != new.shape:
        raise ValueError(f"Logit shape mismatch: {old.shape} vs {new.shape}")
    if mask.shape != old.shape[:3]:
        raise ValueError(f"Mask shape mismatch: {mask.shape} vs {old.shape[:3]}")

    lo = _logsoftmax_f64(old)
    ln = _logsoftmax_f64(new)
    po = np.exp(lo)
    pn = np.exp(ln)

    ent_old = -(po * lo).sum(axis=-1)
    ent_new = -(pn * ln).sum(axis=-1)
    kl_old_new = (po * (lo - ln)).sum(axis=-1)
    kl_new_old = (pn * (ln - lo)).sum(axis=-1)
    top1_old = np.argmax(old, axis=-1)
    top1_new = np.argmax(new, axis=-1)
    top1_flip = (top1_old != top1_new).astype(np.float64)
    abs_logit_delta = np.max(np.abs(old - new), axis=-1)

    if behavior_tokens is not None:
        tok = np.asarray(behavior_tokens, dtype=np.int64)
        if tok.shape != mask.shape:
            raise ValueError(f"behavior_tokens shape mismatch: {tok.shape} vs {mask.shape}")
        tok_clipped = np.clip(tok, 0, old.shape[-1] - 1)
        log_ratio = np.take_along_axis(ln - lo, tok_clipped[..., None], axis=-1)[..., 0]
    else:
        log_ratio = np.take_along_axis(ln - lo, top1_old[..., None], axis=-1)[..., 0]
    abs_log_ratio = np.abs(log_ratio)
    gipo_coeff = np.exp(-0.5 * np.square(log_ratio))

    # Decoded physical robot actions for greedy argmax commands.
    act_old = decode_tokens_to_env_actions(
        top1_old, n_action_bins=n_action_bins, bin_centers=bin_centers, unnormalize_fn=unnormalize_fn
    )
    act_new = decode_tokens_to_env_actions(
        top1_new, n_action_bins=n_action_bins, bin_centers=bin_centers, unnormalize_fn=unnormalize_fn
    )
    act_diff = act_new - act_old  # (N, 8, 7)
    pos_l2 = np.linalg.norm(act_diff[..., 0:3], axis=-1)  # (N, 8)
    rot_l2 = np.linalg.norm(act_diff[..., 3:6], axis=-1)  # (N, 8)
    action_l2 = np.linalg.norm(act_diff, axis=-1)  # (N, 8)
    gripper_old = act_old[..., 6]
    gripper_new = act_new[..., 6]
    gripper_flip = ((gripper_old >= 0.0) != (gripper_new >= 0.0)).astype(np.float64)  # (N, 8)

    result = {
        "kl_old_new": kl_old_new,
        "kl_new_old": kl_new_old,
        "entropy_old": ent_old,
        "entropy_new": ent_new,
        "entropy_delta": ent_new - ent_old,
        "top1_flip": top1_flip,
        "behavior_log_ratio": log_ratio,
        "behavior_abs_log_ratio": abs_log_ratio,
        "gipo_coeff": gipo_coeff,
        "max_abs_logit_delta_token": abs_logit_delta,
        "abs_action_delta": np.abs(act_diff),
        "pos_l2": pos_l2,
        "rot_l2": rot_l2,
        "action_l2": action_l2,
        "gripper_flip": gripper_flip,
    }
    for name in ("kl_old_new", "kl_new_old", "entropy_old", "entropy_new", "behavior_log_ratio"):
        if not np.isfinite(result[name][mask]).all():
            raise ValueError(f"Nonfinite metric encountered in {name}")
    return result


def _summarize_subset(arrays: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
    valid_tokens = int(mask.sum())
    if valid_tokens == 0:
        return {"valid_tokens": 0}
    step_mask = mask.any(axis=-1)  # (N, 8)
    valid_steps = int(step_mask.sum())
    kl_vals = arrays["kl_old_new"][mask]
    abs_lr = arrays["behavior_abs_log_ratio"][mask]
    out: Dict[str, Any] = {
        "valid_tokens": valid_tokens,
        "valid_action_steps": valid_steps,
        "kl_old_new": float(kl_vals.mean()),
        "kl_p95": float(np.quantile(kl_vals, 0.95)),
        "kl_max": float(kl_vals.max()),
        "kl_new_old": float(arrays["kl_new_old"][mask].mean()),
        "entropy_old": float(arrays["entropy_old"][mask].mean()),
        "entropy_new": float(arrays["entropy_new"][mask].mean()),
        "entropy_delta": float(arrays["entropy_delta"][mask].mean()),
        "top1_flip": float(arrays["top1_flip"][mask].mean()),
        "behavior_log_ratio": float(arrays["behavior_log_ratio"][mask].mean()),
        "behavior_abs_log_ratio": float(abs_lr.mean()),
        "behavior_abs_log_ratio_p95": float(np.quantile(abs_lr, 0.95)),
        "gipo_coeff_mean": float(arrays["gipo_coeff"][mask].mean()),
        "max_abs_logit_delta": float(arrays["max_abs_logit_delta_token"][mask].max()),
        "mean_abs_action_delta": float(arrays["abs_action_delta"][mask].mean()),
    }
    if valid_steps > 0:
        pos = arrays["pos_l2"][step_mask]
        rot = arrays["rot_l2"][step_mask]
        act = arrays["action_l2"][step_mask]
        grip = arrays["gripper_flip"][step_mask]
        out.update(
            pos_l2_mean=float(pos.mean()),
            pos_l2_p95=float(np.quantile(pos, 0.95)),
            pos_l2_max=float(pos.max()),
            rot_l2_mean=float(rot.mean()),
            rot_l2_p95=float(np.quantile(rot, 0.95)),
            action_l2_mean=float(act.mean()),
            gripper_flip_rate=float(grip.mean()),
        )
    return out


def summarize_paired_report(
    old_logits: np.ndarray,
    new_logits: np.ndarray,
    sample_metas: Sequence[Dict[str, Any]],
    *,
    behavior_tokens: Optional[np.ndarray] = None,
    old_values: Optional[np.ndarray] = None,
    new_values: Optional[np.ndarray] = None,
    n_action_bins: int = 256,
    bin_centers: Optional[np.ndarray] = None,
    unnormalize_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Produce full stratified parity summary across tasks, phases, outcomes, and dims."""
    masks = np.stack([np.asarray(m["action_mask"], dtype=bool) for m in sample_metas])
    arrays = compare_distributions(
        old_logits,
        new_logits,
        masks,
        behavior_tokens=behavior_tokens,
        n_action_bins=n_action_bins,
        bin_centers=bin_centers,
        unnormalize_fn=unnormalize_fn,
    )
    summary = _summarize_subset(arrays, masks)
    if old_values is not None and new_values is not None:
        vdiff = np.abs(np.asarray(old_values, dtype=np.float64) - np.asarray(new_values, dtype=np.float64))
        summary["mean_abs_value_delta"] = float(vdiff.mean())
        summary["max_abs_value_delta"] = float(vdiff.max())

    by_dim = []
    for dim in range(masks.shape[2]):
        dmask = np.zeros_like(masks)
        dmask[:, :, dim] = masks[:, :, dim]
        entry = _summarize_subset(arrays, dmask)
        entry["action_dim"] = dim
        entry["dim_name"] = ACTION_DIM_NAMES[dim] if dim < len(ACTION_DIM_NAMES) else f"dim_{dim}"
        by_dim.append(entry)

    by_task = {}
    task_ids = sorted({int(m["task_id"]) for m in sample_metas})
    for tid in task_ids:
        tmask = np.zeros_like(masks)
        for i, m in enumerate(sample_metas):
            if int(m["task_id"]) == tid:
                tmask[i] = masks[i]
        by_task[str(tid)] = _summarize_subset(arrays, tmask)

    by_phase = {}
    for phase in PHASES:
        pmask = np.zeros_like(masks)
        for i, m in enumerate(sample_metas):
            if m.get("phase") == phase:
                pmask[i] = masks[i]
        if pmask.any():
            by_phase[phase] = _summarize_subset(arrays, pmask)

    by_outcome = {}
    for label, flag in (("success", True), ("failure", False)):
        omask = np.zeros_like(masks)
        for i, m in enumerate(sample_metas):
            if bool(m.get("success")) is flag:
                omask[i] = masks[i]
        if omask.any():
            by_outcome[label] = _summarize_subset(arrays, omask)

    return {
        "summary": summary,
        "by_action_dim": by_dim,
        "by_task": by_task,
        "by_phase": by_phase,
        "by_outcome": by_outcome,
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_vals = values[order]
    n = len(values)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def cross_dim_correlation(x_values: Sequence[float], y_values: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute Pearson r and Spearman rho across action dimensions."""
    x = np.asarray(x_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    if x.shape != y.shape or x.size < 2:
        return {"pearson_r": None, "spearman_rho": None}

    def _pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        sa = float(np.std(a))
        sb = float(np.std(b))
        if sa <= 1e-15 or sb <= 1e-15:
            return None
        val = float(np.corrcoef(a, b)[0, 1])
        return val if math.isfinite(val) else None

    return {
        "pearson_r": _pearson(x, y),
        "spearman_rho": _pearson(_ranks(x), _ranks(y)),
    }


def compute_segment_gae(
    rewards: Sequence[float],
    terminated: Sequence[bool],
    truncated: Sequence[bool],
    values: Sequence[float],
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    bootstrap_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact ReverseGAE advantages & returns matching ``jit_gae.ReverseGAE``."""
    import torch
    from types import SimpleNamespace
    try:
        from ..engine.jit_gae import ReverseGAE
    except ImportError:
        from jit_gae import ReverseGAE

    n = len(rewards)
    if not (len(terminated) == len(truncated) == len(values) == n):
        raise ValueError("Segment reward/done/value lengths must match")
    if n == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    seg = {
        0: {
            "rewards": list(rewards),
            "terminated": [bool(x) for x in terminated],
            "truncated": [bool(x) for x in truncated],
            "gamma": float(gamma),
            "lambda_": float(gae_lambda),
        }
    }
    gae = ReverseGAE(seg, device=torch.device("cpu"))
    nodes = []
    val_map = {}
    if not terminated[-1] and not truncated[-1]:
        nodes.append(SimpleNamespace(segment=0, index=n, bootstrap=True, selected=None))
        val_map[(0, n)] = torch.tensor(float(bootstrap_value), dtype=torch.float32)
    for idx in range(n - 1, -1, -1):
        nodes.append(SimpleNamespace(segment=0, index=idx, bootstrap=False, selected=idx))
        val_map[(0, idx)] = torch.tensor(float(values[idx]), dtype=torch.float32)
    bundle = SimpleNamespace(nodes=nodes, selected=list(range(n)))
    adv, ret = gae.consume(bundle, val_map)
    return adv.numpy(), ret.numpy()
