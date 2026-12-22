"""First-update dense A/A vs compact B diagnostics on the pinned RLinf actor.

This path intentionally incurs extra forward/backward passes. It must not be
used as a steady-state benchmark. Only upstream run_training steps the live
optimizer. Shadow AdamW uses cloned state, rounded at the native parameter dtype.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.distributed as dist


# Operational screening limits, not claims about statistical equivalence.
LIMITS = dict(gradient_cosine_min=0.995, gradient_rel_l2_max=0.10,
              loss_abs_floor=5e-4, loss_abs_fraction=0.01,
              token_logprob_rmse_max=0.01, update_rel_l2_max=0.30)
_CHUNK = 4 * 1024 * 1024


class _Grid:
    """All reductions use the same process group as FSDP's norm clipping."""

    def __init__(self, actor, device):
        self.group = actor._strategy._dp_group
        self.device = device
        self.world = dist.get_world_size(self.group) if dist.is_initialized() else 1
        self.rank = dist.get_rank(self.group) if dist.is_initialized() else 0
        if self.world != actor._world_size or self.rank != actor._rank:
            raise RuntimeError("alignment requires a single FSDP data-parallel group")
        if device.type == "cuda" and self.world != 4:
            raise RuntimeError("alignment requires four CUDA ranks")

    def reduce(self, x, op=dist.ReduceOp.SUM):
        if self.world != 1:
            dist.all_reduce(x, op=op, group=self.group)
        return x

    def scalars(self, values, op=dist.ReduceOp.SUM):
        return self.reduce(torch.tensor(values, device=self.device, dtype=torch.float64), op).tolist()

    def check(self, ok, message):
        # Keep all ranks on the same side of every preflight or numerical gate.
        if self.scalars([int(not ok)])[0]:
            raise RuntimeError(message)

    def local(self, fn, phase):
        try:
            result, error = fn(), ""
        except Exception as exc:
            result, error = None, f" ({exc!r})"
        self.check(not error, f"alignment {phase} failed on one or more ranks{error}")
        return result

    def barrier(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if self.world != 1:
            dist.barrier(group=self.group)


def _containers(value):
    # put_tensor_device and OpenVLA-OFT preprocess_for_train mutate containers.
    # Reusing them would move an entire global batch into GPU memory on replay.
    if isinstance(value, dict):
        return {k: _containers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_containers(v) for v in value)
    return value


def _leaves(value, path):
    if isinstance(value, dict):
        for k in sorted(value):
            yield from _leaves(value[k], path + "." + k)
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            yield from _leaves(v, path + "." + str(i))
    elif torch.is_tensor(value):
        yield path, value
    else:
        raise ValueError(f"unsupported input at {path}")


def _digest(batches):
    digests = {}
    masks = []
    keys = ("advantages", "loss_mask", "loss_mask_ratio", "prev_logprobs", "forward_inputs")
    for batch in batches:
        mask = batch["loss_mask"].detach().cpu().bool()
        masks.append(mask)
        selected = mask.reshape(len(mask), -1).any(1).nonzero().flatten()
        for key in keys:
            for path, tensor in _leaves(batch[key], key):
                if tensor.size(0) != len(mask):
                    raise ValueError(f"unexpected action batch field size for {path}")
                field = (path, str(tensor.dtype), tuple(tensor.shape[1:]))
                if field not in digests:
                    digests[field] = hashlib.sha256()
                if selected.numel():
                    rows = tensor.detach().index_select(0, selected.to(tensor.device))
                    digests[field].update(rows.contiguous().view(torch.uint8).cpu().numpy())
    total = hashlib.sha256()
    for field in sorted(digests):
        total.update(repr(field).encode())
        total.update(digests[field].digest())
    return total.hexdigest(), torch.cat(masks)


def _validate(dense, packed, indices):
    a, mask = _digest(dense)
    b, subset = _digest(packed)
    if a != b or indices.numel() != len(subset):
        raise ValueError("repacked inputs differ from ordered original live rows")
    live = mask.reshape(len(mask), -1).any(1).nonzero().flatten()
    present = subset.reshape(len(subset), -1).any(1)
    if not (indices.ndim == 1 and indices.dtype == torch.long
            and torch.equal(indices[present], live) and (indices[~present] == -1).all()):
        raise ValueError("invalid compact row ownership or padding")
    return dict(rows=len(mask), live=len(live), packed_rows=len(subset),
                active_actions=int(mask.sum()), dense_sha256=a, packed_sha256=b,
                live_index_sha256=hashlib.sha256(live.contiguous().numpy()).hexdigest())


class _Replay:
    """Restore startup state before *and after* each pass, even on failure."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.py_state = random.getstate()
        self.np_state = np.random.get_state()
        self.cpu_state = torch.get_rng_state()
        self.cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        self.buffers = {name: tensor.detach().clone() for name, tensor in model.named_buffers()}

    @torch.no_grad()
    def restore(self):
        random.setstate(self.py_state)
        np.random.set_state(self.np_state)
        torch.set_rng_state(self.cpu_state)
        if self.cuda_state is not None:
            torch.cuda.set_rng_state(self.cuda_state, self.device)
        for name, buf in self.model.named_buffers():
            old = self.buffers[name]
            # FSDP may cast floating buffers on its lazy first forward.
            if buf.shape != old.shape:
                raise RuntimeError(f"unexpected mutable buffer {name}")
            if not torch.equal(buf, old):
                buf.copy_(old)


def _steps(optimizer, params):
    return tuple(int(optimizer.state[p]["step"].item()) for p in params)


def _check_optimizer(actor, params, grid):
    optimizer = actor.optimizer
    if type(optimizer) is not torch.optim.AdamW or actor.grad_scaler.is_enabled():
        raise ValueError("requires native AdamW and disabled grad scaler")
    if not actor.model.training or actor.critic_warmup_steps:
        raise ValueError("actor must be in policy training mode")
    if grid.device.type == "cuda":
        cfg = actor.cfg.actor.fsdp_config
        if cfg.sharding_strategy not in ("full_shard", "shard_grad_op") or cfg.use_orig_params:
            raise ValueError("unsupported FSDP shard layout")
        if any(p.dtype != torch.bfloat16 for p in params):
            raise ValueError("expected BF16 trainable parameter shards")
    for group in optimizer.param_groups:
        if any(group.get(k) for k in ("differentiable", "capturable", "amsgrad", "maximize")):
            raise ValueError("unverified AdamW configuration")
    for p in params:
        if not p.is_contiguous() or p.device != grid.device or p.numel() == 0:
            raise ValueError("requires nonempty contiguous local parameter shards")
        if set(optimizer.state.get(p, {})) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("expected restored standard AdamW state")
    return _steps(optimizer, params)


@torch.no_grad()
def _shadow_step(optimizer, params):
    """Replay native AdamW on private chunks without updating the real optimizer.

    Retain only rounded post-step weights. Two full moment copies per GPU would
    otherwise compete with FSDP and the activations needed by subsequent passes.
    """
    groups = {p: g for g in optimizer.param_groups for p in g["params"]}
    result = []
    for p in params:
        old = optimizer.state[p]
        updated = torch.empty_like(p)
        for start in range(0, p.numel(), _CHUNK):
            chunk = slice(start, start + _CHUNK)
            shard = torch.nn.Parameter(p.detach().view(-1)[chunk].clone())
            shard.grad = p.grad.detach().view(-1)[chunk].clone()
            group = dict(groups[p], params=[shard])
            shadow = torch.optim.AdamW([group])
            shadow.state[shard] = {
                "step": old["step"].detach().clone(),
                "exp_avg": old["exp_avg"].view(-1)[chunk].clone(),
                "exp_avg_sq": old["exp_avg_sq"].view(-1)[chunk].clone(),
            }
            shadow.step()
            updated.view(-1)[chunk].copy_(shard)
            del shadow, shard
        result.append(updated)
    return result


def _describe(row, peak):
    count, ref2, got2, difference2, product, total_abs, changed, active_a, active_b = row
    a, b, diff = math.sqrt(ref2), math.sqrt(got2), math.sqrt(difference2)
    if not all(math.isfinite(v) for v in (*row, peak)):
        raise ValueError("nonfinite tensor comparison")
    cosine = product / (a * b) if a and b else float(a == b)
    return dict(count=int(count), reference_norm=a, norm=b, diff_norm=diff,
                relative_l2=diff / max(a, 1e-30), cosine=max(-1., min(1., cosine)),
                rmse=diff / math.sqrt(max(count, 1)), max_abs=peak,
                mean_abs=total_abs / max(count, 1), differing=int(changed),
                reference_nonzero=int(active_a), nonzero=int(active_b))


@torch.no_grad()
def _compare(grid, references, actuals, origins=None):
    """Reduce sufficient statistics across shards, never average local cosines."""
    sums = torch.zeros((len(references), 9), dtype=torch.float64, device=grid.device)
    maxima = torch.zeros(len(references), dtype=torch.float64, device=grid.device)
    for i, (a, b) in enumerate(zip(references, actuals, strict=True)):
        for start in range(0, a.numel(), _CHUNK):
            chunk = slice(start, start + _CHUNK)
            x = a.view(-1)[chunk].float()
            y = b.view(-1)[chunk].float()
            if origins is not None:
                base = origins[i].view(-1)[chunk].float()
                x, y = x - base, y - base
            diff = (x - y).abs()
            sums[i, 0] += x.numel()
            sums[i, 1:] += torch.stack([
                (x * x).sum(dtype=torch.float64), (y * y).sum(dtype=torch.float64),
                (diff * diff).sum(dtype=torch.float64), (x * y).sum(dtype=torch.float64),
                diff.sum(dtype=torch.float64), diff.count_nonzero().double(),
                x.count_nonzero().double(), y.count_nonzero().double(),
            ])
            maxima[i] = torch.maximum(maxima[i], diff.max())
    grid.reduce(sums)
    grid.reduce(maxima, dist.ReduceOp.MAX)
    overall = _describe(sums.sum(0).tolist(), maxima.max().item())
    if len(references) > 1:
        overall["per_shard"] = [_describe(x, y) for x, y in zip(sums.tolist(), maxima.tolist())]
    return overall


def _measure(actor, batches, rows, train, grid):
    """Use the actual bound upstream method, including its FSDP no_sync path."""
    device = grid.device
    outputs, metrics = [], {}

    def capture(module, args, result):
        outputs.append(result["logprobs"].detach().clone())

    actor.optimizer.zero_grad(set_to_none=True)
    grid.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start_bytes = torch.cuda.memory_allocated(device)
    handle = actor.model.register_forward_hook(capture)
    started = time.perf_counter()
    try:
        for i, batch in enumerate(batches):
            train(micro_batch=_containers(batch), metrics=metrics,
                  is_last=i + 1 == len(batches), global_batch_rows=rows)
    finally:
        handle.remove()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    extra = peak - start_bytes if device.type == "cuda" else 0
    grid.check(len(outputs) == len(batches), "missing actor forward outputs")
    mask = torch.cat([b["loss_mask"].detach().bool() for b in batches])
    logprobs = torch.cat(outputs).reshape(*mask.shape, -1)[mask.to(device)].contiguous()
    grid.check(bool(torch.isfinite(logprobs).all()), "nonfinite active log probabilities")
    counts = [int(b["loss_mask"].sum()) for b in batches]
    def weighted(key):
        return sum(n * float(m) for n, m in zip(counts, metrics[key], strict=True))
    # The upstream total_loss already includes the fixed global denominator.
    # policy_loss_abs is logged before this scaling, KL/clip are token means.
    abs_policy = sum(len(b["loss_mask"]) * float(v) for b, v in
                     zip(batches, metrics["actor/policy_loss_abs"], strict=True)) / rows
    values = grid.scalars([
        sum(metrics["actor/total_loss"]), abs_policy, sum(counts),
        weighted("actor/approx_kl"), weighted("actor/clip_fraction"),
    ])
    if values[2] == 0 or not all(map(math.isfinite, values)):
        raise ValueError("no active actions or nonfinite global metrics")
    critical, peak_all, excess = grid.scalars([elapsed, peak, extra], dist.ReduceOp.MAX)
    summary = dict(micro_batches=len(batches), global_loss=values[0] / grid.world,
                   abs_policy_loss=values[1] / grid.world, valid_actions=int(values[2]),
                   valid_kl=values[3] / values[2], valid_clip=values[4] / values[2],
                   local_s=elapsed, slowest_s=critical, max_allocated_bytes=int(peak_all),
                   max_increment_bytes=int(excess))
    return summary, logprobs


def _gate(ref, measured, comparison):
    loss_tol = max(LIMITS["loss_abs_floor"], ref["abs_policy_loss"] * LIMITS["loss_abs_fraction"])
    comparison["loss_abs_error"] = abs(measured["global_loss"] - ref["global_loss"])
    comparison["loss_tolerance"] = loss_tol
    checks = {
        "loss": comparison["loss_abs_error"] <= loss_tol,
        "gradient_cosine": comparison["gradient"]["cosine"] >= LIMITS["gradient_cosine_min"],
        "gradient_rel_l2": comparison["gradient"]["relative_l2"] <= LIMITS["gradient_rel_l2_max"],
        "token_logprob_rmse": comparison["logprobs"]["rmse"] <= LIMITS["token_logprob_rmse_max"],
        "adamw_delta": comparison["update"]["relative_l2"] <= LIMITS["update_rel_l2_max"],
        "adamw_nonzero": min(comparison["update"]["reference_nonzero"],
                             comparison["update"]["nonzero"]) > 0,
        "actions": measured["valid_actions"] == ref["valid_actions"],
    }
    return [key for key, passed in checks.items() if not passed]


def _observe_real_update(actor, params, grid, steps, a, b, emit):
    # PyTorch iterates a live ordered dict of hooks. Removing one inside
    # its callback may invalidate the iteration. Pop the payload instead.
    pending = [(a, b, [p.detach().clone() for p in params])]

    @torch.no_grad()
    def audit(optimizer, args, kwargs):
        if not pending:
            return
        dense, compact, origin = pending.pop()
        try:
            dense_delta = _compare(grid, dense, params, origin)
            packed_delta = _compare(grid, compact, params, origin)
            current = grid.local(lambda: _steps(optimizer, params), "actual optimizer steps")
        except Exception as exc:
            emit(dict(event="alignment_actual", rank=grid.rank, passed=False, error=repr(exc)[:500]))
            raise
        valid = (current == tuple(v+1 for v in steps)
                 and max(dense_delta["relative_l2"], packed_delta["relative_l2"])
                 <= LIMITS["update_rel_l2_max"])
        failed = bool(grid.scalars([int(not valid)])[0])
        emit(dict(event="alignment_actual", rank=grid.rank, passed=not failed,
                  step_before=dict(Counter(steps)), step_after=dict(Counter(current)),
                  dense_to_real=dense_delta, packed_to_real=packed_delta))
        if failed:
            raise RuntimeError("alignment real optimizer step differs from shadow AdamW")
    actor.optimizer.register_step_post_hook(audit)


def probe(actor, dense, packed, emit, train_micro_batch, indices, *, migration=None):
    """Called once from _global_batches, before the live optimizer step."""
    optimizer = actor.optimizer
    params = [p for g in optimizer.param_groups for p in g["params"]]
    grid = _Grid(actor, params[0].device)
    report = dict(event="alignment", rank=grid.rank, world=grid.world, passed=False,
                  limits=LIMITS.copy(), failures=[])
    try:
        steps = grid.local(lambda: _check_optimizer(actor, params, grid), "optimizer")
        if migration is None:
            inputs = grid.local(lambda: _validate(dense, packed, indices), "input")
            control, repeat, candidate = "dense", "dense_repeat", "compact"
        else:
            inputs = migration.prepare(dense, packed, grid)
            control, repeat, candidate = "unbalanced", "unbalanced_repeat", "balanced"
            report["comparison"] = "local_compact_vs_balanced_compact"
        emit(dict(event="alignment_input", rank=grid.rank, **inputs))
        names = {p: name for name, p in actor.model.named_parameters()}
        shards = grid.local(lambda: [names[p] for p in params], "parameter names")
        report.update(shards=shards, steps=dict(Counter(steps)),
                      parameter_dtype=str(params[0].dtype), **inputs)
        grid.check(grid.scalars([len(params)], dist.ReduceOp.MAX)[0] == len(params),
                   "optimizer parameter counts differ across ranks")
        replay = _Replay(actor.model, grid.device)
        try:
            for label, batches in ((control, dense), (repeat, dense), (candidate, packed)):
                grid.local(replay.restore, "reset buffers and RNG")
                current, logprobs = _measure(
                    actor, batches, inputs["rows"], train_micro_batch, grid)
                report[label] = current
                grid.check(all(p.grad is not None and p.grad.is_contiguous() for p in params),
                           "missing or non-contiguous FSDP gradients")
                gradients = [p.grad.detach() for p in params]
                current["gradient_dtype"] = str(gradients[0].dtype)
                if label == control:
                    original_grad = [g.clone() for g in gradients]
                    original_logprobs = logprobs
                else:
                    key = "aa" if label == repeat else "ab"
                    reference = migration.matched(original_logprobs,grid) if migration is not None and key=="ab" else original_logprobs
                    report[key] = dict(gradient=_compare(grid, original_grad, gradients),
                                       logprobs=_compare(grid, [reference], [logprobs]))
                norm = actor._strategy.clip_grad_norm_(model=actor.model)
                grid.check(math.isfinite(norm) and norm > 0., "nonfinite or zero gradient")
                current["unclipped_grad_norm"] = float(norm)
                shadow = grid.local(lambda: _shadow_step(optimizer, params), "shadow AdamW")
                del gradients
                if label == control:
                    original_update = shadow
                else:
                    report[key]["update"] = _compare(grid, original_update, shadow, params)
                    why = _gate(report[control], current, report[key])
                    report["failures"].extend(key + "/" + k for k in why)
                    if label == repeat:
                        del shadow
                emit(dict(event="alignment_phase", rank=grid.rank, phase=label, **current))
        finally:
            optimizer.zero_grad(set_to_none=True)
            replay.restore()
        grid.check(steps == _steps(optimizer, params), "probe mutated AdamW steps")
        report["passed"] = not bool(grid.scalars([int(bool(report["failures"]))])[0])
        if report["passed"]:
            _observe_real_update(actor, params, grid, steps, original_update, shadow, emit)
    except Exception as exc:
        report["passed"] = False
        report["error"] = repr(exc)[:500]
        emit(report)
        raise
    emit(report)
    if not report["passed"]:
        raise RuntimeError(f"alignment rejected: {report['failures']}")
