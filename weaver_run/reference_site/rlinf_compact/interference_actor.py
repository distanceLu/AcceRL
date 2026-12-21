"""Replay one compact update prefix for the co-residency timing trial.

The caller holds compact.install's generator open, so the normalizer still
checks the entire physical update and applies the original 4096-row divisor.
Only upstream run_training consumes the original inputs and steps AdamW.
"""
from functools import wraps
import hashlib
import math
import time

import torch

from .align import _Grid, _Replay, _check_optimizer, _containers, _steps
from .compact import MICRO


def _snapshot(value):
    # Even if a future forward modifies a tensor, the actual training batch
    # must remain untouched. Only retain the small timed prefix on its device.
    if isinstance(value, dict):
        return {k: _snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(v) for v in value)
    if torch.is_tensor(value):
        return value.detach().clone()
    if value is None:
        return None
    raise ValueError("unsupported physical micro-batch leaf")


def _fingerprints(batches):
    """Hash ordered batches with all fields, shapes and padding included."""
    h = hashlib.sha256()
    digests = []

    def visit(value):
        if isinstance(value, dict):
            h.update(repr(('dict', sorted(value))).encode())
            for k in sorted(value):
                visit(value[k])
        elif isinstance(value, (list, tuple)):
            h.update(repr((type(value).__name__, len(value))).encode())
            for v in value:
                visit(v)
        elif value is None:
            h.update(b'None')
        else:
            h.update(repr((str(value.dtype), tuple(value.shape))).encode())
            h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())

    for batch in batches:
        visit(batch)
        digests.append(h.hexdigest())
    return digests


def _gradient_max(params):
    # Infinity norm propagates NaN and Inf without materializing a full-size
    # boolean or FP32 copy of the model gradients. No gradient clipping here.
    if any(p.grad is None for p in params):
        raise RuntimeError('missing gradient on an actor parameter')
    return float(torch.stack([torch.linalg.vector_norm(p.grad.detach(), ord=float('inf'))
                              for p in params]).max())


def _probe(actor, physical):
    from .interference import PLAN, run_actor

    width = max(a for _, a, _ in PLAN)
    params = [p for g in actor.optimizer.param_groups for p in g['params']]
    grid = _Grid(actor, params[0].device)
    device = grid.device
    cuda = device.type == 'cuda'
    full_rows = actor._weaver_physical_rows
    original_finite = actor._weaver_finite

    def setup():
        if (not 0 < width <= len(physical) or len(physical) * MICRO != full_rows
                or any(len(b['prev_logprobs']) != MICRO for b in physical)):
            raise ValueError('invalid physical update width')
        before = _check_optimizer(actor, params, grid)
        batches = _snapshot(physical[:width])
        return before, batches, _fingerprints(batches), _Replay(actor.model, device)

    steps, batches, digests, state = grid.local(setup, 'replay input')

    def restore():
        actor.optimizer.zero_grad(set_to_none=True)
        actor._weaver_finite = original_finite
        state.restore()

    def replay(count):
        grid.check(type(count) is int and 0 < count <= width, 'invalid replay count')
        agreed, = grid.scalars([count])
        grid.check(agreed == count * grid.world, 'replay count mismatch')
        grid.local(restore, 'actor RNG and buffers')
        grid.barrier()
        metrics, times = {}, []
        try:
            start = time.monotonic_ns()
            prev = start
            for i in range(count):
                # Use the installed bound method, including compact.normalized,
                # FSDP no_sync for nonfinal micro-batches and loss accounting.
                actor.train_micro_batch(micro_batch=_containers(batches[i]), metrics=metrics,
                                        is_last=i + 1 == count, global_batch_rows=full_rows)
                if cuda:
                    torch.cuda.synchronize(device)
                now = time.monotonic_ns()
                times.append((now - prev) / 1e9)
                prev = now
            grad = grid.local(lambda: _gradient_max(params), 'actor gradients')
            loss = metrics.get('actor/total_loss', ())
            finite = (actor._weaver_finite and len(loss) == count and math.isfinite(grad)
                      and all(math.isfinite(float(v)) for v in loss))
            grid.check(finite, 'nonfinite loss or gradient during actor replay')
            grid.check(steps == _steps(actor.optimizer, params), 'actor replay advanced AdamW')
            # interference._session resets peak statistics before each phase.
            return dict(micro_s=times, input_sha256=digests[count - 1],
                        finite=bool(finite), grad_abs_max=grad, physical_rows=full_rows,
                        train_begin_ns=start, train_end_ns=prev,
                        peak_allocated=torch.cuda.max_memory_allocated(device) if cuda else 0,
                        peak_reserved=torch.cuda.max_memory_reserved(device) if cuda else 0)
        finally:
            restore()

    try:
        run_actor(actor, replay)
        grid.check(grid.local(lambda: _fingerprints(batches), 'actor input audit') == digests,
                   'actor replay modified input tensors')
        grid.check(steps == _steps(actor.optimizer, params), 'probe advanced AdamW')
    finally:
        restore()


def install(cls):
    if getattr(cls, '_weaver_interference_actor', False):
        raise RuntimeError('duplicate actor interference installation')
    if getattr(cls, '_weaver_compact_mode', None) != 'compact':
        raise RuntimeError('install compact before the actor interference probe')
    original = cls._global_batches

    @wraps(original)
    def instrumented(self):
        for physical in original(self):
            if not getattr(self, '_weaver_interference_started', False):
                self._weaver_interference_started = True
                _probe(self, physical)
            yield physical

    cls._global_batches = instrumented
    cls._weaver_interference_actor = True
