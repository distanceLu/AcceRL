"""Opt-in row attribution at the native GRPO loss.

Keep only 32 row counts and sums on updates 1 and 4. The observer inserts
no forward, reduction, stream, weight exchange, sampling or loss recomputation.
Materialize already detached tensors after the normal scalar metrics are read.
All row sums are CPU diagnostics. Nothing is fed back into autograd.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time

LOSS = 'rlinf/algorithms/losses.py'
PIN = '92eaa111b77af96c7041a94edf30d9f32d767f351a3449f55d1a3c45634d4cf6'
UPDATES = (0, 3)


def check(ok, reason):
    if not ok:
        raise ValueError('row attribution: ' + reason)


def patch(raw):
    check(hashlib.sha256(raw).hexdigest() == PIN, 'unverified loss source')
    src = raw.decode('utf8')
    anchor = '    clip_fraction = masked_mean(clip_mask.float(), loss_mask_for_metrics)\n'
    check(src.count(anchor) == 1 and '_weaver_row_sink' not in src, 'unknown reduction')
    # The ContextVar is local to this mounted module in the specific worker.
    # Keep the native branch including its all-empty fast path unchanged.
    hook = ('    _sink = _weaver_row_sink.get()\n'
            '    if _sink is not None:\n'
            '        _sink.append((clip_mask.detach(), loss_mask_for_metrics.detach(), log_ratio.detach()))\n')
    out = src.replace(anchor, anchor + hook) + (
        '\nfrom contextvars import ContextVar as _WeaverVar\n'
        '_weaver_row_sink = _WeaverVar("weaver_rows", default=None)\n')
    compile(out, LOSS, 'exec')
    return out.encode('utf8')


@contextmanager
def capture():
    from rlinf.algorithms import losses
    var = losses._weaver_row_sink
    check(var.get() is None, 'nested capture')
    items = []
    token = var.set(items)
    try:
        yield items
    finally:
        var.reset(token)


def summarize(items, mask, micro):
    """Input mask is copied before the upstream method mutates its batch."""
    import numpy as np
    start = time.monotonic_ns()
    check(mask.shape == (32, 8) and mask.dtype == np.bool_, 'source shape')
    if not items and not mask.any():
        # A completely padded donor can return before the native loss.
        clip = np.zeros((32, 8, 7), bool)
        lr = np.zeros((32, 8, 7), np.float32)
    else:
        check(len(items) == 1, 'missing or duplicate loss observation')
        cm, lm, z = items.pop()
        clip, live, lr = [t.cpu().numpy().reshape(32, 8, 7) for t in (cm, lm, z)]
        check(clip.dtype == live.dtype == np.bool_ and lr.dtype == np.float32
              and np.all(live == mask[..., None]), 'loss mask or dtype changed')
    active = mask[..., None]
    values = np.where(active, lr, 0.).astype(np.float64)
    check(np.isfinite(values).all(), 'nonfinite valid log ratio')
    r = dict(actions=mask.sum(1).tolist(), clipped=(clip & active).sum((1, 2)).tolist(),
             negative_log_ratio=(-values.sum((1, 2))).tolist(),
             absolute_log_ratio=np.abs(values).sum((1, 2)).tolist())
    r['read_ns'] = time.monotonic_ns() - start
    validate(r, micro)
    return r


def validate(r, micro):
    a, k, z, b = (r[t] for t in ('actions', 'clipped', 'negative_log_ratio', 'absolute_log_ratio'))
    check(all(len(v) == 32 for v in (a, k, z, b)), 'row count')
    check(all(type(n) is type(v) is int and 0 <= n <= 8 and 0 <= v <= 7*n
              and math.isfinite(u) and math.isfinite(w) and w+1e-9 >= abs(u)
              and (n > 0 or u == w == 0.) for n,v,u,w in zip(a,k,z,b,strict=True)),
          'row capacity or padding')
    total = 7 * sum(a)
    check(sum(a) == micro['valid_actions'] and r['read_ns'] >= 0, 'mask mismatch')
    check(abs(sum(k) - total * micro['clip_fraction']) < .005, 'clip count mismatch')
    check(abs(math.fsum(z) / max(1, total) - micro['approx_kl']) < 1e-5, 'log ratio mismatch')


def evidence(root, trace):
    """Accept observations only with complete native loss/clock evidence."""
    check(trace['valid'], 'missing lag audit')
    parts = {}
    read_ns = 0
    for rank in range(4):
        p = Path(root) / 'lag' / f'actor{rank}.jsonl'
        check(p.resolve(strict=True) == p, 'log location')
        data = p.read_bytes()
        check(hashlib.sha256(data).hexdigest() == trace['log_sha256']['lag/'+p.name], 'changed log')
        for line in data.splitlines():
            row = json.loads(line)
            if row['event'] != 'update':
                continue
            u = row['index']
            for m in row['micro']:
                check(('rows' in m) == (u in UPDATES), 'scope drift')
                if u in UPDATES:
                    validate(m['rows'], m)
                    read_ns += m['rows']['read_ns']
                    parts.setdefault((row['step'], u), []).append(m)
    stats = []
    for cycle in trace['cycles']:
        for u in UPDATES:
            table = parts.pop((cycle['step'], u))
            prior = cycle['updates'][u]
            n = sum(m['valid_actions'] for m in table) * 7
            k = sum(sum(m['rows']['clipped']) for m in table)
            check(len(table) == 4*prior['micro_batches_per_rank'] and n == prior['valid_tokens']
                  and n > 0 and abs(k/n - prior['clip_fraction']) < 1e-6, 'aggregate mismatch')
            stats.append(dict(step=cycle['step'], index=u, micros=len(table), tokens=n, clipped=k))
    check(not parts, 'extra update')
    return dict(valid=True, ranks=4, updates=stats, total_rank_read_ns=read_ns)
