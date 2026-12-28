"""Causal admission of one complete rollout on the shared GRPO pipeline.

At the decision for D[d] the sampler has closed D[d-1]. The newest complete
optimizer trace is A[d-2]. Compare a forecast of first-update clipping with
the fraction of window time we might recover. This proxy predicts neither
reward nor lost gradients. A wait means a fresh generation, never a discard.
Only D9 (initial overlap calibration) is unconditional.
"""
import json
import math
import os
from pathlib import Path
import tempfile
import time

from . import slack
from .variants import ADAPTIVE

# Frozen from the first paired 401 window. Seconds per compacted micro and
# recoverable share of the shorter service, not device utilization fractions.
MICRO_S = 6.6
RECOVERABLE = 0.20
RULE = 'first_clip_vs_window_time_v2'


def require(ok, why):
    if not ok:
        raise ValueError('freshness: ' + why)


def _marker(work, d):
    require(type(d) is int and 9 <= d <= 13, 'data step')
    p = Path(work) / 'admission' / f'd{d}.json'
    require(p.resolve() == p, 'redirected decision')
    return p


def read(work, d):
    path = _marker(work, d)
    require(path.is_file(), 'missing decision')
    r = json.loads(path.read_bytes())
    require(r['rule'] == RULE and r['data_step'] == d and
            type(r['admit']) is bool and (d != 9 or r['admit']), 'decision identity')
    return r


def admitted(source, d):
    if d == 8:
        return False
    require(source is not None and type(d) is int and 9 <= d <= 13, 'missing plan')
    if isinstance(source, dict):
        flag = source.get(str(d))
        require(type(flag) is bool and (d != 9 or flag), 'invalid plan')
        return flag
    return read(source, d)['admit']


def _signals(work, d, prior, mode):
    """Never parse a line following index 3 of A[d-2], even during replay."""
    from .lag_trace import _weighted
    if d == 9:
        return [], None
    parts = {}
    selected = []
    for rank in range(4):
        path = work / 'lag' / f'actor{rank}.jsonl'
        require(path.resolve(strict=True) == path, 'actor log path')
        k = 0
        with path.open('rb') as f:
            for line in f:
                x = json.loads(line)
                require((x['role'], x['rank'], x['mode']) == ('actor', rank, mode),
                        'rank or protocol mismatch')
                if x['event'] == 'sync':
                    continue
                s, i = 8 + k // 4, k % 4
                v = s - 1 - int(admitted(prior, s))
                a = 4 * (s - 1) + i
                require((x['event'], x['step'], x['index'], x['behavior_version'],
                         x['actor_version'], x['adam_before'], x['adam_after']) ==
                        ('update', s, i, v, s-1, a, a+1), 'unsealed update or wrong policy age')
                micro = x['micro']
                require(1 <= len(micro) <= 128 and all(
                    type(m['valid_actions']) is int and 0 <= m['valid_actions'] <= 256
                    and math.isfinite(m['approx_kl']) and 0 <= m['clip_fraction'] <= 1
                    for m in micro), 'invalid microbatch')
                parts.setdefault((s, i), []).append(micro)
                selected.append((rank, s, i, a, v, micro))
                k += 1
                if k == (d - 9) * 4:
                    break
        require(k == (d - 9) * 4, 'incomplete optimizer history')
    out = []
    for s in range(8, d - 1):
        ticks = []
        for i in range(4):
            chunks = parts[s, i]
            require(len(chunks) == 4 and len({len(c) for c in chunks}) == 1, 'rank divergence')
            tick = _weighted([m for chunk in chunks for m in chunk])
            require(tick['valid_actions'] > 0, 'empty training signal')
            ticks.append(tick)
        out.append(dict(step=s, stale=admitted(prior, s), first=ticks[0], last=ticks[-1]))
    return out, slack.digest(selected)


def decide(d, previous_stale, history, actor_s, rollout_s, *, recoverable=RECOVERABLE):
    """Admit if predicted unclipped entry mass / second beats waiting.

    Two updates of the outer loop separate the last observed entry rate
    from the prediction target. After a *known* fresh generation break the
    trend. Do not presume access to that generation's unobserved gradients.
    """
    require(type(d) is int and 9 <= d <= 13 and type(previous_stale) is bool
            and 0 <= recoverable <= 1 and math.isfinite(actor_s + rollout_s)
            and min(actor_s, rollout_s) > 0, 'bad cost')
    require([x['step'] for x in history] == list(range(8, d - 1)) and
            all(type(x['stale']) is bool and all(0 <= x[k]['clip_fraction'] <= 1
                for k in ('first', 'last')) for x in history), 'noncausal clip history')
    saved = recoverable * min(actor_s, rollout_s)
    gain = saved / (actor_s + rollout_s)
    if not history:
        require(not previous_stale, 'D8 must be fresh')
        reference = 0.
        risk = None
        reason = 'bootstrap'
    else:
        require(not history[0]['stale'], 'bad initial policy')
        fresh = next(x for x in reversed(history) if not x['stale'])
        reference = fresh['first']['clip_fraction']
        latest = history[-1]
        if not previous_stale or not latest['stale']:
            risk = fresh['last']['clip_fraction']
            reason = 'reset'
        else:
            c1 = latest['first']['clip_fraction']
            slope = 0.
            if history[-2]['stale']:
                slope = max(0., c1 - history[-2]['first']['clip_fraction'])
            risk = min(1., max(latest['last']['clip_fraction'], c1 + 2*slope))
            reason = 'trend' if history[-2]['stale'] else 'level'
    threshold = reference + (1. - reference) * gain
    return dict(admit=risk is None or risk <= threshold, predictor=reason, predicted_clip=risk,
                fresh_entry=reference, threshold=threshold, estimated_saved_s=saved,
                actor_s=actor_s, rollout_s=rollout_s, recoverable=recoverable)


def _load_cost(work, seed, d):
    """Price an isolated pair of stages using only the preceding rollout."""
    from .group_trace import _group
    from .horizon import forecast as prices
    _, costs = prices(work / 'timeline', seed, d)
    groups = [g for r in range(4) for g in
              slack.prefix(work / 'groups' / f'env{r}.jsonl', (d-8)*32)[-32:]]
    require(len(groups) == 128 and all(g['event'] == 'group' and
            g['live_rows'] == _group(g['first_success'])['live_rows'] for g in groups),
            'inconsistent live-row workload')
    live = sum(g['live_rows'] for g in groups)
    # Each micro serves 32 rows on each of 4 ranks. Rounding happens per
    # update, so include one extra micro in the service approximation.
    actor_s = MICRO_S * (math.ceil(live / 128) + 1)
    rollout_s = 1024 * costs['fixed_s'] + max(costs['rows']) * costs['row_s']
    return live, slack.digest(costs), actor_s, rollout_s


def measured_credit(actor_s, rollout_s, elapsed_s):
    """Price the last shared window, limiting credit to the calibration.

    The counterfactual serial time is estimated. A long observed crossing
    can lower our confidence in sharing, but a fast one cannot buy credit
    above the initial cap. No unpaid work is carried across a refresh.
    """
    require(min(actor_s, rollout_s, elapsed_s) > 0
            and math.isfinite(actor_s + rollout_s + elapsed_s), 'invalid timing')
    potential = (actor_s + rollout_s - elapsed_s) / min(actor_s, rollout_s)
    return max(0., min(RECOVERABLE, potential))


def _previous(work, seed, d, mode):
    """Read the closed A[d-2] and D[d-1] boundaries on all eight peers."""
    from .horizon import load
    stamps = []
    for role, step in (('actor', d-2), ('worker', d-1)):
        for r in range(4):
            x = load(work / 'lag_runner' / f'{role}-{r}-{step}.json')
            require((x['role'], x['rank'], x['step'], x['version'], x['mode']) ==
                    (role, r, step, d-3, mode) and 0 < x['start_ns'] < x['end_ns'],
                    'unsealed peer clock')
            stamps.append((x['start_ns'], x['end_ns']))
    require(max(a for a,b in stamps) < min(b for a,b in stamps), 'no shared window')
    elapsed = (max(b for a,b in stamps) - min(a for a,b in stamps)) / 1e9
    _, key, actor, rollout = _load_cost(work, seed, d-1)
    return dict(data_step=d-1, actor_s=actor, rollout_s=rollout, elapsed_s=elapsed,
                clocks_sha256=slack.digest(stamps), pricing_sha256=key,
                credit=measured_credit(actor, rollout, elapsed))


def forecast(work, seed, d, prior, *, mode=ADAPTIVE):
    require(type(seed) is int and 0 < seed <= 1_000_000 and type(d) is int and 9 <= d <= 13
            and set(prior) == {str(i) for i in range(9, d)}, 'missing or future decision')
    live, pricing_key, actor_s, rollout_s = _load_cost(work, seed, d)
    history, key = _signals(work, d, prior, mode)
    shared = admitted(prior, d-1)
    last = _previous(work, seed, d, mode) if shared else None
    credit = last['credit'] if shared else RECOVERABLE
    chosen = decide(d, shared, history, actor_s, rollout_s, recoverable=credit)
    return dict(rule=RULE, data_step=d, seed=seed, newest_actor_step=d-2 if history else None,
                newest_data_step=d-1, plan=dict(prior), row_count=live, actor_sha256=key,
                pricing_sha256=pricing_key, previous_window=last, history=history, **chosen)


def publish(work, seed, d, prior):
    start = time.monotonic_ns()
    x = forecast(work, seed, d, prior)
    path = _marker(work, d)
    path.parent.mkdir(exist_ok=True)
    # The MPS observer can poll concurrently. A hard link exposes a fully
    # written inode once and refuses to overwrite any prior decision.
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='ascii') as f:
        json.dump(x, f, sort_keys=True, allow_nan=False, separators=(',', ':'))
        f.flush()
        os.link(f.name, path)
    return x['admit'], start, time.monotonic_ns()


def verify(work, summary, *, expected_seed=None):
    """Replay every admission and place it inside the actual driver fence."""
    seed = summary['admission_seed']
    require(expected_seed is None or seed == expected_seed, 'seed changed')
    plan = {}
    markers = set()
    for prev, now in zip(summary['cycles'][:-1], summary['cycles'][1:], strict=True):
        d = now['step']
        x = read(work, d)
        require(slack.digest(x) == slack.digest(forecast(work, seed, d, plan)), 'non-replayable decision')
        end = prev['decision_end_ns']
        require(prev['collected_ns'] <= prev['decision_start_ns'] < end <= prev['train_ns']
                and end <= now['dispatch_ns'], 'decision outside causal interval')
        if prev['transmitted'] and admitted(plan, d-1):
            require(end <= prev['sync_start_ns'], 'premature publication')
        plan[str(d)] = x['admit']
        markers.add(_marker(work, d))
    require(not any(k.startswith('decision_') for k in summary['cycles'][-1]) and
            markers == set((work / 'admission').glob('*.json')) and
            slack.digest(plan) == slack.digest(summary['admissions']), 'admission set')
    return plan
