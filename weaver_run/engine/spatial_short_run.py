"""Clock, immutable checkpoint identities and sampled GPU evidence for Spatial short runs."""
from collections import Counter, defaultdict
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

HARD_LIMIT_SECONDS = 1680
STEADY_SECONDS = 720
REFILL_STEADY_SECONDS = 1080
WARMUP_UPDATES = 8
SAVE_RESERVE_SECONDS = 300
SUBSET_DRAIN_SECONDS = 90
SUBSET_DRAIN_REQUEST = 'short_subset_drain_request.json'
SUBSET_DRAIN_ACK = 'short_subset_drained.json'


def steady_seconds(early_refill='off'):
    """The refill probes need time for the first in-run gate cycle after warmup."""
    if early_refill not in ('off', 'shadow', 'limited', 'first-two'):
        raise ValueError('Unknown Spatial early refill mode')
    return STEADY_SECONDS if early_refill == 'off' else REFILL_STEADY_SECONDS


def _window_seconds(receipt):
    expected = steady_seconds(receipt.get('early_refill', 'off'))
    window = receipt['short_measurement']
    if window.get('steady_seconds', expected) != expected:
        raise ValueError('Spatial measurement duration differs from the admitted refill mode')
    return expected


def subset_drain_pending(directory, receipt, task_ids, *, elapsed, interrupted):
    """Delay only the wrapper's normal three-task window stop, never an external stop."""
    trigger = receipt['stop_trigger']
    if (not task_ids or len(task_ids) != 3 or trigger['reason'] != 'short_steady_window_elapsed'
            or interrupted):
        return False
    from frozen_policy_eval import atomic_json
    request = dict(run_id=receipt['run_id'], task_ids=list(task_ids), trigger_ns=trigger['at_ns'])
    if 'subset_drain' not in receipt:
        atomic_json(directory / SUBSET_DRAIN_REQUEST, request)
        receipt['subset_drain'] = dict(request, timeout_seconds=SUBSET_DRAIN_SECONDS)
    ack = directory / SUBSET_DRAIN_ACK
    if ack.is_file():
        if json.loads(ack.read_bytes()) != request:
            raise ValueError('Short-run drain acknowledgement does not match the active window')
        receipt['subset_drain']['outcome'] = 'drained'
    elif elapsed >= SUBSET_DRAIN_SECONDS:
        # Fall back to the ordinary stop protocol. Any cancellation must still fail audit.
        receipt['subset_drain']['outcome'] = 'timeout'
    else:
        return True
    receipt['subset_drain']['elapsed_seconds'] = elapsed
    return False


def connect(data):
    return sqlite3.connect((data / 'collection.sqlite').resolve().as_uri()+'?mode=ro', uri=True, timeout=5)


def publication_rows(db, run_id):
    rows = db.execute("SELECT model_version, details_json FROM events WHERE run_id=? AND workload IS NULL "
                      "AND kind='weight_publication_committed' ORDER BY ts_ns", (run_id,))
    out = {}
    for step, raw in rows:
        event = json.loads(raw)
        if event['kind'] == 'policy':
            out[int(step)] = event['ack_completed_ns']
    return out


def measurement_due(receipt, directory, now_ns):
    duration = _window_seconds(receipt)
    measurement = receipt['short_measurement']
    if 'start_ns' not in measurement:
        if not receipt.get('run_id') or receipt['last_synchronized_epochs'] < WARMUP_UPDATES:
            return False
        autotune = directory / 'batch_autotune.json'
        if not autotune.is_file():
            return False
        calibration = json.loads(autotune.read_bytes())
        if not calibration['decision']['frozen']:
            return False
        # The first observation can lag one update. Bind to an acknowledged version
        # at or after calibration instead of backdating to an unverified warm-up.
        step = max(WARMUP_UPDATES, calibration['policy_step'])
        with closing(connect(directory)) as db:
            anchor = publication_rows(db, receipt['run_id']).get(step)
        if anchor is None:
            return False
        measurement.update(start_ns=anchor, policy_step=step, steady_seconds=duration)
    target = measurement['start_ns'] + duration * 10**9
    if now_ns < target:
        return False
    # The learner can be between updates when the wall clock crosses the
    # target. Draining at that instant can leave the last publication short.
    # Only use the same per-run policy ACKs as build_report. The wrapper's
    # independent wall deadline and manual stop still preempt this condition.
    with closing(connect(directory)) as db:
        publications = publication_rows(db, receipt['run_id'])
    return any(step > measurement['policy_step'] and target <= stamp <= now_ns
               for step, stamp in publications.items())


def weights(directory, run_id, reason):
    manifest = directory / 'manifest.json'
    info = json.loads(manifest.read_bytes())
    path = directory / 'latest_weights.pt'
    step = info['steps']['policy']
    if (info['reason'] != reason or info['metadata']['run_id'] != run_id or
            (reason == 'initial' and step != 0) or (reason == 'final' and step <= 0)
            or info['weights_bytes'] != path.stat().st_size):
        raise ValueError(f'Unexpected short-run checkpoint: {directory}')
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            hasher.update(block)
    return dict(path=str(path), manifest=str(manifest), policy_step=step, sha256=hasher.hexdigest(),
                bytes=info['weights_bytes'], budget=info['metadata'].get('budget_status'))


def build_report(root, receipt):
    duration = _window_seconds(receipt)
    data = root / 'formal_v3/training'
    run_id = receipt['run_id']
    initial = weights(data / 'checkpoints_initial', run_id, 'initial')
    final = weights(data / 'checkpoints', run_id, 'final')
    window = receipt['short_measurement']
    report = dict(run_id=run_id, initial=initial, final=final, source_sqlite=str(data/'collection.sqlite'),
                  gpu={}, steady_window={'complete':False}, stop_trigger=receipt.get('stop_trigger'))
    with closing(connect(data)) as db:
        bind = db.execute("SELECT details_json FROM events WHERE run_id=? AND workload IS NULL AND kind='trainer_mps_verified' LIMIT 1",
                          (run_id,)).fetchone()
        report['mps'] = json.loads(bind[0]) if bind else None
        if 'start_ns' not in window:
            return report
        start, first = window['start_ns'], window['policy_step']
        publications = publication_rows(db, run_id)
        target = start + duration * 10**9
        last = next((s for s,t in publications.items() if t >= target), final['policy_step'])
        end = publications[last]
        report['steady_window'] = dict(first_policy_step_exclusive=first,last_policy_step_inclusive=last,
            start_ack_ns=start,end_ack_ns=end,elapsed_seconds=(end-start)/1e9,complete=end >= target,
            updates=last-first,updates_per_minute=(last-first)*60e9/(end-start) if end > start else 0)
        by_card = defaultdict(list)
        for raw, in db.execute("SELECT payload_json FROM system_samples WHERE run_id=? AND ts_ns>? AND ts_ns<=?", (run_id,start,end)):
            for gpu in json.loads(raw)['gpus']:
                by_card[str(gpu['physical_gpu'])].append(gpu)
        for card, rows in by_card.items():
            summary = {'samples':len(rows)}
            for out, key in [('mean_power_w','power_watts'),('mean_gpu_busy_percent','gpu_busy_percent'),
                             ('mean_memory_controller_busy_percent','memory_controller_busy_percent')]:
                values = [row[key] for row in rows if isinstance(row.get(key), (int,float))]
                summary[out] = sum(values)/len(values) if values else None
            report['gpu'][card] = summary
        totals, lags = Counter(), Counter()
        for raw, in db.execute("SELECT details_json FROM events WHERE run_id=? AND workload IS NULL "
                               "AND kind='spatial_training_consumed' AND ts_ns>? AND ts_ns<=?", (run_id,start,end)):
            item = json.loads(raw)
            for field in ('unique_valid_actions','consumed_valid_actions','valid_action_tokens'):
                totals[field] += item[field]
            lags.update(item['policy_lag_histogram'])
        report['learner'] = dict(**totals, policy_lag_histogram=dict(lags))
        selected = {'Train/Learning_Rate/Policy','Loss/Policy','Loss/Value','Metrics/KL_Divergence','Metrics/Entropy'}
        training_metrics = defaultdict(list)
        # The driver emits each update's metrics after its publication ACK.
        for raw, in db.execute("SELECT details_json FROM events WHERE run_id=? AND workload IS NULL "
                               "AND kind='metric' AND json_extract(details_json, '$.step') BETWEEN ? AND ? "
                               "ORDER BY json_extract(details_json, '$.step'), ts_ns", (run_id, first + 1, last)):
            row = json.loads(raw)
            if row.get('tag') in selected:
                training_metrics[row['tag']].append(row['value'])
        report['training_metrics'] = {k:dict(count=len(v), first=v[0],last=v[-1],minimum=min(v),maximum=max(v))
                                      for k,v in training_metrics.items()}
    return report
