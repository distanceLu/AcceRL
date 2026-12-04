"""Attribute ModelFree update wall time from a read-only collection.sqlite."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import statistics


def update_path(step, previous_ack, admission, shortage, ranks, publish, ack):
    if set(ranks) != set(range(4)):
        raise ValueError(f'P{step}: missing rank boundary')
    first = min(start for start, end in ranks.values())
    last_rank = max(ranks, key=lambda rank: ranks[rank][1])
    last = ranks[last_rank][1]
    boundaries = [previous_ack, admission, first, last, publish, ack]
    if boundaries != sorted(boundaries) or any(end < start for start, end in ranks.values()):
        raise ValueError(f'P{step}: inconsistent event order')
    spans = ['before_admission', 'dispatch_to_first_rank', 'parallel_trainers',
             'last_rank_to_publish', 'weight_publication']
    return dict(step=step, wall_s=(ack-previous_ack)/1e9, shortage_wait_s=shortage,
                last_rank=last_rank, critical_rank_margin_s=(last-sorted(end for start, end in ranks.values())[-2])/1e9,
                serial_s={name:(end-start)/1e9 for name, start, end in zip(spans, boundaries, boundaries[1:])},
                rank_start_offset_s={r:(start-first)/1e9 for r,(start,end) in ranks.items()},
                rank_duration_s={r:(end-start)/1e9 for r,(start,end) in ranks.items()})


def what_if(rows):
    """Independent counterfactuals; retain start offsets and waits for other ranks."""
    medians = {rank:statistics.median(row['rank_duration_s'][rank] for row in rows) for rank in range(4)}
    saved = 0.0
    for row in rows:
        last = row['last_rank']
        endpoints = [row['rank_start_offset_s'][rank] +
                     (min(duration, medians[rank]) if rank == last else duration)
                     for rank,duration in row['rank_duration_s'].items()]
        saved += max(0., row['serial_s']['parallel_trainers'] - max(endpoints))
    single_stage = {}
    for phase in rows[0]['serial_s']:
        values = [row['serial_s'][phase] for row in rows]
        median = statistics.median(values)
        single_stage[phase] = sum(max(0., v - median) for v in values)
    return dict(replace_last_rank_duration_with_own_p50_s=saved,
                replace_one_serial_stage_tail_with_p50_s=single_stage)


def analyze(database, run_id, after=0, through=None):
    publications, admissions, begin, end = {}, {}, defaultdict(dict), defaultdict(dict)
    compile_first, captures, failed, kernel_times = [], Counter(), [], defaultdict(list)
    dispatch = defaultdict(list)
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        query = """SELECT ts_ns, actor_id, kind, details_json, model_version FROM events WHERE run_id=?
                   AND kind IN ('weight_publication_committed','model_free_update_admitted','split_serial_phase_begin',
                   'split_serial_phase_end','policy_trainer_compile_first_update','compiled_policy_capture',
                   'compiled_policy_capture_failed','jit_gae_optimizer_window') ORDER BY ts_ns"""
        for ts, actor, kind, raw, version in db.execute(query, (run_id,)):
            d = json.loads(raw)
            if kind == 'weight_publication_committed' and d['kind'] == 'policy':
                publications[int(version)] = d['started_ns'], d['ack_completed_ns']
            elif kind == 'model_free_update_admitted':
                admissions[d['policy_step']] = ts, d['shortage_wait_seconds']
            elif kind.startswith('split_serial_phase_') and d['model'] == 'policy':
                table = begin if kind.endswith('begin') else end
                ranks = table[d['policy_step']]
                if d['rank'] in ranks:
                    raise ValueError(f'Duplicate phase {kind} for {actor} at {version}')
                ranks[d['rank']] = ts
            elif kind == 'policy_trainer_compile_first_update':
                compile_first.append(d)
            elif kind == 'compiled_policy_capture':
                captures[str(actor)] += 1
            elif kind == 'compiled_policy_capture_failed':
                failed.append({'rank':actor, 'version':version, 'error':d.get('error'), 'mask_mode':d.get('mask_mode')})
            elif kind == 'jit_gae_optimizer_window' and d['policy_version'] >= after and (through is None or d['policy_version'] < through):
                for name in ('input_prepare_host_call_wall_s', 'selected_forward_host_call_wall_s',
                             'backward_step_host_call_wall_s', 'forward_vote_host_wait_s'):
                    if name in d:
                        kernel_times[name].append(d[name])
        for actor, ts in db.execute("""SELECT actor_id, ts_ns FROM events WHERE run_id=?
                  AND kind='batch_dispatch' AND workload='policy_infer' ORDER BY ts_ns""", (run_id,)):
            dispatch[actor].append(ts)
    rows, missing = [], {}
    for step in sorted(k for k in publications if k > after and (through is None or k <= through)):
        try:
            previous = publications[step-1][1]
            ranks = {r:(start,end[step][r]) for r,start in begin[step].items()}
            publish, ack = publications[step]
            row = update_path(step, previous, *admissions[step], ranks, publish, ack)
        except (ValueError, KeyError) as exc:
            missing[step] = str(exc)
            continue
        row['parallel_inference_batches_by_rank'] = {r:bisect_right(times, ack)-bisect_right(times, previous)
                                                     for r,times in dispatch.items()}
        rows.append(row)
    if not rows:
        raise ValueError(f'No complete four-rank updates for {run_id}; unavailable={missing}')
    return dict(run_id=run_id, database=str(database), steps=rows, incomplete_steps=missing,
                wall_s=sum(x['wall_s'] for x in rows),
                total_by_serial_phase_s={k:sum(x['serial_s'][k] for x in rows) for k in rows[0]['serial_s']},
                shortage_wait_s=sum(row['shortage_wait_s'] for row in rows),
                last_rank_counts=dict(Counter(row['last_rank'] for row in rows)),
                rank_mean_host_call_s={k:statistics.mean(v) for k,v in kernel_times.items()},
                first_compile=compile_first, captured_shapes_by_rank=dict(captures), capture_failures=failed,
                what_if=what_if(rows),
                interpretation='Step walls run from previous to current all-rank policy ACK. Inference overlaps these phases. '
                               'Shortage wait is included in admission time. Rank-end observations do not identify a '
                               'specific collective or SQLite lock. Each P50 scenario holds the other work fixed and is '
                               'a separate model estimate, not measured speedup.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('run_id')
    parser.add_argument('--after', type=int, default=0, help='Exclude this step and all earlier steps')
    parser.add_argument('--through', type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(args.database, args.run_id, args.after, args.through), indent=2))

