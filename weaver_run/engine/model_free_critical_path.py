"""Attribute ModelFree update wall time from a read-only collection.sqlite."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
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


def union_ns(intervals):
    total, previous_end = 0, None
    for start, end in sorted(intervals):
        left = start if previous_end is None else max(start, previous_end)
        total += max(0, end - left)
        previous_end = end if previous_end is None else max(end, previous_end)
    return total


def gate_coverage(gates, start, end):
    # Each row declares the state from that observation onward. A revision gap
    # makes the intervening state unknown even if both endpoints agree.
    covered = {"open": 0, "closed": 0, "unknown": end - start}
    for i, (ts, source, revision, closed) in enumerate(gates):
        if ts >= end:
            break
        until = end
        if i + 1 < len(gates):
            until, next_source, next_revision, _ = gates[i+1]
            if source != next_source or type(revision) is not int or next_revision != revision + 1:
                continue
        if not isinstance(closed, bool) or type(revision) is not int:
            continue
        duration = max(0, min(end, until) - max(start, ts))
        covered["closed" if closed else "open"] += duration
        covered["unknown"] -= duration
    return {key: value/1e9 for key, value in covered.items()}


def longest_dispatch_gap(dispatch, gates, start, admit, ack, shortage):
    left = start
    gap = (start, start)
    events = dispatch[bisect_right(dispatch,start):bisect_right(dispatch,ack)]
    for right in (*events,ack):
        if right-left > gap[1]-gap[0]:
            gap = (left,right)
        left = right
    lo,hi = gap
    pre_admit_ns = max(0,min(hi,admit)-lo)
    bounds = None
    if shortage is not None:
        outside_s = ((admit-start)-pre_admit_ns) / 1e9
        bounds = [max(0, shortage-outside_s), min(shortage, pre_admit_ns/1e9)]
    return dict(start_ns=lo, end_ns=hi, seconds=(hi-lo)/1e9, before_admission_s=pre_admit_ns/1e9,
                observed_dispatches_in_step=len(events), gate_s=gate_coverage(gates,lo,hi),
                shortage_overlap_bounds_s=bounds)


def data_coverage(step, ranks, sources, spans):
    by_rank, all_intervals = {}, []
    for rank, (begin, end) in ranks.items():
        windows = {"data_fetch": [], "data_prepare": []}
        keyed = 0
        for kind, a, b, phase in spans.get(sources[rank], ()):
            if phase is not None and phase != [step, "policy"]:
                continue
            lo, hi = max(begin, a), min(end, b)
            if lo < hi:
                windows[kind].append((lo, hi))
                keyed += int(phase is not None)
        fetch, prepare = windows["data_fetch"], windows["data_prepare"]
        data = fetch + prepare
        union = union_ns(data)
        by_rank[rank] = dict(fetch_events=len(fetch), prepare_events=len(prepare), explicit_step_events=keyed,
                             fetch_s=union_ns(fetch)/1e9 if fetch else None,
                             prepare_s=union_ns(prepare)/1e9 if prepare else None,
                             union_s=union/1e9 if data else None,
                             fetch_prepare_overlap_s=(union_ns(fetch) + union_ns(prepare) - union)/1e9 if data else None)
        all_intervals.extend(data)
    return by_rank, union_ns(all_intervals)/1e9 if all_intervals else None


def sampled_requests(db, run_id, start, end):
    # Batch request IDs live in JSON. Extract only the first 32 single-item
    # batches; fetch the submit/enqueue columns for these IDs in one query.
    sample = list(db.execute("""SELECT actor_id, COALESCE(start_ns, ts_ns),
               CASE WHEN json_valid(details_json) THEN json_extract(details_json,'$.request_ids[0]') END
               FROM events WHERE run_id=? AND workload='policy_infer' AND actor='policy_infer'
               AND kind='batch_dispatch' AND actual_batch=1 AND ts_ns>? AND ts_ns<=?
               ORDER BY ts_ns,id LIMIT 32""", (run_id,start,end)))
    frequencies = Counter(req for rank, at, req in sample if isinstance(req, str))
    ids = set(frequencies)
    observations = defaultdict(lambda: defaultdict(list))
    if ids:
        params = ','.join('?' for req in ids)
        sql = f"""SELECT kind, actor_id, request_id, CASE WHEN kind='request_submit' THEN COALESCE(submitted_ns,ts_ns)
                  ELSE COALESCE(start_ns,ts_ns) END FROM events WHERE run_id=? AND workload='policy_infer'
                  AND ((kind='request_submit' AND actor='rollout') OR (kind='request_enqueue' AND actor='policy_infer'))
                  AND request_id IN ({params})"""
        for kind, rank, req, ts in db.execute(sql, (run_id,*ids)):
            observations[req][kind].append((rank,ts))
    counts = dict(sampled=len(sample), missing_dispatch_id=0, missing_submit=0, missing_enqueue=0,
                  ambiguous_or_mismatched=0, out_of_order=0, matched_ordered=0)
    for rank, dispatch, req in sample:
        if not isinstance(req, str):
            counts['missing_dispatch_id'] += 1
            continue
        submit, enqueue = observations[req]['request_submit'], observations[req]['request_enqueue']
        counts['missing_submit'] += not submit
        counts['missing_enqueue'] += not enqueue
        if not submit or not enqueue:
            continue
        if frequencies[req] != 1 or len(submit) != 1 or len(enqueue) != 1 or enqueue[0][0] != rank:
            counts['ambiguous_or_mismatched'] += 1
        elif submit[0][1] <= enqueue[0][1] <= dispatch:
            counts['matched_ordered'] += 1
        else:
            counts['out_of_order'] += 1
    return counts


def analyze(database, run_id, after=0, through=None):
    publications, admissions, begin, end = {}, {}, defaultdict(dict), defaultdict(dict)
    compile_first, captures, failed, kernel_times = [], Counter(), [], defaultdict(list)
    dispatch = defaultdict(list)
    gates, data_spans, sources, polls = [], defaultdict(list), {}, {}
    invalid_bounds = []
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        query = """SELECT ts_ns, actor_id, kind, details_json, model_version, actor, pid, start_ns, end_ns FROM events WHERE run_id=?
                   AND kind IN ('weight_publication_committed','model_free_update_admitted','split_serial_phase_begin',
                   'split_serial_phase_end','policy_trainer_compile_first_update','compiled_policy_capture',
                   'compiled_policy_capture_failed','jit_gae_optimizer_window','rollout_inventory_gate_decision',
                   'data_fetch','data_prepare') ORDER BY ts_ns,id"""
        for ts, actor, kind, raw, version, role, pid, lo, hi in db.execute(query, (run_id,)):
            d = json.loads(raw) if raw else {}
            source = (role, str(actor), pid)
            if kind == 'rollout_inventory_gate_decision' and role == 'policy_replay':
                gates.append((ts,source,d.get('revision'),d.get('closed')))
            elif kind in ('data_fetch','data_prepare') and role == 'policy_trainer' and d.get('replay') == 'policy':
                if not isinstance(lo, int) or not isinstance(hi, int) or hi < lo:
                    invalid_bounds.append(ts)
                else:
                    data_spans[source].append((kind,lo,hi,d.get('serial_phase_key')))
            elif kind == 'weight_publication_committed' and d['kind'] == 'policy':
                publications[int(version)] = d['started_ns'], d['ack_completed_ns']
            elif kind == 'model_free_update_admitted':
                admissions[d['policy_step']] = ts, d.get('shortage_wait_seconds')
                polls[d['policy_step']] = d.get('not_ready_polls')
            elif kind.startswith('split_serial_phase_') and d['model'] == 'policy' and role == 'policy_trainer':
                table = begin if kind.endswith('begin') else end
                ranks = table[d['policy_step']]
                if d['rank'] in ranks:
                    raise ValueError(f'Duplicate phase {kind} for {actor} at {version}')
                ranks[d['rank']] = ts
                sources[(d['policy_step'],d['rank'],kind)] = source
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
                  AND kind='batch_dispatch' AND actor='policy_infer' AND workload='policy_infer' ORDER BY ts_ns""", (run_id,)):
            dispatch[actor].append(ts)
    rows, missing = [], {}
    all_dispatch = sorted(t for times in dispatch.values() for t in times)
    observed_steps = set(publications) | set(admissions) | set(begin) | set(end)
    for step in sorted(k for k in observed_steps if k > after and (through is None or k <= through)):
        try:
            previous = publications[step-1][1]
            ranks = {r:(start,end[step][r]) for r,start in begin[step].items()}
            publish, ack = publications[step]
            row = update_path(step, previous, *admissions[step], ranks, publish, ack)
            owners = {r:sources[step,r,'split_serial_phase_begin'] for r in ranks}
            if any(owners[r][1] != str(r) or owners[r] != sources[step,r,'split_serial_phase_end'] for r in ranks):
                raise ValueError('Rank or process changed across trainer boundaries')
        except (ValueError, KeyError) as exc:
            missing[step] = str(exc)
            continue
        row['parallel_inference_batches_by_rank'] = {r:bisect_right(times, ack)-bisect_right(times, previous)
                                                     for r,times in dispatch.items()}
        admit, shortage = admissions[step]
        before = (admit - previous)/1e9
        status, other = 'unknown', None
        if isinstance(shortage, (int,float)) and math.isfinite(shortage) and 0 <= shortage <= before:
            status = 'observed' if shortage > 0 else 'none_recorded'
            other = before - shortage
        by_rank, any_data = data_coverage(step,ranks,owners,data_spans)
        row['evidence'] = dict(gate_step_s=gate_coverage(gates,previous,ack),
            gate_before_admission_s=gate_coverage(gates,previous,admit),
            shortage=dict(status=status, not_ready_polls=polls[step], other_before_admission_s=other),
            longest_dispatch_gap=longest_dispatch_gap(all_dispatch,gates,previous,admit,ack,
                                                       shortage if status != 'unknown' else None),
            rank_data=by_rank, last_rank_data=by_rank[row['last_rank']], any_rank_data_wall_s=any_data)
        rows.append(row)
    if not rows:
        raise ValueError(f'No complete four-rank updates for {run_id}; unavailable={missing}')
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        sample = sampled_requests(db,run_id,publications[rows[0]['step']-1][1],publications[rows[-1]['step']][1])
    scope_start, scope_end = publications[rows[0]['step']-1][1], publications[rows[-1]['step']][1]
    absence = dict(incomplete_step_count=len(missing),
        data_invalid_bounds=sum(scope_start < t <= scope_end for t in invalid_bounds),
        rank_steps_without_fetch=sum(v['fetch_s'] is None for row in rows for v in row['evidence']['rank_data'].values()),
        rank_steps_without_prepare=sum(v['prepare_s'] is None for row in rows for v in row['evidence']['rank_data'].values()),
        steps_with_unknown_gate=sum(row['evidence']['gate_step_s']['unknown'] > 0 for row in rows),
        steps_without_verified_shortage_duration=sum(row['evidence']['shortage']['status']=='unknown' for row in rows))
    return dict(run_id=run_id, database=str(database), steps=rows, incomplete_steps=missing,
                evidence_missing=absence, inference_request_sample=sample,
                unavailable_time_s=dict(isolated_allreduce=None, sqlite_lock_wait=None),
                wall_s=sum(x['wall_s'] for x in rows),
                total_by_serial_phase_s={k:sum(x['serial_s'][k] for x in rows) for k in rows[0]['serial_s']},
                shortage_wait_s=sum(row['shortage_wait_s'] for row in rows if row['evidence']['shortage']['status']!='unknown'),
                last_rank_counts=dict(Counter(row['last_rank'] for row in rows)),
                rank_mean_host_call_s={k:statistics.mean(v) for k,v in kernel_times.items()},
                first_compile=compile_first, captured_shapes_by_rank=dict(captures), capture_failures=failed,
                what_if=what_if(rows),
                interpretation='Step walls run from previous to current all-rank policy ACK. Inference overlaps these phases. '
                               'Shortage wait is a driver duration within admission, without exact wall timestamps. '
                               'Gate coverage is the replay decision state; effective lease opening can lag. Rank data '
                               'spans are host intervals clipped to that process and update. The unions overlap the serial '
                               'wall budget. Evidence does not isolate individual all-reduce or SQLite lock delays. '
                               'Dispatch gaps span observed batch events and can include active GPU work. Their '
                               'shortage bounds follow from the admission interval and recorded duration alone. '
                               'The request check samples up to 32 consecutive single-item dispatches. Each P50 scenario holds the other work fixed and is '
                               'a separate model estimate, not measured speedup.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('run_id')
    parser.add_argument('--after', type=int, default=0, help='Exclude this step and all earlier steps')
    parser.add_argument('--through', type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(args.database, args.run_id, args.after, args.through), indent=2))
