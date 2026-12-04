"""Measure rollout demand on one fixed B=1 action trace without rerunning the model."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

if __package__:
    from .model_free_critical_path import gate_coverage
else:
    from model_free_critical_path import gate_coverage


@dataclass(frozen=True)
class Request:
    worker: str
    shape: int | None
    version: str
    submitted: int
    enqueued: int
    dispatched: int


def read_lengths(value):
    lengths = [int(x) for x in value.split(",")]
    if len(lengths) != 10 or min(lengths) <= 0:
        raise ValueError("Supply the ten positive, post-processor sequence lengths in benchmark task order")
    return lengths


def distribution(values):
    ordered = sorted(v for v in values if v is not None)
    def percentile(f):
        if not ordered:
            return None
        index = (len(ordered)-1)*f
        lo = int(index)
        return ordered[lo] + (index-lo)*(ordered[min(lo+1, len(ordered)-1)]-ordered[lo])
    return dict(n=len(ordered), p05=percentile(.05), p50=percentile(.5), p95=percentile(.95))


def opportunities(requests, clock, lookahead_ms):
    """At each original dispatch, count independently ready peers on THIS actor.

    Version and shape must match the anchored request. An overlapping pair can
    appear at multiple anchors. This is a queue snapshot, not simulated batching.
    """
    observed = [r for r in requests if r.shape is not None and r.version is not None]
    arrivals = sorted(enumerate(observed), key=lambda item: getattr(item[1], clock))
    pending = {}
    i = b2 = b4 = 0
    for row in sorted(observed, key=lambda r: r.dispatched):
        deadline = row.dispatched + round(lookahead_ms*1e6)
        while i < len(arrivals) and getattr(arrivals[i][1], clock) <= deadline:
            index, peer = arrivals[i]
            pending[index] = peer
            i += 1
        pending = {idx:peer for idx,peer in pending.items() if peer.dispatched >= row.dispatched}
        workers = {p.worker for p in pending.values() if p.shape == row.shape and p.version == row.version}
        b2 += len(workers) >= 2
        b4 += len(workers) >= 4
    return dict(anchors=len(observed), b2=b2, b4=b4)


def sample_hardware(samples, service):
    # NVML ticks describe the whole physical card while the trainer can be active.
    groups = defaultdict(lambda: {"all": [], "service": []})
    starts = {gpu:[a for a,b in intervals] for gpu,intervals in service.items()}
    for ts, gpu, *metrics in samples:
        group = groups[gpu]
        group["all"].append(metrics)
        i = bisect_right(starts.get(gpu, ()), ts) - 1
        if i >= 0 and ts < service[gpu][i][1]:
            group["service"].append(metrics)
    fields = ("power_w", "sm_mhz", "memory_mhz", "memory_controller_busy_pct")
    return {gpu:{phase:dict(sample_ticks=len(rows), **{
                name:distribution(row[i] for row in rows) for i,name in enumerate(fields)})
                 for phase,rows in phases.items()} for gpu,phases in groups.items()}


def analyze(database, run, queue_file, lengths, after=0, through=None):
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")  # Keep all queries on the same remaining completed ACK window.
        if run is None:
            ids = db.execute("SELECT DISTINCT run_id FROM events LIMIT 2").fetchall()
            if len(ids) != 1:
                raise ValueError("Select a single --run-id")
            run = ids[0][0]
        def events(cols, condition, *args):
            return db.execute("SELECT " + cols + " FROM events WHERE run_id=? AND " + condition, (run,*args))

        acks = dict(events("CAST(model_version AS INTEGER), json_extract(details_json,'$.ack_completed_ns')",
                   "kind='weight_publication_committed' AND json_extract(details_json,'$.kind')='policy'"))
        if not acks or after not in acks:
            raise ValueError("Start checkpoint has no publication ACK")
        final = max(acks) if through is None else through
        if final not in acks or final <= after:
            raise ValueError("No completed checkpoint window at the requested endpoints")
        start, stop = acks[after], acks[final]
        scope = " AND ts_ns>? AND ts_ns<=?"
        role = "actor='policy_infer' AND workload='policy_infer'"
        enqueue = {rid:(rank,worker,episode,submitted,arrival) for rid,rank,worker,episode,submitted,arrival in
                   events("request_id, actor_id, json_extract(details_json,'$.caller_id'), "
                          "json_extract(details_json,'$.episode_id'), submitted_ns, start_ns",
                          role + " AND kind='request_enqueue' AND json_extract(details_json,'$.workflow')='real_rollout'"
                          " AND ts_ns<=?", stop)}
        alloc = json.loads(queue_file.read_bytes())
        if alloc["config"]["state_count"] != 500:
            raise ValueError("Task reconstruction requires the ten-task Spatial 500-state pool")
        shapes = {("real:allocation"+str(a["allocation_id"]),str(a["worker_id"])):lengths[a["initial_state_id"]//50]
                  for a in alloc["allocations"] if 0 <= a["initial_state_id"] < 500}
        data, native, bad = defaultdict(list), defaultdict(Counter), Counter()
        dispatch_rank = {}
        for rank,size,ts,ver,rid in events("actor_id, actual_batch, start_ns, model_version, "
                     "json_extract(details_json,'$.request_ids[0]')",role+" AND kind='batch_dispatch'"
                     " AND actual_batch=json_extract(details_json,'$.workflow_counts.real_rollout')"+scope,start,stop):
            native[rank][size] += 1
            if not rid or rid in dispatch_rank:
                raise ValueError("Missing or repeated dispatch request ID")
            dispatch_rank[rid] = rank
            if size != 1:
                continue
            entry = enqueue.get(rid)
            if not entry or entry[0] != rank:
                bad["missing_or_misrouted_enqueue"] += 1
                continue
            _,worker,episode,submitted,arrival = entry
            if None in (submitted,arrival,ts,worker) or not submitted <= arrival <= ts:
                bad["missing_or_unordered_times"] += 1
                continue
            shape = shapes.get((episode,worker))
            if shape is None or ver is None:
                bad["missing_shape_or_version"] += 1
            data[rank].append(Request(worker,shape,ver,submitted,arrival,ts))
        rank_gpu = dict(events("actor_id, json_extract(details_json,'$.physical_gpus[0].physical_index')",
                        "actor='policy_infer' AND kind='placement' AND json_array_length(details_json,'$.physical_gpus')=1"))
        intervals, service_ms, device_ms = defaultdict(list), defaultdict(list), defaultdict(list)
        for rank, size, a, b, ms, rid in events("actor_id,actual_batch,start_ns,end_ns,gpu_ms,"
                     "json_extract(details_json,'$.request_ids[0]')",
                     role+" AND kind='service' AND status='ok' AND actual_batch=json_extract(details_json,'$.workflow_counts.real_rollout')"
                     +" AND end_ns>? ORDER BY start_ns",start):
            if dispatch_rank.get(rid) != rank or a is None or b is None or a > b:
                continue
            key = (rank,size)
            service_ms[key].append((b-a)/1e6)
            device_ms[key].append(ms)
            if rank in rank_gpu:
                intervals[rank_gpu[rank]].append((a,b))
        client_ms = defaultdict(list)
        for rid, duration in events("request_id,duration_ns",
                "actor='rollout' AND kind='client_wait' AND workload='policy_infer' AND end_ns>? AND "
                "json_extract(details_json,'$.workflow')='real_rollout'", start):
            if rid in dispatch_rank and duration is not None and duration >= 0:
                client_ms[dispatch_rank[rid]].append(duration / 1e6)

        # Stage events carry no request ID. A service actor processes one batch
        # at a time, so exact containment in its parent service supplies the link.
        service_starts = {gpu:[a for a,b in spans] for gpu,spans in intervals.items()}
        stage_ms = defaultdict(list)
        for rank, size, stage, lo, hi in events("actor_id,actual_batch,workload,start_ns,end_ns",
                "actor='policy_infer' AND kind='service' AND status='ok' AND end_ns>? AND workload IN "
                "('policy_infer_input_prepare','policy_infer_gpu_forward_and_copy')",start):
            gpu = rank_gpu.get(rank)
            if gpu is None or lo is None or hi is None or hi < lo:
                continue
            i = bisect_right(service_starts.get(gpu, ()),lo)-1
            if i >= 0 and hi <= intervals[gpu][i][1]:
                stage_ms[rank,size,stage].append((hi-lo)/1e6)
        for gpu, items in intervals.items():
            if any(b>c for (a,b),(c,d) in zip(items,items[1:])):
                raise ValueError(f"Overlapping same-GPU rollout service spans on {gpu}")
        metrics = """SELECT s.ts_ns, json_extract(g.value,'$.physical_gpu'), json_extract(g.value,'$.power_watts'),
                     json_extract(g.value,'$.sm_clock_mhz'), json_extract(g.value,'$.memory_clock_mhz'),
                     json_extract(g.value,'$.memory_controller_busy_percent') FROM system_samples s,
                     json_each(s.payload_json,'$.gpus') g WHERE s.run_id=? AND s.ts_ns>? AND s.ts_ns<=?"""
        hardware = sample_hardware(db.execute(metrics,(run,start,stop)), intervals)
        gates = [(ts,(r,pid),rev,bool(closed) if closed in (0,1) else None) for ts,r,pid,rev,closed in
                 events("ts_ns,actor_id,pid,json_extract(details_json,'$.revision'),json_extract(details_json,'$.closed')",
                        "actor='policy_replay' AND kind='rollout_inventory_gate_decision' AND ts_ns<=? ORDER BY ts_ns,id",stop)]
        waits = list(events("json_extract(details_json,'$.shortage_wait_seconds'),json_extract(details_json,'$.not_ready_polls')",
                            "kind='model_free_update_admitted'"+scope,start,stop))
    ranks = {}
    for rank, counts in native.items():
        rows = data[rank]
        snapshots = {f"{clock}_plus_{ms}ms":opportunities(rows,clock,ms)
                     for clock in ("enqueued","submitted") for ms in (0,2)}
        ranks[rank] = dict(physical_gpu=rank_gpu.get(rank), native_batches=dict(counts),
            worker_count=len({r.worker for r in rows}), declared_shapes=dict(Counter(r.shape for r in rows if r.shape)),
            submit_to_enqueue_ms=distribution((r.enqueued-r.submitted)/1e6 for r in rows),
            enqueue_to_dispatch_ms=distribution((r.dispatched-r.enqueued)/1e6 for r in rows),
            request_reply_ms=distribution(client_ms[rank]),
            service_by_batch={b:dict(host_ms=distribution(service_ms[rank,b]),cuda_event_ms=distribution(device_ms[rank,b]),
                input_prepare_ms=distribution(stage_ms[rank,b,"policy_infer_input_prepare"]),
                forward_and_copy_ms=distribution(stage_ms[rank,b,"policy_infer_gpu_forward_and_copy"]))
                              for b in counts},
            dispatch_opportunities=snapshots)
    return dict(run_id=run, after=after, through=final, wall_s=(stop-start)/1e9, missing=dict(bad),
        gate_wall_s=gate_coverage(gates,start,stop), explicit_shortage_s=sum(s for s,n in waits if s is not None),
        shortage_updates_missing=sum(s is None for s,n in waits), admissions=len(waits),
        not_ready_polls=sum(n for s,n in waits if n is not None), ranks=ranks, gpu_samples=hardware,
        notes=["Shape = task length reconstructed from the recorded Spatial allocation; all requests require the same camera setup.",
               "Numerators count compatible opportunities at observed singleton dispatches, per rank, across distinct workers.",
               "Enqueued is actor-visible. Submitted includes RPC transit. Plus 2 ms grants fixed-trace lookahead; arrivals would change in a batched run.",
               "Queue, service and gate intervals overlap. NVML point samples describe a shared physical GPU, including concurrent training."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--queue-file", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--task-lengths", required=True, type=read_lengths)
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    print(json.dumps(analyze(args.database, args.run_id, args.queue_file or args.database.parent/"initial_state_queue.json",
                             args.task_lengths, args.after, args.through), indent=2))
