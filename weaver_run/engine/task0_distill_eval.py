"""Frozen, greedy, four-way Task 0 evaluation on the historical 50-state pool."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import sys
import time

ENGINE = Path(__file__).resolve().parent
sys.path[:0] = [str(ENGINE.parents[1]), str(ENGINE)]
from weaver_run.engine import frozen_policy_eval as frozen
from weaver_run.engine.task0_distill_runtime import bind_rank_egl, open_env


def combine_shards(shards):
    if len(shards) != 4 or {s["rank"] for s in shards} != set(range(4)):
        raise ValueError("Expected four distinct completed evaluation ranks")
    rows = []
    for shard in shards:
        if any(shard[key] != shards[0][key] for key in ("weights_sha256", "seed")):
            raise ValueError("Different weights or paired evaluation seeds across ranks")
        for row in shard["rows"]:
            case_id = row["initial_state_id"]
            if (type(case_id) is not int or case_id % 4 != shard["rank"]
                    or not row["initial_state_hash"] or row["mode"] != "greedy" or type(row["success"]) is not bool):
                raise ValueError("Unexpected task state, action mode or outcome")
            rows.append(row)
    rows.sort(key=lambda r: r["initial_state_id"])
    if [r["initial_state_id"] for r in rows] != list(range(50)):
        raise ValueError("Frozen result must cover each of the 50 states exactly once")
    wins = sum(r["success"] for r in rows)
    return dict(complete=True, weights_sha256=shards[0]["weights_sha256"], seed=shards[0]["seed"],
                episodes=len(rows), successes=wins, success_rate=wins / len(rows), rows=rows,
                runtime_by_rank=[s.get("runtime") for s in sorted(shards, key=lambda s: s["rank"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--deadline-unix", type=float, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    bind_rank_egl(rank)
    import torch.distributed as dist
    dist.init_process_group("gloo", timeout=timedelta(seconds=max(1, int(args.deadline_unix - time.time()))))
    env = None
    try:
        payload, receipt = frozen.load_snapshot(args.weights, args.deadline_unix)
        if receipt["metadata"]["args"]["benchmark"] != "libero_spatial":
            raise ValueError("Expected native Spatial weights")
        model, cfg, dtype = frozen.restore_policy(payload, args.deadline_unix)
        env, runtime = open_env(payload)
        # The existing evaluator derives paired seeds from this plan. Score one
        # snapshot per invocation so the teacher/student can occupy the same memory.
        baseline = dict(receipt, name="baseline")
        plan = frozen.make_plan([baseline, dict(receipt, name="final")], seed=args.seed, modes=["greedy"])
        rows = []
        for case in plan["cases"]:
            if case["initial_state_id"] % 4 != rank:
                continue
            row = frozen.run_episode(model, cfg, dtype, env, case, baseline, plan, args.deadline_unix)
            frozen.validate_row(row, plan)
            rows.append(row)
        shard = dict(rank=rank, weights_sha256=receipt["sha256"], seed=args.seed, rows=rows, runtime=runtime)
        shards = [None] * 4 if rank == 0 else None
        dist.gather_object(shard, shards, dst=0)
        if rank == 0:
            frozen.atomic_json(args.output, combine_shards(shards))
    finally:
        if env is not None:
            env.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
