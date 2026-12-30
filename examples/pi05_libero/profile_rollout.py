"""Profile rollout and inference activity for a running AcceRL job.

Read Ray counters and TensorBoard events. With --sample-seconds, also sample
the rollout loops using nonblocking py-spy, including blocked Python frames.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@dataclass(frozen=True)
class Snapshot:
    time: datetime
    calls: int
    seconds: float


def snapshots(log: Path, direction: str) -> list[Snapshot]:
    # Ray reports cumulative completed RPC duration, not the duration of the
    # whole actor method. Client and server counters describe the same calls.
    pattern = re.compile(
        rf"CoreWorkerService.grpc_{direction}\.PushTask - (\d+) total "
        r"\((\d+) active\), Execution time: mean = [^,]+, total = ([\d.]+)ms"
    )
    records = []
    timestamp = None
    with log.open() as stream:
        for line in stream:
            if "core_worker.cc:" in line and "Event stats:" in line:
                timestamp = datetime.strptime(line[1:24], "%Y-%m-%d %H:%M:%S,%f")
            elif timestamp and (match := pattern.search(line)):
                count, active, ms = match.groups()
                records.append(Snapshot(timestamp, int(count) - int(active), float(ms) / 1000))
    return records


def classify_stack(stack: str) -> str:
    if "reset_env (" in stack:
        return "reset"
    if "step_env (" in stack:
        if "camera_rgb (" in stack or "render (" in stack or "read_pixels (" in stack:
            return "step_camera"
        return "step_other"
    if "get (ray/" in stack or "get_objects (ray/" in stack:
        # The loop only calls ray.get for inference.request and inference.value.
        return "infer_wait"
    if "encode (" in stack or "decode (" in stack:
        return "encode_decode"
    return "other"


def sample_worker(pid: str, sampler: Path, seconds: int) -> Counter:
    result = subprocess.run(
        [str(sampler), "record", "--nonblocking", "--idle", "--pid", pid,
         "--rate", "10", "--duration", str(seconds), "--format", "raw", "--output", "/dev/stdout"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"py-spy failed for {pid}: {result.stderr.strip()}")
    counts = Counter()
    for line in result.stdout.splitlines():
        if "_run_rollouts (" not in line or "runtime/rollout.py:" not in line:
            continue
        stack, number = line.rsplit(" ", 1)
        counts[classify_stack(stack)] += int(number)
    if not counts:
        raise ValueError(f"No rollout-loop samples for worker {pid}")
    return counts


def profile_workers(workers, sampler: Path, seconds: int):
    print(f"stack_sampling_start={datetime.now()} duration={seconds}s rate=10Hz", flush=True)
    total = Counter()
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        jobs = {pid: pool.submit(sample_worker, pid, sampler, seconds) for pid, _ in workers}
        for pid, job in sorted(jobs.items()):
            counts = job.result()
            total.update(counts)
            print(f"worker={pid} samples={sum(counts.values())} {dict(counts)}")
    n = sum(total.values())
    print(f"stack_sampling_end={datetime.now()} total={n} expected={len(workers) * seconds * 10}")
    for key in ("step_camera", "step_other", "reset", "infer_wait", "encode_decode", "other"):
        print(f"{key} samples={total[key]} share={total[key] / n:.2%}")
    print(f"env_step_total={(total['step_camera'] + total['step_other']) / n:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--ray-root", type=Path, default=Path("/mnt/data1/lcx1/env_pi/cache/ray/ray"))
    parser.add_argument("--intervals", type=int, default=10, help="Number of Ray reporting intervals")
    parser.add_argument("--sample-seconds", type=int, default=0, help="Optional live stack sampling duration")
    parser.add_argument("--py-spy", type=Path, default=Path("/mnt/data1/lcx1/env_pi/ray_monitoring_bin/py-spy"))
    args = parser.parse_args()
    if args.intervals < 1:
        parser.error("--intervals must be positive")
    if args.sample_seconds < 0:
        parser.error("--sample-seconds must be nonnegative")
    config = json.loads((args.run_dir / "args.json").read_text())
    events, = args.run_dir.glob("events.out.tfevents.*")
    driver_pid = events.name.split(".")[-2]
    session, = args.ray_root.glob(f"session_*_{driver_pid}")
    logs = session / "logs"
    actors = defaultdict(list)
    for output in logs.glob("worker-*.out"):
        if not output.stat().st_size:
            continue
        with output.open() as stream:
            role = next((line.strip().split(":")[-1] for line in stream
                         if line.startswith(":actor_name:")), None)
        if role not in {"RolloutWorkerActor", "InferenceActor", "ReplayBuffer", "EpisodeStats"}:
            continue
        pid = output.stem.split("-")[-1]
        core_log, = logs.glob(f"python-core-worker-*_{pid}.log")
        direction = "client" if role == "RolloutWorkerActor" else "server"
        actors[role].append((pid, snapshots(core_log, direction)))

    workers = actors["RolloutWorkerActor"]
    if len(workers) != config["num_rollout_workers"]:
        raise ValueError(f"Expected {config['num_rollout_workers']} workers, found {len(workers)}")
    if args.sample_seconds:
        profile_workers(workers, args.py_spy, args.sample_seconds)
    for role in ("InferenceActor", "ReplayBuffer", "EpisodeStats"):
        if len(actors[role]) != 1:
            raise ValueError(f"Expected one {role}")
    if any(len(rows) <= args.intervals for group in actors.values() for _, rows in group):
        raise ValueError("Not enough Ray snapshots for this window")

    # Use each worker's own elapsed time. Server logs can be a few seconds
    # out of phase, so compare them separately instead of adding their times.
    end = min(rows[-1].time for _, rows in workers)
    start = min(rows[-1 - args.intervals].time for _, rows in workers)
    print(f"task={config['task_id']} session={session.name} window={start} .. {end}")
    elapsed = rpc_time = 0.0
    calls = 0
    for pid, rows in sorted(workers):
        first, last = rows[-1 - args.intervals], rows[-1]
        duration = (last.time - first.time).total_seconds()
        seconds = last.seconds - first.seconds
        count = last.calls - first.calls
        if duration <= 0 or seconds < 0 or count < 0:
            raise ValueError(f"Invalid counters for worker {pid}")
        elapsed += duration
        rpc_time += seconds
        calls += count
        print(f"worker={pid} elapsed={duration:.2f}s calls={count} rpc={seconds:.2f}s "
              f"rpc_share={seconds / duration:.1%}")
    print(f"all_workers elapsed={elapsed:.2f}s calls={calls} rpc={rpc_time:.2f}s "
          f"rpc_share={rpc_time / elapsed:.1%} remainder={elapsed - rpc_time:.2f}s")
    for role in ("InferenceActor", "ReplayBuffer", "EpisodeStats"):
        (pid, rows), = actors[role]
        first = min(rows, key=lambda row: abs(row.time - start))
        last = min(rows, key=lambda row: abs(row.time - end))
        print(f"{role} pid={pid} window={first.time} .. {last.time} "
              f"incoming_calls={last.calls - first.calls} rpc={last.seconds - first.seconds:.2f}s")

    # Only count full updates inside the window, excluding startup and partial steps.
    tensorboard = EventAccumulator(str(events)).Reload()
    updates = tensorboard.Scalars("system/train_and_sync_seconds")
    steps = {current.step for previous, current in zip(updates, updates[1:])
             if start.timestamp() <= previous.wall_time and current.wall_time <= end.timestamp()}
    if not steps:
        print("No complete updates inside the window")
        return
    print(f"complete_steps={sorted(steps)}")
    for tag in ("train_and_sync_seconds", "replay_wait_seconds", "inference_busy_seconds",
                "inference_requests", "inference_batches", "inference_request_latency_seconds_mean"):
        values = [row.value for row in tensorboard.Scalars(f"system/{tag}") if row.step in steps]
        print(f"{tag} mean={sum(values) / len(values):.4f}")


if __name__ == "__main__":
    main()
