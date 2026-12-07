"""Single-node feedback gate at native RLinf optimizer and rollout request boundaries."""
import asyncio
from functools import wraps
import json
import os
from pathlib import Path
import time


def directory():
    return Path(os.environ["ACCERL_ROLLOUT_COUNTER_DIR"])


def publish(path, row):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)


def record_role(worker, role):
    attr = "_accerl_system_role_" + role
    if getattr(worker, attr, False):
        return
    import torch
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    rank = int(worker._rank)
    publish(directory() / f"system-{role}-{rank}.json", dict(
        arm=os.environ["ACCERL_SYSTEM_ARM"], role=role, rank=rank, pid=os.getpid(),
        uuid=str(device.uuid), sm_count=int(device.multi_processor_count),
        client_cap=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")))
    setattr(worker, attr, True)


def record_role_method(cls, method, role):
    original = getattr(cls, method)
    @wraps(original)
    def call(worker, *args, **kwargs):
        record_role(worker, role)
        return original(worker, *args, **kwargs)
    setattr(cls, method, call)


def buffered_next_quota(worker):
    """Only count pending shards fresh enough to be used after the current optimizer step."""
    quotas = worker.rollout_store_quotas
    counts = {name: 0 for name in quotas}
    queue = worker._recv_queue
    with queue.mutex:
        pending = list(queue.queue)
    minimum = int(worker.version) + 1 - int(worker.staleness_threshold if hasattr(worker, "staleness_threshold")
                                             else worker.cfg.algorithm.staleness_threshold)
    for traj in pending:
        if int(traj.versions.min().item()) >= minimum:
            counts[traj.env_name] += 1
    return all(counts[n] >= quotas[n] for n in quotas), counts


def install_actor_gate(cls):
    train = cls.run_training
    @wraps(train)
    def train_with_receipt(worker, *args, **kwargs):
        ready, pending = buffered_next_quota(worker)
        start = time.monotonic()
        path = directory() / f"gate-actor-{worker._rank}.json"
        record = dict(busy=True, version=int(worker.version), start=start, next_quota_ready=ready,
                      pending=pending, quota=worker.rollout_store_quotas,
                      train_seconds=getattr(worker, "_accerl_train_seconds", 0.))
        publish(path, record)
        try:
            return train(worker, *args, **kwargs)
        finally:
            elapsed = time.monotonic()-start
            worker._accerl_train_seconds = smooth(record["train_seconds"], elapsed)
            publish(path, dict(record, busy=False, elapsed=elapsed))
    cls.run_training = train_with_receipt


def smooth(previous, current):
    return 0.75 * previous + 0.25 * current if previous > 0 else current


def hold_seconds(state, now, version, threshold, predicted_refill, already_waited):
    """Leave refill time before the next optimizer batch and never wait on actor progress."""
    if not state or not state["busy"] or abs(state["version"] - version) > threshold:
        return 0.
    elapsed = now - state["start"]
    estimate = state["train_seconds"]
    if estimate <= 0 or elapsed < 0 or elapsed >= min(estimate, 120.):
        return 0.
    if not state["next_quota_ready"] and predicted_refill is None:
        return 0.
    margin = 0. if state["next_quota_ready"] else 1.10 * predicted_refill
    slack = estimate - elapsed - margin
    # A cold estimate, stalled worker or a stale busy snapshot cannot block the native pipeline.
    return max(0., min(1.0, slack * 0.5, 8. - already_waited))


def install_rollout_gate(cls):
    generate = cls.generate_one_step
    receive = cls.recv_from

    @wraps(generate)
    async def measured_epoch(worker, *args, **kwargs):
        worker._accerl_epoch_wait = 0.
        worker._accerl_round = 0
        start = time.monotonic()
        result = await generate(worker, *args, **kwargs)
        duration = time.monotonic() - start - worker._accerl_epoch_wait
        worker._accerl_refill = smooth(getattr(worker, "_accerl_refill", 0.), duration)
        worker._accerl_rounds = worker._accerl_round
        return result

    @wraps(receive)
    def governed_receive(worker, *args, **kwargs):
        op = receive(worker, *args, **kwargs)
        if kwargs.get("tag") != "train_policy" or not kwargs.get("async_op"):
            return op

        class GatedRequest:
            async def async_wait(self):
                batch = await op.async_wait()
                if not any(not item.is_last for item in batch):
                    return batch
                worker._accerl_round += 1
                rounds = getattr(worker, "_accerl_rounds", 0)
                remaining = None
                if rounds:
                    remaining = worker._accerl_refill * max(0, rounds-worker._accerl_round+1) / rounds
                path = directory() / f"gate-actor-{worker._rank}.json"
                def latest():
                    try:
                        return json.loads(path.read_bytes())
                    except (FileNotFoundError, json.JSONDecodeError):
                        return None
                state = latest()
                version = int(worker.version)
                now = time.monotonic()
                delay = hold_seconds(state, now, version, int(worker.staleness_threshold),
                                     remaining, worker._accerl_epoch_wait)
                waited = 0.
                if delay:
                    deadline = now + delay
                    while time.monotonic() < deadline:
                        await asyncio.sleep(min(.10, max(0., deadline-time.monotonic())))
                        current = latest()
                        if not current or not current["busy"] or current["start"] != state["start"]:
                            break
                    waited = time.monotonic() - now
                    worker._accerl_epoch_wait += waited
                row = dict(rank=int(worker._rank), time_ns=time.time_ns(), rollout_version=version,
                           actor=state, estimated_refill_seconds=remaining, grant=True, wait_seconds=waited)
                with (directory() / f"gate-rollout-{worker._rank}.jsonl").open("a") as out:
                    out.write(json.dumps(row, allow_nan=False)+"\n")
                return batch

        return GatedRequest()

    cls.generate_one_step = measured_epoch
    cls.recv_from = governed_receive
