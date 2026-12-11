"""Single-node feedback gate at native RLinf optimizer and rollout request boundaries."""
import asyncio
import contextlib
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


def apply_role_mps_cap(role: str):
    """Apply per-role asymmetric MPS active-thread cap before CUDA context creation."""
    env_key = "ACCERL_ACTOR_MPS_PERCENT" if role == "actor" else "ACCERL_ROLLOUT_MPS_PERCENT"
    cap = os.environ.get(env_key)
    if not cap:
        return None
    current = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    if current != cap:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            raise RuntimeError(
                f"Cannot switch CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for {role} from {current!r} to {cap!r} after CUDA init"
            )
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(cap)
    return str(cap)


def install_role_mps_init(cls, role: str):
    """Hook worker __init__ so per-role MPS cap is set before CUDA context init."""
    if getattr(cls, "_accerl_mps_init_installed", False):
        return
    original = cls.__init__

    @wraps(original)
    def mps_capped_init(worker, *args, **kwargs):
        apply_role_mps_cap(role)
        return original(worker, *args, **kwargs)

    cls.__init__ = mps_capped_init
    cls._accerl_mps_init_installed = True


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
    """Count pending queue + rollout_stores shards fresh enough for the next optimizer step."""
    quotas = worker.rollout_store_quotas
    counts = {name: 0 for name in quotas}
    minimum = int(worker.version) + 1 - int(worker.staleness_threshold if hasattr(worker, "staleness_threshold")
                                             else worker.cfg.algorithm.staleness_threshold)
    queue = getattr(worker, "_recv_queue", None)
    if queue is not None:
        with queue.mutex:
            pending = list(queue.queue)
        for traj in pending:
            if traj.env_name in counts and int(traj.versions.min().item()) >= minimum:
                counts[traj.env_name] += 1
    for name, store in getattr(worker, "rollout_stores", {}).items():
        if name not in counts:
            continue
        for item in getattr(store, "sl", ()):
            min_v = item[0][0] if isinstance(item[0], (tuple, list)) else item[0]
            if float(min_v) >= float(minimum):
                counts[name] += 1
    return all(counts[n] >= quotas[n] for n in quotas), counts


def quota_deficit(counts: dict, quotas: dict) -> int:
    return int(sum(max(0, int(quotas[n]) - int(counts.get(n, 0))) for n in quotas))


def plan_actor_microstep_yield(
    global_max_deficit: int,
    total_quota: int,
    num_micros: int,
    *,
    base_yield_s: float = 0.08,
    max_yield_s: float = 0.16,
    max_total_yield_s: float = 1.6,
) -> float:
    """Compute a lockstep per-microstep yield duration when any rank lacks next-step rollout quota."""
    if int(global_max_deficit) <= 0 or int(num_micros) <= 1:
        return 0.0
    deficit_frac = min(1.0, float(global_max_deficit) / float(max(1, int(total_quota))))
    raw = float(base_yield_s) * (0.5 + 0.5 * deficit_frac)
    per_micro_cap = float(max_total_yield_s) / float(int(num_micros) - 1)
    return max(0.0, min(float(max_yield_s), raw, per_micro_cap))


def _sync_global_max_deficit(worker, local_deficit: int) -> int:
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return int(local_deficit)
    backend = str(dist.get_backend()).lower()
    if backend == "nccl" and torch.cuda.is_available():
        device = getattr(worker, "device", None) or torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    tensor = torch.tensor([int(local_deficit)], dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def install_actor_gate(cls, *, enable_bidir_yield: bool = False):
    train = cls.run_training
    if enable_bidir_yield and not getattr(cls, "_accerl_bidir_micro_hook_installed", False):
        orig_before = cls.before_micro_batch

        @wraps(orig_before)
        def yielding_before_micro_batch(worker, model, is_last_micro_batch=False, *args, **kwargs):
            orig_ctx = orig_before(worker, model, is_last_micro_batch=is_last_micro_batch, *args, **kwargs)
            yield_s = float(getattr(worker, "_accerl_step_yield_s", 0.0) or 0.0)
            if is_last_micro_batch or yield_s <= 0.0:
                return orig_ctx

            @contextlib.contextmanager
            def _ctx():
                with orig_ctx:
                    yield
                import torch
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    dev = getattr(worker, "device", None)
                    if dev is not None and getattr(dev, "type", str(dev)).startswith("cuda"):
                        torch.cuda.synchronize(dev)
                    else:
                        torch.cuda.synchronize()
                t0 = time.monotonic()
                time.sleep(yield_s)
                dt = time.monotonic() - t0
                worker._accerl_step_yield_events = int(getattr(worker, "_accerl_step_yield_events", 0)) + 1
                worker._accerl_step_yield_total_s = float(getattr(worker, "_accerl_step_yield_total_s", 0.0)) + dt

            return _ctx()

        cls.before_micro_batch = yielding_before_micro_batch
        cls._accerl_bidir_micro_hook_installed = True

    @wraps(train)
    def train_with_receipt(worker, *args, **kwargs):
        ready, pending = buffered_next_quota(worker)
        local_deficit = quota_deficit(pending, worker.rollout_store_quotas)
        global_max_deficit = local_deficit
        planned_yield_s = 0.0
        num_micros = int(getattr(worker, "gradient_accumulation", 1) or 1)
        if enable_bidir_yield:
            global_max_deficit = _sync_global_max_deficit(worker, local_deficit)
            total_quota = sum(int(q) for q in worker.rollout_store_quotas.values())
            planned_yield_s = plan_actor_microstep_yield(global_max_deficit, total_quota, num_micros)
        worker._accerl_step_yield_s = planned_yield_s
        worker._accerl_step_yield_events = 0
        worker._accerl_step_yield_total_s = 0.0

        start = time.monotonic()
        path = directory() / f"gate-actor-{worker._rank}.json"
        record = dict(busy=True, version=int(worker.version), start=start, next_quota_ready=ready,
                      pending=pending, quota=worker.rollout_store_quotas,
                      local_deficit=local_deficit, global_max_deficit=global_max_deficit,
                      planned_yield_per_micro_s=planned_yield_s,
                      train_seconds=getattr(worker, "_accerl_train_seconds", 0.))
        publish(path, record)
        try:
            return train(worker, *args, **kwargs)
        finally:
            elapsed = time.monotonic() - start
            worker._accerl_train_seconds = smooth(record["train_seconds"], elapsed)
            yield_events = int(getattr(worker, "_accerl_step_yield_events", 0))
            yield_total_s = float(getattr(worker, "_accerl_step_yield_total_s", 0.0))
            worker._accerl_step_yield_s = 0.0
            publish(path, dict(record, busy=False, elapsed=elapsed,
                               yield_events=yield_events, yield_total_s=yield_total_s))
            if enable_bidir_yield:
                row = dict(
                    rank=int(worker._rank),
                    time_ns=time.time_ns(),
                    version=int(worker.version),
                    local_deficit=local_deficit,
                    global_max_deficit=global_max_deficit,
                    num_micros=num_micros,
                    planned_yield_per_micro_s=planned_yield_s,
                    yield_events=yield_events,
                    yield_total_s=yield_total_s,
                    elapsed_s=elapsed,
                )
                with (directory() / f"gate-actor-yield-{worker._rank}.jsonl").open("a") as out:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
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
