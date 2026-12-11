"""Action accounting for the pinned public Spatial comparison."""
import json
import os
import time
from functools import wraps
from pathlib import Path


def valid_actions_before_reset(prefix_mask, done, alive, auto_reset):
    counts = prefix_mask.sum(axis=1) * alive
    if not auto_reset:
        alive[done] = False
    return counts


def fix_carry_chunk_rewards(chunk_rewards, valid_action_mask, past_dones):
    """Mask post-done sub-step rewards and align terminal reward with auto_reset done[:, -1]."""
    if not past_dones.any():
        return chunk_rewards
    fixed = chunk_rewards.clone()
    masked_sum = (chunk_rewards * valid_action_mask.to(chunk_rewards.dtype)).sum(dim=1)
    fixed[past_dones] = 0
    fixed[past_dones, -1] = masked_sum[past_dones]
    return fixed


def summarize_receipts(events):
    sim = valid = consumed = updates = 0
    unique = {}
    for event in events:
        if event["event"] == "env":
            sim += event["simulator_actions"]
            valid += event["valid_actions"]
        elif event["event"] == "trained":
            updates += 1
            for key, count in event["chunks"]:
                if unique.setdefault(key, count) != count:
                    raise ValueError(f"Inconsistent action count for chunk {key}")
                consumed += count
    return dict(simulator_actions=sim, generated_valid_actions=valid,
                rank_updates=updates, consumed_valid_actions_with_reuse=consumed,
                unique_consumed_valid_actions=sum(unique.values()),
                unique_consumed_nonpadding_chunks=sum(n > 0 for n in unique.values()))


def events_from_directory(directory):
    for file in Path(directory).glob("worker-*.jsonl"):
        with file.open(encoding="utf-8") as source:
            for line in source:
                if line.endswith("\n"):
                    yield json.loads(line)


def counts_at_checkpoints(directory, checkpoints, world_size=4):
    """Join generation at checkpoint wall time with updates stored in its weights."""
    events = list(events_from_directory(directory))
    reports = []
    for step, timestamp_ns in checkpoints:
        rank_updates = [set() for _ in range(world_size)]
        selected = []
        for row in events:
            if row["event"] == "env" and row["time_ns"] <= timestamp_ns:
                selected.append(row)
            elif row["event"] == "trained" and row["rank_update"] <= step:
                rank, update = row["rank"], row["rank_update"]
                if not 0 <= rank < world_size or update in rank_updates[rank]:
                    raise ValueError(f"Unexpected or duplicate actor update {rank}/{update}")
                rank_updates[rank].add(update)
                selected.append(row)
        expected = set(range(1, step + 1))
        if any(updates != expected for updates in rank_updates):
            raise ValueError(f"Missing actor update receipts for step {step}")
        report = summarize_receipts(selected)
        if not report["generated_valid_actions"] or not report["unique_consumed_valid_actions"]:
            raise ValueError(f"Missing environment or learner action counts at step {step}")
        reports.append(report)
    return reports


def emit(event, **fields):
    path = Path(os.environ["ACCERL_ROLLOUT_COUNTER_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"worker-{os.getpid()}.jsonl").open("a", encoding="utf-8") as out:
        if os.environ.get("ACCERL_MATCH_MODE"):
            # Timestamp and publish under the same lock as the optimizer's snapshot.
            import fcntl
            fcntl.flock(out, fcntl.LOCK_EX)
        out.write(json.dumps(dict(event=event, time_ns=time.time_ns(), **fields),
                             separators=(",", ":")) + "\n")


TRACE = "accerl_chunk_and_action_count"
_next_row = 0


def observe_environment(env_class):
    import numpy as np
    import torch
    reset, chunk_step = env_class.reset, env_class.chunk_step
    expected_tasks = None
    if "ACCERL_TRAIN_TASK_IDS" in os.environ:
        if __package__:
            from .paper_task_subset import parse_task_ids, chunk_task_histogram
        else:  # sitecustomize puts this directory first on the native worker's path.
            from paper_task_subset import parse_task_ids, chunk_task_histogram
        expected_tasks = parse_task_ids(os.environ["ACCERL_TRAIN_TASK_IDS"])

    @wraps(reset)
    def on_reset(env, env_idx=None, *args, **kwargs):
        result = reset(env, env_idx, *args, **kwargs)
        if not env.is_eval:
            if not hasattr(env, "_accerl_alive"):
                env._accerl_alive = np.zeros(env.num_envs, dtype=bool)
            env._accerl_alive[slice(None) if env_idx is None else env_idx] = True
        return result

    @wraps(chunk_step)
    def on_chunk(env, *args, **kwargs):
        global _next_row
        pre_reset_tasks = None
        group_trials = None
        if expected_tasks and not env.is_eval:
            if tuple(sorted(env.task_id_filter or ())) != expected_tasks:
                raise ValueError("Native LIBERO task_id_filter differs from the admitted training subset")
            pre_reset_tasks = tuple(env.task_ids)
            if getattr(env, "group_size", 1) > 1:
                group_trials = tuple(env.trial_ids)
        result = chunk_step(env, *args, **kwargs)
        if env.is_eval:
            return result
        obs_list, chunk_rewards, terminals, truncations, infos = result
        valid_mask_tensor = infos[-1]["valid_action_mask"]
        past_dones_tensor = (terminals | truncations).any(dim=1)
        if env.auto_reset and os.environ.get("ACCERL_FIX_CARRY_CHUNK_REWARD") == "1":
            chunk_rewards = fix_carry_chunk_rewards(chunk_rewards, valid_mask_tensor, past_dones_tensor)
            result = (obs_list, chunk_rewards, terminals, truncations, infos)
        mask = valid_mask_tensor.numpy()
        done = past_dones_tensor.numpy()
        counts = valid_actions_before_reset(mask, done, env._accerl_alive, env.auto_reset)
        ids = np.arange(_next_row, _next_row + len(counts), dtype=np.int64)
        _next_row += len(counts)
        ids += os.getpid() << 32
        columns = [ids, counts]
        if group_trials is not None:
            columns.extend((pre_reset_tasks, group_trials))
        infos[-1][TRACE] = torch.from_numpy(np.stack(columns, axis=-1))
        task_fields = {}
        if pre_reset_tasks is not None:
            task_fields["task_valid_actions"] = chunk_task_histogram(pre_reset_tasks, counts, expected_tasks)
        emit("env", simulator_actions=int(mask.size), valid_actions=int(counts.sum()), **task_fields)
        return result

    env_class.reset = on_reset
    env_class.chunk_step = on_chunk


def observe_export(env_worker):
    select_infos = env_worker._select_trajectory_infos

    @wraps(select_infos)
    def export(worker, infos, env):
        selected = select_infos(worker, infos, env)
        if infos is not None and TRACE in infos:
            return {**(selected or {}), TRACE: infos[TRACE]}
        return selected

    env_worker._select_trajectory_infos = export


def observe_batch(actor_class):
    process = actor_class._process_received_rollout_batch

    @wraps(process)
    def record_batch(worker, rollout_batch, spec):
        # Drop our diagnostics before the native learner transforms its inputs.
        fields = dict(rollout_batch.get("trajectory_infos", {}))
        trace = fields.pop(TRACE)
        rollout_batch = dict(rollout_batch)
        if fields:
            rollout_batch["trajectory_infos"] = fields
        else:
            rollout_batch.pop("trajectory_infos")
        grouped_states = None
        if os.environ.get("ACCERL_TRAIN_TASK_IDS") and spec.cfg.group_size > 1:
            if __package__:
                from .paper_task_subset import grouped_rollout_states
            else:
                from paper_task_subset import grouped_rollout_states
            grouped_states = grouped_rollout_states(trace[..., 2:].cpu().numpy(),
                                                    spec.cfg.rollout_epoch, spec.cfg.group_size)
        batch, metrics = process(worker, rollout_batch, spec)
        if grouped_states is not None:
            # Upstream already applied first-done and group reward filters here.
            kept = batch["loss_mask"].any(dim=(0, 2)).reshape(len(grouped_states), spec.cfg.group_size)
            if (kept.any(dim=1) != kept.all(dim=1)).any().item():
                raise ValueError("RLinf GRPO filter kept only part of a group")
            retained = grouped_states[kept.all(dim=1).detach().cpu().numpy()]
            emit("grpo_groups", rank=worker._rank, rank_update=getattr(worker, "_accerl_rank_update", 0) + 1,
                 group_size=spec.cfg.group_size, kept_task_trial_ids=retained.tolist(),
                 task_trial_ids=grouped_states.tolist(),
                 groups=len(grouped_states), kept_groups=len(retained))
        worker._accerl_batch = trace[..., :2].reshape(-1, 2).tolist()
        return batch, metrics

    actor_class._process_received_rollout_batch = record_batch


def observe_training(actor_class):
    run = actor_class.run_training

    @wraps(run)
    def trained(worker, *args, **kwargs):
        result = run(worker, *args, **kwargs)
        worker._accerl_rank_update = getattr(worker, "_accerl_rank_update", 0) + 1
        emit("trained", rank=worker._rank, version=int(worker.version),
             rank_update=worker._accerl_rank_update,
             chunks=worker._accerl_batch)
        return result

    actor_class.run_training = trained


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_receipts(events_from_directory(args.directory)), indent=2))
