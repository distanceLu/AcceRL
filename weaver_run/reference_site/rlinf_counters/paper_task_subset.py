"""Trace the task composition of a matched three-task native Spatial run."""
import json
from pathlib import Path


def parse_task_ids(raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",")]
        if any(len(s) != 1 or s not in "0123456789" for s in items):
            raise ValueError("Expected three comma-separated Spatial task IDs in 0..9")
        raw = [int(s) for s in items]
    if (not isinstance(raw, (tuple, list)) or len(raw) != 3
            or any(type(v) is not int or not 0 <= v < 10 for v in raw) or len(set(raw)) != 3):
        raise ValueError("Expected three distinct Spatial task IDs in 0..9")
    return tuple(sorted(raw))


def chunk_task_histogram(pre_reset_tasks, valid_actions, task_ids):
    """Attribute each generated prefix to the task that supplied that chunk's observation."""
    if len(pre_reset_tasks) != len(valid_actions):
        raise ValueError("Chunk task IDs and environment batch lengths differ")
    result = {}
    for task, actions in zip(pre_reset_tasks, valid_actions):
        task, actions = int(task), int(actions)
        if task not in task_ids or actions < 0:
            raise ValueError(f"Unexpected Spatial task {task} or negative action count {actions}")
        result[task] = result.get(task, 0) + actions
    return result


def grouped_rollout_states(task_trials, rollout_epoch, group_size):
    """Verify complete, same-state groups at the learner before GRPO normalization."""
    import numpy as np

    states = np.asarray(task_trials)
    if (states.ndim != 3 or states.shape[-1] != 2 or group_size <= 1 or rollout_epoch <= 0
            or not states.shape[0] or not states.shape[1]
            or states.shape[0] % rollout_epoch or states.shape[1] % group_size):
        raise ValueError("RLinf GRPO shard lacks complete epochs and reset-state groups")
    # Upstream lays out [epochs * time, envs, ...] before moving epochs into the batch.
    groups = states.reshape(rollout_epoch, -1, states.shape[1] // group_size, group_size, 2)
    if not np.all(groups == groups[:, :1, :, :1, :]):
        raise ValueError("RLinf GRPO group members changed tasks or initial states")
    return groups[:, 0, :, 0, :].reshape(-1, 2)


def read_training_task_histogram(directory, task_ids, *, cutoff_ns):
    """Use the same inclusive env-receipt cutoff as the actual training action budget."""
    task_ids = parse_task_ids(task_ids)
    by_task = {str(task): 0 for task in task_ids}
    n_events = 0
    for path in Path(directory).glob("worker-*.jsonl"):
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.endswith("\n"):
                    continue
                record = json.loads(line)
                if record["event"] != "env" or record["time_ns"] > cutoff_ns:
                    continue
                counts = record.get("task_valid_actions")
                if (not counts or not counts.keys() <= by_task.keys()
                        or any(type(n) is not int or n < 0 for n in counts.values())
                        or sum(counts.values()) != record["valid_actions"]):
                    raise ValueError("Incomplete or out-of-scope native task action receipt")
                for task, count in counts.items():
                    by_task[task] += count
                n_events += 1
    if not all(by_task.values()):
        raise ValueError("One or more selected tasks produced no valid actions")
    return dict(task_ids=list(task_ids), by_task=by_task, env_events=n_events,
                generated_valid_actions=sum(by_task.values()), cutoff_ns=cutoff_ns)


def read_grpo_group_coverage(directory, task_ids, *, steps, epochs):
    """Audit the observed samples and filtered groups by outer update, rank and initial state."""
    from collections import Counter
    from .counts import events_from_directory

    task_ids = parse_task_ids(task_ids)
    observed, retained, seen = [], [], set()
    by_update = {step: Counter({task: 0 for task in task_ids}) for step in range(1, steps + 1)}
    for row in events_from_directory(directory):
        if row["event"] != "grpo_groups":
            continue
        key = row["rank_update"], row["rank"]
        all_keys = list(map(tuple, row["task_trial_ids"]))
        kept_keys = list(map(tuple, row["kept_task_trial_ids"]))
        if (key in seen or key[0] not in by_update or key[1] not in range(4)
                or row["group_size"] != 8 or len(all_keys) != epochs or Counter(kept_keys) - Counter(all_keys)
                or row["groups"] != len(all_keys) or row["kept_groups"] != len(kept_keys)
                or any(task not in task_ids or not 0 <= trial < 50 for task, trial in all_keys)):
            raise ValueError(f"Invalid GRPO rank/update group audit: {key}")
        seen.add(key)
        observed.extend(all_keys)
        retained.extend(kept_keys)
        by_update[key[0]].update(task for task, trial in kept_keys)
    if len(seen) != 4 * steps:
        raise ValueError("Missing GRPO rank/update group receipts")
    return dict(raw_groups=len(observed), kept_groups=len(retained),
                raw_unique_states=len(set(observed)), kept_unique_states=len(set(retained)),
                kept_by_task_and_update=by_update,
                kept_trial_ids={task: sorted({trial for t, trial in retained if t == task}) for task in task_ids})
