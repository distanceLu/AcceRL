"""Re-evaluate a completed native Spatial action budget using its original terminal weights."""
import json
from pathlib import Path
import re
import time

from weaver_run.reference_site.rlinf_counters.counts import counts_at_checkpoints
from weaver_run.reference_site.rlinf_spatial_modes import TRAINING_MODES, exact_checkpoint, select_action_milestones


def load_saved_final(source_root, *, mode):
    from weaver_run.reference_site.rlinf_spatial10_run import RLINF_COMMIT, training_config

    source = Path(source_root).resolve(strict=True)
    record = json.loads((source / "experiment.json").read_bytes())
    if (mode not in TRAINING_MODES or record["profile"] != "rlinf_spatial10" or record["mode"] != mode
            or record["label"] != source.name or Path(record["output"]) != source
            or not re.fullmatch(r"[0-9a-f]{40}", record["git_commit"])
            or record["rlinf_git_commit"] != RLINF_COMMIT):
        raise ValueError("Saved experiment identity or training revision differs")
    settings = record["settings"]
    budget = json.loads((source / "action_budget.json").read_bytes())
    if (settings.get("match_generated_actions") is not True or budget["reached"] is not True
            or budget["target"] != settings["target_env_steps"] or not budget["boundaries"]):
        raise ValueError("Source training did not reach its matched action budget")
    complete = json.loads((source / "training_complete.json").read_bytes())
    step = complete["global_step"]
    boundary = budget["boundaries"][-1]
    if (type(step) is not int or step < 1 or boundary["global_step"] != step
            or boundary["mode"] != mode or boundary["saved"] is not True):
        raise ValueError("Final checkpoint differs from the saved action boundary")
    expected = exact_checkpoint(source / training_config(mode), step)
    if Path(complete["full_weights"]) != expected or expected.resolve(strict=True) != expected:
        raise ValueError("Source checkpoint points outside its exact recorded step")
    milestones = select_action_milestones({row["global_step"]: row for row in budget["boundaries"]}, budget["target"])
    if milestones != budget["milestones"] or milestones[-1]["global_step"] != step:
        raise ValueError("Terminal action counts differ from the selected training milestone")
    world = 4
    if settings.get("system_arm") is not None:
        from weaver_run.reference_site.rlinf_system_arms import system_shape
        world = system_shape(settings["system_arm"])["actor"]
    counts, = counts_at_checkpoints(source / "rollout_counters", [(step, boundary["update_completed_ns"])],
                                    world_size=world)
    if counts["generated_valid_actions"] != boundary["generated_valid_actions"]:
        raise ValueError("Terminal action counts disagree with the rollout receipts")
    if settings.get("task_ids") is not None:
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import read_training_task_histogram
        hist = read_training_task_histogram(source / "rollout_counters", settings["task_ids"],
                                            cutoff_ns=boundary["update_completed_ns"])
        if hist["generated_valid_actions"] != counts["generated_valid_actions"]:
            raise ValueError("Saved source task histogram differs from the admitted training-action count")
    return dict(source_root=str(source), source_label=record["label"], source_git_commit=record["git_commit"],
                rlinf_git_commit=record["rlinf_git_commit"], mode=mode, settings=settings,
                global_step=step, full_weights=str(expected), weights_bytes=expected.stat().st_size,
                action_budget=budget, actual_action_counts=counts)


def evaluate(root, source_root, mode, *, eval_batch_size=1):
    from weaver_run.reference_site import rlinf_spatial10_run as run

    root = Path(root).resolve()
    source = Path(source_root).resolve()
    if root == source or source in root.parents or root in source.parents:
        raise ValueError("Frozen evaluation requires an independent output directory")
    training = load_saved_final(source, mode=mode)
    root.mkdir(parents=True, exist_ok=True)
    run.base_run.write_result(root / "source_training.json", training)
    step = training["global_step"]
    weights = training["full_weights"]
    start = time.monotonic()
    eval_extra = ["--weights", weights, "--policy-step", str(step), "--mode", mode]
    task_ids = training["settings"].get("task_ids")
    if task_ids is not None:
        eval_extra += ["--task-ids", ",".join(map(str, task_ids))]
        source_batch = training["settings"].get("eval_batch_size", 1)
        if eval_batch_size not in (1, source_batch):
            raise ValueError("Recovered three-task evaluation must preserve the original greedy batch size")
        eval_batch_size = source_batch
    if eval_batch_size > 1:
        eval_extra += ["--eval-batch-size", str(int(eval_batch_size))]
    run._invoke_inside(root, "eval-final-rlinf", eval_extra,
                       model_dir=run.PUBLIC_MODEL, output_dir=root, enable_gpu=True)
    seconds = time.monotonic() - start
    summary = json.loads((root / "frozen_final_rlinf_summary.json").read_bytes())
    modes = ["greedy", "stochastic"]
    full = json.loads((root / "frozen_final_rlinf_full.json").read_bytes())
    keys = {(r["task_id"], r["initial_state_id"], r["mode"]) for r in full["rows"]}
    tasks = range(10) if task_ids is None else task_ids
    expected = {(task, init, m) for task in tasks for init in range(50) for m in modes}
    if (summary["complete"] is not True or summary["total_episodes"] != len(expected)
            or len(full["rows"]) != len(expected) or keys != expected
            or any(summary["by_mode"][m]["episodes"] != 50 * len(tasks) for m in modes)):
        raise ValueError("Incomplete paired Spatial terminal panel")
    hashes = set()
    for index in range(4):
        shard = json.loads((root / f"frozen_final_rlinf_shard{index}.json").read_bytes())
        identity, audit = shard["identity"], shard["load_audit"]
        if (shard["complete"] is not True or identity["policy_step"] != step or identity["weights_path"] != weights
                or identity["shard_index"] != index or identity["preprocess"] != "weaver" or identity["modes"] != modes
                or (task_ids is not None and identity.get("task_ids") != task_ids)
                or audit["strict"] is not True or audit["loaded_weights"] is not True
                or not re.fullmatch(r"[0-9a-f]{64}", identity["weights_sha256"])):
            raise ValueError(f"Frozen evaluator shard {index} used an unexpected checkpoint or protocol")
        hashes.add(identity["weights_sha256"])
    if len(hashes) != 1:
        raise ValueError("Frozen evaluators loaded different checkpoint bytes")
    run.base_run.write_result(root / "frozen_milestones.json", {
        "action_targets": training["action_budget"]["milestones"],
        "checkpoints": [dict(global_step=step, actual_action_counts=training["actual_action_counts"],
                             weights_sha256=hashes.pop(), evaluation_seconds=seconds, by_mode=summary["by_mode"])],
    })
    return summary
