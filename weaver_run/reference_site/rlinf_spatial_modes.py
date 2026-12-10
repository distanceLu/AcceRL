"""Configuration and checkpoint contract for the three upstream RLinf rollout modes."""

MODES = ("sync224full", "async224full", "async224carry")


GRPO_MODE = "sync512grpo"
TRAINING_MODES = (*MODES, GRPO_MODE)


def reference_arm(mode, *, native_recipe="reference", training_seed=None):
    if mode not in TRAINING_MODES:
        raise ValueError(f"Unknown Spatial rollout comparison mode: {mode}")
    sync = mode == "sync224full"
    if native_recipe not in ("reference", "tuned"):
        raise ValueError(f"Unknown native RLinf recipe: {native_recipe}")
    if training_seed is not None and (type(training_seed) is not int or not 0 <= training_seed < 2**31 - 1000):
        raise ValueError("training_seed must be an integer in [0, 2**31 - 1000)")
    if mode == GRPO_MODE:
        arm = dict(name=mode, entry="train_embodied_agent.py", loss_type="actor",
                   training_preprocessing="weaver_resize_jpeg_crop_0.9", frozen_preprocessing="weaver",
                   auto_reset=False, total_num_envs=32, pipeline_stage_num=1, max_steps_per_rollout_epoch=512,
                   global_batch_size=512, micro_batch_size=8, gradient_checkpointing=True)
        if training_seed is not None:
            arm["training_seed"] = training_seed
        return arm
    arm = {
        "name": mode,
        "entry": "train_embodied_agent.py" if sync else "train_async.py",
        "loss_type": "actor_critic" if sync else "decoupled_actor_critic",
        "training_preprocessing": "weaver_resize_jpeg_crop_0.9",
        "frozen_preprocessing": "weaver",
        "auto_reset": mode == "async224carry",
        "total_num_envs": 16,
        "max_steps_per_rollout_epoch": 224,
        "global_batch_size": 448,
        "micro_batch_size": 16,
        "gradient_checkpointing": False,
    }
    if native_recipe == "tuned":
        arm["micro_batch_size"] = 16 if mode == "async224full" else 28
        arm["pipeline_stage_num"] = 2 if mode == "async224full" else 1
        arm["native_recipe"] = native_recipe
    if training_seed is not None:
        arm["training_seed"] = training_seed
    return arm


def select_action_milestones(counts_by_step, target):
    if target < 4:
        raise ValueError("At least four generated actions are required")
    rows = [(0, 0)]
    for step, counts in sorted(counts_by_step.items()):
        actual = counts["generated_valid_actions"]
        if step <= 0 or actual < rows[-1][1]:
            raise ValueError("Invalid or decreasing generated-action counts")
        rows.append((step, actual))
    result = []
    for quarter in range(1, 5):
        threshold = (quarter * target + 3) // 4
        crossed = next((i for i in range(1, len(rows)) if rows[i][1] >= threshold), None)
        result.append({
            "target_generated_actions": threshold,
            "global_step": rows[crossed][0] if crossed is not None else None,
            "generated_valid_actions": rows[crossed][1] if crossed is not None else None,
            "overshoot_actions": rows[crossed][1] - threshold if crossed is not None else None,
            "previous_saved_step": rows[crossed - 1 if crossed is not None else -1][0],
            "previous_saved_actions": rows[crossed - 1 if crossed is not None else -1][1],
        })
    return result


def reference_checkpoints(schedule):
    return list(range(schedule["save_interval"], schedule["max_steps"] + 1, schedule["save_interval"]))


def exact_checkpoint(experiment_dir, step):
    path = experiment_dir / "checkpoints" / f"global_step_{step}" / "actor/model_state_dict/full_weights.pt"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint for evaluation at step {step}: {path}")
    return path
