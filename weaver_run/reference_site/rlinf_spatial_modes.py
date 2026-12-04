"""Configuration and checkpoint contract for the three upstream RLinf rollout modes."""

MODES = ("sync224full", "async224full", "async224carry")


def reference_arm(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown Spatial rollout comparison mode: {mode}")
    sync = mode == "sync224full"
    return {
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


def reference_checkpoints(schedule):
    return list(range(schedule["save_interval"], schedule["max_steps"] + 1, schedule["save_interval"]))


def exact_checkpoint(experiment_dir, step):
    path = experiment_dir / "checkpoints" / f"global_step_{step}" / "actor/model_state_dict/full_weights.pt"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint for evaluation at step {step}: {path}")
    return path
