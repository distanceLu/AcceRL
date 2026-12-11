"""Use native RLinf optimizer boundaries and its checkpoint writer for an action budget."""
import json
import os
import shutil
import time
from functools import wraps
from pathlib import Path

WALLCLOCK_MINUTES = (30, 60, 90, 120)


def prune_nonfinal_optimizer_state(checkpoint_dir: Path) -> dict:
    """Keep full_weights.pt for evaluation, but remove intermediate dcp_checkpoint optimizer state."""
    checkpoint_dir = Path(checkpoint_dir)
    full_weights = checkpoint_dir / "actor" / "model_state_dict" / "full_weights.pt"
    dcp_dir = checkpoint_dir / "actor" / "dcp_checkpoint"
    if not full_weights.is_file() or full_weights.stat().st_size <= 0:
        return {"pruned_dcp": False, "freed_bytes": 0, "reason": "missing_full_weights"}
    if not dcp_dir.is_dir():
        return {"pruned_dcp": False, "freed_bytes": 0, "reason": "no_dcp_dir"}
    freed = sum(p.stat().st_size for p in dcp_dir.rglob("*") if p.is_file())
    shutil.rmtree(dcp_dir)
    return {"pruned_dcp": True, "freed_bytes": int(freed)}


def crossed_wall_minutes(start_ns, previous_ns, current_ns):
    return [m for m in WALLCLOCK_MINUTES if previous_ns < start_ns + m * 60_000_000_000 <= current_ns]


def verify_native_hooks(mode, training_seed, *, system_arm=None):
    """Exercise the same site import path with the real pinned RLinf classes, CPU-only."""
    import subprocess
    import sys

    observer = Path(__file__).parent
    env = dict(os.environ, ACCERL_ROLLOUT_COUNTER_DIR=os.getcwd(), ACCERL_MATCH_MODE=mode,
               ACCERL_MATCH_ACTION_TARGET="1000000", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(observer), env.get("PYTHONPATH"))))
    if training_seed is not None:
        env["ACCERL_TRAINING_SEED"] = str(training_seed)
    if system_arm is not None:
        env["ACCERL_SYSTEM_ARM"] = system_arm
    runner = ("rlinf.runners.async_ppo_embodied_runner import AsyncPPOEmbodiedRunner" if mode.startswith("async")
              else "rlinf.runners.embodied_runner import EmbodiedRunner")
    script = f"from {runner} as Runner; from pathlib import Path; import torch; "
    script += "assert Path(Runner._save_checkpoint.__code__.co_filename).name == 'matched.py'; "
    if training_seed is not None:
        script += "from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker as Rollout; "
        if system_arm is not None:
            script += ("assert Path(Rollout.predict.__code__.co_filename).name == 'system_gate.py'; "
                       "assert Path(Rollout.predict.__wrapped__.__code__.co_filename).name == 'matched.py'; ")
        else:
            script += "assert Path(Rollout.predict.__code__.co_filename).name == 'matched.py'; "
    if system_arm in ("scheduled", "bidir", "partial_bidir"):
        script += ("from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor as Actor; "
                   "from rlinf.workers.rollout.hf.async_huggingface_worker import AsyncMultiStepRolloutWorker as AsyncRollout; "
                   "assert Actor.run_training.__code__.co_name == 'train_with_receipt'; "
                   "assert AsyncRollout.recv_from.__code__.co_name == 'governed_receive'; ")
    if system_arm in ("bidir", "partial_bidir"):
        script += ("assert Actor.before_micro_batch.__code__.co_name == 'yielding_before_micro_batch'; ")
    if system_arm in ("bidir", "partial_mps", "partial_bidir"):
        script += ("from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor as BaseActor; "
                   "assert BaseActor.__init__.__code__.co_name == 'mps_capped_init'; ")
    subprocess.run([sys.executable, "-B", "-c", script + "assert not torch.cuda.is_initialized()"],
                   env=env, check=True)


class UpdateCounts:
    """Tail worker receipts in one pass. An actor boundary excludes later async generation."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.offsets = {}
        self.pending_env = []
        self.generated = 0
        self.last_cutoff = 0
        self.rollout_seeds = {}

    def read_update(self, step):
        rank_times = {}
        for path in self.directory.glob("worker-*.jsonl"):
            with path.open("rb") as stream:
                if os.environ.get("ACCERL_MATCH_MODE"):
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_SH)
                    end = os.fstat(stream.fileno()).st_size
                    fcntl.flock(stream, fcntl.LOCK_UN)
                else:
                    end = os.fstat(stream.fileno()).st_size
                stream.seek(self.offsets.get(path, 0))
                while stream.tell() < end:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    self.offsets[path] = stream.tell()
                    row = json.loads(line)
                    if row["event"] == "env":
                        if row["time_ns"] <= self.last_cutoff:
                            raise ValueError("Environment receipt arrived after its checkpoint decision")
                        self.pending_env.append((row["time_ns"], row["valid_actions"]))
                    elif row["event"] == "rollout_seed":
                        if row["rank"] in self.rollout_seeds:
                            raise ValueError("Duplicate rollout RNG initialization")
                        self.rollout_seeds[row["rank"]] = row["seed"]
                    elif row["event"] == "trained":
                        rank = row["rank"]
                        if row["rank_update"] != step or rank in rank_times:
                            raise ValueError(f"Unexpected learner receipt at update {step}, rank {rank}")
                        rank_times[rank] = row["time_ns"]
        seed = os.environ.get("ACCERL_TRAINING_SEED")
        ranks = 2 if os.environ.get("ACCERL_SYSTEM_ARM") == "separated" else 4
        if seed is not None and self.rollout_seeds != {rank: int(seed) + rank for rank in range(ranks)}:
            raise ValueError("Missing or inconsistent per-rank rollout RNG receipts")
        if set(rank_times) != set(range(ranks)):
            geometry = "two-rank" if ranks == 2 else "four-rank"
            raise ValueError(f"Missing {geometry} learner receipts at update {step}: {sorted(rank_times)}")
        cutoff = max(rank_times.values())
        if cutoff <= self.last_cutoff:
            raise ValueError("Nonmonotonic learner completion time")
        self.generated += sum(n for ts, n in self.pending_env if ts <= cutoff)
        self.pending_env = [(ts, n) for ts, n in self.pending_env if ts > cutoff]
        self.last_cutoff = cutoff
        return cutoff, self.generated


def thresholds(target):
    return [(target * i + 3) // 4 for i in range(1, 5)]


class _SyncBudgetComplete(Exception):
    pass


def install_runner(module, mode, target, directory):
    """The native callback runs once per update. Only request disk writes at real milestones."""
    asynchronous = mode.startswith("async")
    cls = module.AsyncPPOEmbodiedRunner if asynchronous else module.EmbodiedRunner
    # AsyncPPOEmbodiedRunner inherits the synchronous runner's checkpoint writer.
    save = cls._save_checkpoint
    directory = Path(directory)
    targets = thresholds(target)
    start = os.environ.get("ACCERL_GRPO_DISPATCHER_STARTED_NS")
    clock_start = int(start) if start is not None else None
    if clock_start is not None and (mode != "sync512grpo" or clock_start <= 0):
        raise ValueError("Invalid synchronous GRPO wall-clock origin")

    @wraps(save)
    def gated_save(runner):
        if not hasattr(runner, "_accerl_update_counts"):
            runner._accerl_update_counts = UpdateCounts(directory)
        counter = runner._accerl_update_counts
        step = int(runner.global_step)
        previous = counter.generated
        previous_cutoff = counter.last_cutoff
        cutoff, actions = counter.read_update(step)
        crossed = [t for t in targets if previous < t <= actions] if clock_start is None else []
        minutes = crossed_wall_minutes(clock_start, previous_cutoff, cutoff) if clock_start is not None else []
        at_cap = step == runner.max_steps
        saved = bool(crossed or minutes or at_cap)
        is_final = bool(at_cap or (WALLCLOCK_MINUTES[-1] in minutes if clock_start is not None else actions >= target))
        prune_info = None
        if saved:
            save(runner)
            if not is_final:
                ckpt_dir = (
                    Path(runner.cfg.runner.logger.log_path)
                    / str(runner.cfg.runner.logger.experiment_name)
                    / "checkpoints"
                    / f"global_step_{step}"
                )
                prune_info = prune_nonfinal_optimizer_state(ckpt_dir)
        row = dict(global_step=step, update_completed_ns=cutoff, previous_update_actions=previous,
                   generated_valid_actions=actions, crossed_targets=crossed, saved=saved,
                   safety_cap=at_cap, mode=mode)
        if prune_info is not None:
            row["pruned_nonfinal_dcp"] = bool(prune_info["pruned_dcp"])
            row["pruned_dcp_bytes"] = int(prune_info["freed_bytes"])
        elif saved and is_final:
            row["retained_final_optimizer_state"] = True
        if clock_start is not None:
            row["crossed_wall_minutes"] = minutes
            if saved:
                # The pinned native save waits for all actors to finish writing.
                row["checkpoint_completed_ns"] = time.time_ns()
        with (directory / "action_boundaries.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        if (WALLCLOCK_MINUTES[-1] in minutes if clock_start is not None else actions >= target):
            if asynchronous:
                # Upstream while loop exits through all of its normal drain and stop calls.
                runner.max_steps = step
            else:
                runner._accerl_stop_after_logged_update = True

    cls._save_checkpoint = gated_save
    if not asynchronous:
        log_step = cls._log_step_metrics
        run = cls.run

        @wraps(log_step)
        def log_and_check_limit(runner, *args, **kwargs):
            result = log_step(runner, *args, **kwargs)
            if getattr(runner, "_accerl_stop_after_logged_update", False):
                raise _SyncBudgetComplete
            return result

        @wraps(run)
        def run_to_budget(runner, *args, **kwargs):
            try:
                return run(runner, *args, **kwargs)
            except _SyncBudgetComplete:
                # Upstream synchronous run() ends with this exact cleanup.
                return runner._finish_run()

        cls._log_step_metrics = log_and_check_limit
        cls.run = run_to_budget


def read_boundaries(directory, schedule, mode):
    path = Path(directory) / "action_boundaries.jsonl"
    clock_start = schedule.get("dispatcher_started_ns")
    target = schedule.get("generated_action_target")
    targets = thresholds(target) if clock_start is None else []
    saved = []
    last = 0
    last_cutoff = clock_start or 0
    complete = False
    with path.open(encoding="utf-8") as data:
        for step, line in enumerate(data, 1):
            row = json.loads(line)
            now = row["generated_valid_actions"]
            crossed = [t for t in targets if last < t <= now]
            cutoff = row["update_completed_ns"]
            minutes = crossed_wall_minutes(clock_start, last_cutoff, cutoff) if clock_start is not None else []
            if (step > schedule["max_steps"] or row["global_step"] != step or row["mode"] != mode
                    or complete or now < last or row["previous_update_actions"] != last or cutoff <= last_cutoff
                    or row["crossed_targets"] != crossed or row["safety_cap"] != (step == schedule["max_steps"])
                    or (clock_start is not None and (row["crossed_wall_minutes"] != minutes
                        or (row["saved"] and row["checkpoint_completed_ns"] < cutoff)))
                    or row["saved"] != bool(crossed or minutes or row["safety_cap"])):
                raise ValueError(f"Inconsistent checkpoint boundary at update {step}")
            if row["saved"]:
                saved.append(row)
            last = now
            last_cutoff = cutoff
            complete = (WALLCLOCK_MINUTES[-1] in minutes if clock_start is not None else now >= target)
    if not saved or (not complete and (clock_start is not None or not saved[-1]["safety_cap"])):
        raise ValueError("Missing terminal checkpoint-budget boundary")
    return saved


def seed_rollout_worker(cls):
    """The upstream HF worker uses the default Torch RNG for categorical actions."""
    predict = cls.predict

    @wraps(predict)
    def seeded_predict(worker, *args, **kwargs):
        if not getattr(worker, "_accerl_rng_seeded", False):
            import torch
            from counts import emit

            root = int(os.environ["ACCERL_TRAINING_SEED"])
            if int(worker.cfg.actor.seed) != root or int(worker.cfg.env.train.seed) != root:
                raise ValueError("Worker seed differs from the admitted training seed")
            seed = root + int(worker._rank)
            torch.manual_seed(seed)
            worker._accerl_rng_seeded = True
            emit("rollout_seed", rank=int(worker._rank), seed=seed)
        return predict(worker, *args, **kwargs)

    cls.predict = seeded_predict
