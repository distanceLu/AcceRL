"""Queue admission for pinned four-GPU RLinf Spatial-10 public traj1 probes, sweeps, and 1M runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from weaver_run.reference_site.rlinf_spatial_modes import GRPO_MODE, TRAINING_MODES
from weaver_run.reference_site.rlinf_compact_control import MODES as COMPACT_MODES, SEEDED, FOLLOW, PROFILE as PROFILE_MODES
from weaver_run.reference_site.rlinf_compact.variants import SERIES as LAG_SERIES, SFT_PAIR
from weaver_run.reference_site.spatial_fair import BATCH_SECONDS, CHECKPOINT_EVAL_SECONDS, FAIR_MODES, MPS_RETRY_SECONDS


PROFILE = "rlinf_spatial10"
PROJECTION_CHECK = "spatial10-profile-projection-integrity"
EGL_CHECK = "spatial10-profile-egl-health"
EGL_PAIR = "spatial10-profile-egl-pair"
EGL_CONTROLS = "spatial10-profile-egl-controls"
EGL_WIDE = "spatial10-profile-egl-wide"
EGL_MODES = (EGL_CHECK,EGL_PAIR,EGL_CONTROLS,EGL_WIDE)
RENDER_EVAL = "official-spatial-checkpoint-render3"


def accepts_checkpoint(mode, source_mode):
    if mode in SFT_PAIR:return False
    if mode in FOLLOW:
        return source_mode in (mode.replace('-follow-','-seed-'),mode)
    if mode in ('official-spatial-checkpoint',RENDER_EVAL) and source_mode in COMPACT_MODES:
        return source_mode not in PROFILE_MODES
    return source_mode in (OFFICIAL_TRAIN_MODE,'official-spatial-resume')


OFFICIAL_EVAL_MODES = ("official-spatial-grpo", "official-spatial-sft", "official-spatial-sft-sample")
OFFICIAL_TRAIN_MODE = "official-spatial-train1"
OFFICIAL_JOBS = {"official-spatial-resume": "rlinf_official_resume.py",
                 RENDER_EVAL: "rlinf_official_checkpoint_eval.py",
                 **{mode: "rlinf_official_resume.py" for mode in COMPACT_MODES},
                 "official-spatial-checkpoint": "rlinf_official_checkpoint_eval.py"}
OFFICIAL_MODES = (*OFFICIAL_EVAL_MODES, OFFICIAL_TRAIN_MODE, *OFFICIAL_JOBS)
TIMEOUT_BY_MODE = {
    PROJECTION_CHECK: 900,
    EGL_CHECK: 480,
    EGL_PAIR: 480,
    EGL_CONTROLS: 480,
    EGL_WIDE: 480,
    "fair-short-batch": BATCH_SECONDS,
    "fair-mps-retry": MPS_RETRY_SECONDS,
    "fair-fwd-greedy": CHECKPOINT_EVAL_SECONDS,
    **{mode: 24 * 60 * 60 for mode in TRAINING_MODES},
    "probe-ab-p0": 3 * 60 * 60,
    "task5-p0-mj337": 60 * 60,
    "suite-p0-mj337": 3 * 60 * 60,
    "rlinf-suite-p0-mj337": 3 * 60 * 60,
    "grpo-cross-eval": 4 * 60 * 60,
    **{mode: 3 * 60 * 60 for mode in OFFICIAL_EVAL_MODES},
    OFFICIAL_TRAIN_MODE: 4 * 60 * 60,
    "official-spatial-resume": 16 * 60 * 60,
    **{mode: (10 if mode == "spatial10-compact-series" or mode in LAG_SERIES else 5) * 60 * 60
       for mode in COMPACT_MODES},
    "official-spatial-checkpoint": 3 * 60 * 60,
    RENDER_EVAL: 3 * 60 * 60,
    "speed-sweep": 3 * 60 * 60,
    "train-1m": 12 * 60 * 60,
}


def receipt_for(record, row):
    return {
        "label": record["label"],
        "mode": record["mode"],
        "output": record["output"],
        "submission_id": record["job"]["submission_id"],
        "job_id": row["id"],
        "state": row["state"],
        "position": row["position"],
        "git_commit": record["git_commit"],
        "rlinf_git_commit": record["rlinf_git_commit"],
        "waiting_behind": record["waiting_behind"],
    }


def submit(
    cli,
    label,
    *,
    mode,
    rlinf_commit,
    check_only=False,
    speed_sweep_dir=None,
    lr=None,
    value_lr=None,
    critic_warmup_steps=10,
    staleness_threshold=None,
    target_env_steps=1_000_000,
    save_interval=None,
    native_recipe="reference",
    training_seed=None,
    match_generated_actions=False,
    temperature_train=None,
    update_epoch=None,
    fix_carry_chunk_reward=False,
    final_eval_only=False,
    evaluate_from=None,
    eval_batch_size=1,
    source_commit=None,
    task_ids=None,
    system_arm=None,
    total_num_envs=None,
    clip_grad=None,
    clip_ratio_high=None,
    use_fp32_master_params=False,
    lr_scheduler=None,
    lr_warmup_steps=None,
    recompute_logprobs=False,
    weight_syncer=None,
    grpo_p0=False,
    grpo_wallclock_g16=False,
    official_source=None,
    official_step=None,
):
    cli.require(cli.LABEL.fullmatch(label), "Invalid RLinf Spatial-10 experiment label")
    cli.require(mode in TIMEOUT_BY_MODE, f"Unsupported RLinf Spatial-10 mode: {mode!r}")
    if mode in SEEDED:
        cli.require(type(training_seed) is int and 0 < training_seed <= 1_000_000, "Matched seed required")
    if mode in (PROJECTION_CHECK,*EGL_MODES):
        cli.require(training_seed is None and native_recipe=="reference"and not match_generated_actions,
                    "Device checks have no training settings")
    if mode in OFFICIAL_JOBS:
        cli.require(isinstance(official_source, str) and cli.LABEL.fullmatch(official_source)
                    and official_source != label and type(official_step) is int and official_step > 0,
                    "Select an independent official source and a positive outer step")
        if official_source == "public-sft":
            cli.require(mode == "official-spatial-resume" or (mode in SFT_PAIR and official_step in (2,4,6)),
                        "Unsupported public SFT training origin or horizon")
        else:
            src = cli.EXPERIMENTS / official_source
            cli.require(src.resolve() == src and (src / "experiment.json").is_file(), "Missing official source")
            meta = json.loads((src / "experiment.json").read_bytes())
            legacy = (mode == "official-spatial-checkpoint" and official_step == 61
                      and official_source == "261210_tri_grpo_sync41_480k"
                      and meta.get("mode") == "sync512grpo"
                      and meta.get("git_commit") == "a467df425f55ced354edbcdc1c5094f3bad28f42")
            cli.require((legacy or accepts_checkpoint(mode,meta.get("mode")))
                        and meta.get("label") == official_source and meta.get("rlinf_git_commit") == rlinf_commit,
                        "Wrong official checkpoint identity")
    else:
        cli.require(official_step is None and official_source is None, "Source and step only for official checkpoint jobs")
    if mode in ("grpo-cross-eval",PROJECTION_CHECK,*EGL_MODES) or mode in OFFICIAL_MODES:
        cli.require(not any((lr is not None, value_lr is not None, speed_sweep_dir is not None, temperature_train is not None,
                             update_epoch is not None, staleness_threshold is not None, save_interval is not None,
                             target_env_steps != 1_000_000, eval_batch_size != 1, critic_warmup_steps != 10)),
                    "The official protocol and checkpoint are fixed")
    if grpo_wallclock_g16:
        cli.require(mode == GRPO_MODE and evaluate_from is None and not final_eval_only and not grpo_p0,
                    "The GRPO wall-clock arm requires fresh training and all four timed evaluations")
    if task_ids is not None:
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids
        task_ids = parse_task_ids(task_ids)
        cli.require((mode in TRAINING_MODES and evaluate_from is None and match_generated_actions)
                    or (mode == "rlinf-suite-p0-mj337" and evaluate_from is None),
                    "Task filtering requires matched native training or the paired Spatial P0 evaluation")
    if grpo_p0 and (mode != GRPO_MODE or evaluate_from is not None):
        raise ValueError("--grpo-p0 is only valid for a fresh synchronous GRPO run")
    if mode == GRPO_MODE and evaluate_from is None:
        cli.require(task_ids is not None and system_arm == "sync" and match_generated_actions and training_seed is not None,
                    "GRPO training requires --task-ids, --system-arm sync, --training-seed and --match-generated-actions")
        cli.require(not any((use_fp32_master_params, value_lr is not None, fix_carry_chunk_reward, recompute_logprobs,
                             staleness_threshold is not None, weight_syncer is not None))
                    and critic_warmup_steps in (0, 10), "GRPO has no critic or asynchronous behavior-policy correction")
        critic_warmup_steps = 0
    if system_arm is not None:
        from weaver_run.reference_site.rlinf_spatial10_run import verify_system_mode
        verify_system_mode(system_arm, mode, task_ids, native_recipe)
    from weaver_run.reference_site.rlinf_spatial_modes import reference_arm
    if mode in TRAINING_MODES:
        reference_arm(mode, native_recipe=native_recipe, training_seed=training_seed)
    elif native_recipe != "reference" or (training_seed is not None and mode not in SEEDED) or match_generated_actions:
        raise ValueError("Native recipe, training seed and action matching require a native rollout comparison mode")
    if temperature_train is not None and temperature_train <= 0:
        raise ValueError("temperature_train must be positive")
    if update_epoch is not None and update_epoch < 1:
        raise ValueError("update_epoch must be at least 1")
    if eval_batch_size < 1:
        raise ValueError("eval_batch_size must be at least 1")
    if fix_carry_chunk_reward and mode != "async224carry":
        raise ValueError("--fix-carry-chunk-reward requires mode async224carry")
    if recompute_logprobs and mode != "sync224full":
        raise ValueError("--recompute-logprobs requires mode sync224full")
    if weight_syncer is not None and weight_syncer not in ("patch", "bucket"):
        raise ValueError("weight_syncer must be patch or bucket")
    if clip_grad is not None and clip_grad <= 0:
        raise ValueError("clip_grad must be positive")
    if clip_ratio_high is not None and clip_ratio_high <= 0:
        raise ValueError("clip_ratio_high must be positive")
    if lr_scheduler is not None and lr_scheduler not in ("constant", "cosine", "openpi_cosine"):
        raise ValueError("lr_scheduler must be constant, cosine, or openpi_cosine")
    if lr_warmup_steps is not None and lr_warmup_steps < 0:
        raise ValueError("lr_warmup_steps must be nonnegative")
    if total_num_envs is not None and (type(total_num_envs) is not int or total_num_envs <= 0 or total_num_envs % 4 != 0):
        raise ValueError("total_num_envs must be a positive multiple of 4")
    if any((total_num_envs is not None, clip_grad is not None, clip_ratio_high is not None,
            use_fp32_master_params, lr_scheduler is not None, lr_warmup_steps is not None,
            recompute_logprobs, weight_syncer is not None)) and mode not in TRAINING_MODES:
        raise ValueError("PPO/diagnostic training overrides require a native rollout comparison mode")
    if final_eval_only and mode not in TRAINING_MODES:
        raise ValueError("--final-eval-only requires a native rollout comparison mode")
    source_root = None
    if evaluate_from is not None:
        cli.require(mode in TRAINING_MODES and cli.LABEL.fullmatch(evaluate_from) and label != evaluate_from,
                    "Expected a distinct native training experiment as the source")
        cli.require(not any((lr is not None, value_lr is not None, staleness_threshold is not None,
                             speed_sweep_dir is not None, native_recipe != "reference", training_seed is not None,
                             match_generated_actions, temperature_train is not None, update_epoch is not None,
                             fix_carry_chunk_reward, total_num_envs is not None, clip_grad is not None,
                             clip_ratio_high is not None, use_fp32_master_params, lr_scheduler is not None,
                             lr_warmup_steps is not None, recompute_logprobs, weight_syncer is not None,
                             save_interval is not None, target_env_steps != 1_000_000,
                             critic_warmup_steps != 10)), "A saved final evaluation takes its training settings from the source")
        source_root = cli.EXPERIMENTS / evaluate_from
        cli.require(source_root.resolve() == source_root, "Redirected evaluation source")
    if match_generated_actions and target_env_steps < 4:
        raise ValueError("Invalid generated-action target")
    if save_interval is None:
        save_interval = 1 if match_generated_actions else (70 if mode in TRAINING_MODES else 50)
    if match_generated_actions and save_interval != 1:
        raise ValueError("Generated-action checkpoint gating requires a callback every update")
    settings = (dict(source_label=official_source, target_step=official_step)
                if mode in OFFICIAL_JOBS else None)
    if mode in SEEDED:
        settings['training_seed'] = training_seed
    if mode in TRAINING_MODES:
        cli.require(speed_sweep_dir is None, "Matched rollout comparisons use fixed four-GPU geometry")
        cli.require(target_env_steps > 0 and save_interval > 0, "Invalid budget or checkpoint interval")
        if lr is None:
            lr = 2e-5
        settings = dict(lr=lr, value_lr=value_lr, critic_warmup_steps=critic_warmup_steps,
                        staleness_threshold=staleness_threshold, target_env_steps=target_env_steps,
                        save_interval=save_interval)
        if native_recipe != "reference":
            settings["native_recipe"] = native_recipe
        if training_seed is not None:
            settings["training_seed"] = training_seed
        if match_generated_actions:
            settings["match_generated_actions"] = True
        if temperature_train is not None:
            settings["temperature_train"] = temperature_train
        if update_epoch is not None:
            settings["update_epoch"] = int(update_epoch)
        if fix_carry_chunk_reward:
            settings["fix_carry_chunk_reward"] = True
        if total_num_envs is not None:
            settings["total_num_envs"] = int(total_num_envs)
        if clip_grad is not None:
            settings["clip_grad"] = float(clip_grad)
        if clip_ratio_high is not None:
            settings["clip_ratio_high"] = float(clip_ratio_high)
        if use_fp32_master_params:
            settings["use_fp32_master_params"] = True
        if lr_scheduler is not None:
            settings["lr_scheduler"] = lr_scheduler
        if lr_warmup_steps is not None:
            settings["lr_warmup_steps"] = int(lr_warmup_steps)
        if recompute_logprobs:
            settings["recompute_logprobs"] = True
        if weight_syncer is not None:
            settings["weight_syncer"] = weight_syncer
        if grpo_p0:
            settings["grpo_p0"] = True
        if grpo_wallclock_g16:
            settings["grpo_wallclock_g16"] = True
        if final_eval_only:
            settings["final_eval_only"] = True
        if task_ids is not None:
            settings["task_ids"] = list(task_ids)
        if system_arm is not None:
            settings["system_arm"] = system_arm
        if eval_batch_size > 1:
            settings["eval_batch_size"] = int(eval_batch_size)
        if source_root is not None:
            settings = {"evaluate_from": str(source_root), "final_eval_only": True}
            if eval_batch_size > 1:
                settings["eval_batch_size"] = int(eval_batch_size)
    elif mode == "rlinf-suite-p0-mj337" and task_ids is not None:
        settings = {"task_ids": list(task_ids), "eval_batch_size": eval_batch_size}
    root = cli.EXPERIMENTS / label
    cli.require(root.resolve() == root, "Redirected RLinf Spatial-10 output directory")
    sid = "weaver-rlinf-sp10-" + label
    found = cli.lookup(sid)
    record_path = root / "experiment.json"
    receipt_path = root / "submission.json"
    if root.exists() or found:
        cli.require(record_path.is_file(), "Missing RLinf Spatial-10 experiment identity for this label")
        previous = json.loads(record_path.read_bytes())
        cli.require(source_commit is None or previous.get("git_commit") == source_commit,
                    "Requested commit differs from existing RLinf experiment")
        if settings is not None:
            cli.require(previous.get("settings") == settings, "Different rollout settings for existing label")
        cli.require(
            previous.get("profile") == PROFILE
            and previous.get("mode") == mode
            and previous.get("label") == label
            and previous.get("output") == str(root)
            and previous.get("job", {}).get("submission_id") == sid,
            "Experiment label already belongs to another run",
        )
        if found:
            job = previous["job"]
            cli.require(
                all(found[key] == job[key] for key in ("name", "cwd", "manual", "timeout_seconds"))
                and json.loads(found["argv_json"]) == job["argv"],
                "Existing queue row differs from admission",
            )
            receipt = receipt_for(previous, found)
            if not check_only and not receipt_path.exists():
                cli.json_write(receipt_path, receipt)
            return receipt
        cli.require(set(root.iterdir()) == {record_path}, "Output has artifacts without a queue row")

    branch_head = cli.published(cli.CHECKOUT, push=not check_only)
    commit = cli.source_revision(cli.CHECKOUT, branch_head, source_commit) if source_commit is not None else branch_head
    runtime = cli.HOME / "library" / "rlinf-spatial10-code" / commit
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists():
        cli.revision(runtime, commit)
    else:
        cli.pin_worktree(cli.CHECKOUT, runtime, commit)
    runner = runtime / "weaver_run/reference_site/rlinf_spatial10_run.py"
    argv = [
        cli.PYTHON, "-I", "-B", str(runner),
        "--output", str(root),
        "--mode", mode,
        "--critic-warmup-steps", str(critic_warmup_steps),
        "--target-env-steps", str(target_env_steps),
        "--save-interval", str(save_interval),
    ]
    if native_recipe != "reference":
        argv += ["--native-recipe", native_recipe]
    if training_seed is not None:
        argv += ["--training-seed", str(training_seed)]
    if match_generated_actions:
        argv.append("--match-generated-actions")
    if speed_sweep_dir is not None:
        argv += ["--speed-sweep-dir", str(speed_sweep_dir)]
    if lr is not None:
        argv += ["--lr", str(lr)]
    if value_lr is not None:
        argv += ["--value-lr", str(value_lr)]
    if staleness_threshold is not None:
        argv += ["--staleness-threshold", str(staleness_threshold)]
    if temperature_train is not None:
        argv += ["--temperature-train", str(temperature_train)]
    if update_epoch is not None:
        argv += ["--update-epoch", str(int(update_epoch))]
    if fix_carry_chunk_reward:
        argv.append("--fix-carry-chunk-reward")
    if total_num_envs is not None:
        argv += ["--total-num-envs", str(int(total_num_envs))]
    if clip_grad is not None:
        argv += ["--clip-grad", str(clip_grad)]
    if clip_ratio_high is not None:
        argv += ["--clip-ratio-high", str(clip_ratio_high)]
    if use_fp32_master_params:
        argv.append("--use-fp32-master-params")
    if lr_scheduler is not None:
        argv += ["--lr-scheduler", lr_scheduler]
    if lr_warmup_steps is not None:
        argv += ["--lr-warmup-steps", str(int(lr_warmup_steps))]
    if recompute_logprobs:
        argv.append("--recompute-logprobs")
    if weight_syncer is not None:
        argv += ["--weight-syncer", weight_syncer]
    if grpo_p0:
        argv.append("--grpo-p0")
    if grpo_wallclock_g16:
        argv.append("--grpo-wallclock-g16")
    if final_eval_only:
        argv.append("--final-eval-only")
    if task_ids is not None:
        argv += ["--task-ids", ",".join(map(str, task_ids))]
    if system_arm is not None:
        argv += ["--system-arm", system_arm]
    if eval_batch_size > 1:
        argv += ["--eval-batch-size", str(int(eval_batch_size))]
    if source_root is not None:
        argv += ["--evaluate-from", str(source_root)]

    if mode in (PROJECTION_CHECK,*EGL_MODES):
        runner=runtime/"weaver_run/reference_site"/("rlinf_projection_probe.py"if mode==PROJECTION_CHECK else "rlinf_egl_probe.py")
        argv=[cli.PYTHON,"-I","-B",str(runner),"--mode",mode,"--output",str(root)]
    elif mode in FAIR_MODES:
        runner = runtime / "weaver_run/reference_site/spatial_fair.py"
        argv = [cli.PYTHON, "-I", "-B", str(runner), "--mode", mode, "--output", str(root)]
    elif mode == "grpo-cross-eval":
        runner = runtime / "weaver_run/reference_site/rlinf_grpo_cross_eval.py"
        argv = [cli.PYTHON, "-I", "-B", str(runner), "--output", str(root)]
    elif mode in OFFICIAL_JOBS:
        runner = runtime / "weaver_run/reference_site" / OFFICIAL_JOBS[mode]
        argv = [cli.PYTHON, "-I", "-B", str(runner), "--mode", mode, "--output", str(root),
                "--source", official_source, "--step", str(official_step)]
        if mode in SEEDED:
            argv.extend(["--training-seed",str(training_seed)])
    elif mode in OFFICIAL_MODES:
        script = "rlinf_official_train.py" if mode == OFFICIAL_TRAIN_MODE else "rlinf_official_eval.py"
        runner = runtime / "weaver_run/reference_site" / script
        argv = [cli.PYTHON, "-I", "-B", str(runner), "--mode", mode, "--output", str(root)]
    output = cli.cpu([*argv, "--check-only"], cwd=runtime,
                     timeout=1200 if mode in ("fair-short-batch", *OFFICIAL_MODES) else 300).strip().splitlines()
    cli.require(output, "RLinf Spatial-10 CPU admission returned no result")
    admission = json.loads(output[-1])
    if mode in EGL_MODES:
        stages={EGL_CHECK:[[5,1],[4,1],[4,4],[4,16]],EGL_PAIR:[[5,1],[4,1],[4,1],[5,1],[4,4],[4,16]],
                EGL_CONTROLS:[[5,1],[6,1],[7,1],[7,1],[6,1],[5,1]],
                EGL_WIDE:[[5,1],[4,1],[4,1],[5,1],[4,25],[4,32],[4,25]]}[mode]
        if mode==EGL_WIDE:
            cli.require(admission.get('cuda_stage')==6,'CUDA allowed on final stage only')
        cli.require(admission.get('mode')==mode and admission.get('diagnostic_only')is True and
                    admission.get('stages')==stages,
                    "Invalid renderer health admission")
    if mode==PROJECTION_CHECK:
        cli.require(admission.get('mode')==mode and admission.get('diagnostic_only')is True and
                    admission.get('client_caps')==[60,75,100] and admission.get('green')==[24,48,56],
                    "Invalid projection check admission")
    if mode in OFFICIAL_MODES:
        cli.require(admission.get("mode") == mode, "CPU admission selected a different official checkpoint")
    if mode in OFFICIAL_JOBS:
        if mode in SEEDED:
            cli.require(admission.get('training_seed') == training_seed, "Training seed differs from request")
        cli.require(admission.get('source_label') == official_source and admission.get('target_step') == official_step,
                    "Upstream source or outer step differs from the request")
    if task_ids is not None:
        cli.require(admission.get("task_ids") == list(task_ids) and admission.get("system_arm") == system_arm,
                    "CPU training admission does not match requested task filter or system arm")
    if commit != branch_head and admission.get("rlinf_git_commit") != rlinf_commit:
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from weaver_run.reference_site.rlinf_spatial10_run import RLINF_COMMIT; print(RLINF_COMMIT)")
        rlinf_commit = cli.cpu([cli.PYTHON, "-IB", "-c", code, str(runtime)], cwd=runtime).strip()
    cli.require(
        admission.get("valid") is True
        and admission.get("cuda_initialized") is False
        and admission.get("rlinf_git_commit") == rlinf_commit,
        "RLinf Spatial-10 CPU admission or pinned revision failed",
    )
    cli.require(cli.published(cli.CHECKOUT) == branch_head, "Published maintenance branch changed during admission")
    cli.revision(runtime, commit)
    if check_only:
        return dict(
            state="checked",
            label=label,
            mode=mode,
            output=str(root),
            git_commit=commit,
            rlinf_git_commit=rlinf_commit,
            admission=admission,
        )

    active = cli.queue_rows("select id from jobs where state in ('running','queued','blocked') order by position")
    timeout_seconds = TIMEOUT_BY_MODE[mode]
    if match_generated_actions and native_recipe == "tuned":
        timeout_seconds = (4 if target_env_steps <= 250_000 else 12) * 3600
    if source_root is not None:
        timeout_seconds = 2 * 3600
    if grpo_wallclock_g16:
        timeout_seconds = 5 * 3600
    job = dict(
        name=f"RLinf Spatial10 ({mode}) {label}",
        submission_id=sid,
        cwd=str(runtime),
        argv=argv,
        manual=False,
        timeout_seconds=timeout_seconds,
    )
    record = dict(
        profile=PROFILE,
        mode=mode,
        label=label,
        output=str(root),
        git_commit=commit,
        rlinf_git_commit=rlinf_commit,
        job=job,
        admission=admission,
        waiting_behind=[row["id"] for row in active],
    )
    if settings is not None:
        record["settings"] = settings
    if root.exists():
        cli.json_write(record_path, record)
    else:
        with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix=".rlinf-sp10-admit-") as stage:
            stage = Path(stage)
            cli.json_write(stage / record_path.name, record)
            stage.rename(root)
    item = cli.create(job, cli.QUEUE)
    receipt = receipt_for(record, item)
    cli.json_write(receipt_path, receipt)
    return receipt
