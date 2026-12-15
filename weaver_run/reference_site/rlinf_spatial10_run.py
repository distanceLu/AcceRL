"""Run RLinf Spatial-10 public traj1 probes, speed sweeps, and 1M async training under the 4-GPU lease."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.reference_site.legacy_baseline import GPUS as GPU_UUIDS
from weaver_run.reference_site import rlinf_task0_run as base_run
from weaver_run.reference_site.rlinf_spatial_modes import (
    GRPO_MODE, MODES, TRAINING_MODES, exact_checkpoint, reference_arm, reference_checkpoints, select_action_milestones,
)

RLINF_COMMIT = base_run.RLINF_COMMIT
BASE = base_run.BASE
SOURCE = base_run.SOURCE
VENV = base_run.VENV
TASK0_ACTOR = base_run.ACTOR
CONFIG = base_run.CONFIG
PUBLIC_MODEL = Path("/mnt/data/lcx1/dong/WEAVER/library/models/Openvla-oft-SFT-libero-spatial-traj1")
PUBLIC_CONFIG_NAME = "spatial10_public_traj1_async_colocated"
TASK0_CONFIG_NAME = "spatial_task0_async_colocated"
WEAVER_PYTHON = Path("/mnt/data/lcx3/envs/merged-env/bin/python")
STAGE1C_ROOT = Path("/mnt/data/lcx1/dong/WEAVER/experiments/261203_sp10_ab_p0_probe")
MUJOCO_337 = VENV / "lib/python3.11/site-packages/mujoco"
TB_SPATIAL_DIR = Path("/mnt/data/lcx1/dong/AcceRL-scheduler/runs/Libero/libero_spatial")

SPEED_SWEEP_ARMS = [
    {
        "name": "arm_a_gb304_m2_gc1",
        "total_num_envs": 16,
        "max_steps_per_rollout_epoch": 152,
        "global_batch_size": 304,
        "micro_batch_size": 2,
        "gradient_checkpointing": True,
    },
    {
        "name": "arm_b_gb304_m4_gc0",
        "total_num_envs": 16,
        "max_steps_per_rollout_epoch": 152,
        "global_batch_size": 304,
        "micro_batch_size": 4,
        "gradient_checkpointing": False,
    },
    {
        "name": "arm_c_gb320_m16_gc0",
        "total_num_envs": 16,
        "max_steps_per_rollout_epoch": 160,
        "global_batch_size": 320,
        "micro_batch_size": 16,
        "gradient_checkpointing": False,
        "fallback": {
            "name": "arm_c_fallback_gb320_m8_gc0",
            "total_num_envs": 16,
            "max_steps_per_rollout_epoch": 160,
            "global_batch_size": 320,
            "micro_batch_size": 8,
            "gradient_checkpointing": False,
        },
    },
    {
        "name": "arm_d_gb640_m32_gc0",
        "total_num_envs": 32,
        "max_steps_per_rollout_epoch": 160,
        "global_batch_size": 640,
        "micro_batch_size": 32,
        "gradient_checkpointing": False,
        "fallback": {
            "name": "arm_d_fallback_gb640_m16_gc0",
            "total_num_envs": 32,
            "max_steps_per_rollout_epoch": 160,
            "global_batch_size": 640,
            "micro_batch_size": 16,
            "gradient_checkpointing": False,
        },
    },
]

DEFAULT_FALLBACK_ARM = {
    "name": "arm_c_gb320_m16_gc0",
    "total_num_envs": 16,
    "max_steps_per_rollout_epoch": 160,
    "global_batch_size": 320,
    "micro_batch_size": 16,
    "gradient_checkpointing": False,
}


def training_config(mode):
    return "spatial3_public_traj1_sync_grpo" if mode == GRPO_MODE else PUBLIC_CONFIG_NAME


def verify_system_mode(system_arm, mode, task_ids, native_recipe):
    from weaver_run.reference_site.rlinf_system_arms import SYSTEM_ARMS
    expected = {
        "partial": "async224carry",
        "partial_mps": "async224carry",
        "partial_bidir": "async224carry",
        "sync": "sync224full",
    }.get(system_arm, "async224full")
    if mode == GRPO_MODE:
        expected = GRPO_MODE if system_arm == "sync" else "sync only"
    if system_arm not in SYSTEM_ARMS or mode != expected or not task_ids or native_recipe != "tuned":
        raise ValueError(f"System arm {system_arm!r} requires three tasks, tuned geometry, mode {expected}")


def dispatcher_start_ns(label, database=None):
    from contextlib import closing
    import sqlite3
    from weaver_run.reference_site.spatial_fair import QUEUE_DB

    database = database or QUEUE_DB
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT started_ns FROM jobs WHERE submission_id=? AND state='running'",
                         ("weaver-rlinf-sp10-" + label,)).fetchone()
    if not row or not row[0]:
        raise ValueError(f"No active four-GPU reservation start time for {label}")
    return int(row[0])


def training_arm(mode, native_recipe, training_seed, system_arm, *, total_num_envs=None, grpo_wallclock_g16=False):
    arm = reference_arm(mode, native_recipe=native_recipe, training_seed=training_seed)
    if grpo_wallclock_g16 and mode != GRPO_MODE:
        raise ValueError("The 16-group wall-clock experiment requires synchronous GRPO")
    if mode == GRPO_MODE:
        if system_arm != "sync" or native_recipe != "tuned" or total_num_envs not in (None, 32):
            raise ValueError("Three-task GRPO requires synchronous 4-rank training with 32 envs and groups of 8")
        if grpo_wallclock_g16:
            arm.update(rollout_epoch=4, global_batch_size=2048)
        return arm
    if system_arm is not None:
        # All matrix arms see the same per-update action slots, global and micro batch.
        arm["micro_batch_size"] = 16
    if total_num_envs is not None:
        if type(total_num_envs) is not int or total_num_envs <= 0 or total_num_envs % 4 != 0:
            raise ValueError(f"total_num_envs must be a positive multiple of 4, got {total_num_envs}")
        stages = int(arm.get("pipeline_stage_num", 1))
        if total_num_envs % (4 * stages) != 0:
            raise ValueError(f"total_num_envs={total_num_envs} must be divisible by 4 * pipeline_stage_num ({4 * stages})")
        arm["total_num_envs"] = total_num_envs
        arm["global_batch_size"] = total_num_envs * (int(arm["max_steps_per_rollout_epoch"]) // 8)
        actor_ranks = 2 if system_arm == "separated" else 4
        if (arm["global_batch_size"] // actor_ranks) % int(arm["micro_batch_size"]) != 0:
            raise ValueError(
                f"Scaled global_batch_size={arm['global_batch_size']} per {actor_ranks} ranks is not divisible by "
                f"micro_batch_size={arm['micro_batch_size']}"
            )
    return arm


def arm_hydra_overrides(arm, *, max_steps, save_interval, critic_warmup_steps, lr=None, value_lr=None,
                        staleness_threshold=None, temperature_train=None, update_epoch=None, task_ids=None,
                        system_arm=None, clip_grad=None, clip_ratio_high=None, use_fp32_master_params=False,
                        lr_scheduler=None, lr_warmup_steps=None, recompute_logprobs=False, weight_syncer=None):
    overrides = [
        f"runner.max_steps={int(max_steps)}",
        f"runner.save_interval={int(save_interval)}",
        f"env.train.total_num_envs={int(arm['total_num_envs'])}",
        f"env.train.max_steps_per_rollout_epoch={int(arm['max_steps_per_rollout_epoch'])}",
        f"actor.global_batch_size={int(arm['global_batch_size'])}",
        f"actor.micro_batch_size={int(arm['micro_batch_size'])}",
        f"actor.fsdp_config.gradient_checkpointing={'true' if arm['gradient_checkpointing'] else 'false'}",
        f"actor.optim.critic_warmup_steps={int(critic_warmup_steps)}",
    ]
    if "rollout_epoch" in arm:
        overrides.append(f"env.train.rollout_epoch={arm['rollout_epoch']}")
    if arm["name"] in TRAINING_MODES:
        overrides.extend([
            "env.train.auto_reset=" + str(arm["auto_reset"]).lower(),
            "env.train.ignore_terminations=false",
            "algorithm.loss_type=" + arm["loss_type"],
        ])
        if "pipeline_stage_num" in arm:
            pipeline = arm["pipeline_stage_num"]
            overrides.append(f"rollout.pipeline_stage_num={pipeline}")
            if arm["name"].startswith("async"):
                overrides.append(f"+algorithm.rollout_store_size_per_rank={pipeline}")
        if "training_seed" in arm:
            seed = arm["training_seed"]
            overrides.extend([f"actor.seed={seed}", f"env.train.seed={seed}"])
    if lr is not None:
        overrides.append(f"actor.optim.lr={lr}")
    if value_lr is not None:
        overrides.append(f"actor.optim.value_lr={value_lr}")
    if staleness_threshold is not None:
        overrides.append(f"algorithm.staleness_threshold={int(staleness_threshold)}")
    if temperature_train is not None:
        if temperature_train <= 0:
            raise ValueError(f"temperature_train must be positive, got {temperature_train}")
        overrides.append(f"rollout.sampling_params.temperature_train={temperature_train}")
    if update_epoch is not None:
        if int(update_epoch) < 1:
            raise ValueError(f"update_epoch must be >= 1, got {update_epoch}")
        overrides.append(f"algorithm.update_epoch={int(update_epoch)}")
    if clip_grad is not None:
        if clip_grad <= 0:
            raise ValueError(f"clip_grad must be positive, got {clip_grad}")
        overrides.append(f"actor.optim.clip_grad={clip_grad}")
    if clip_ratio_high is not None:
        if clip_ratio_high <= 0:
            raise ValueError(f"clip_ratio_high must be positive, got {clip_ratio_high}")
        overrides.append(f"algorithm.clip_ratio_high={clip_ratio_high}")
    if use_fp32_master_params:
        overrides.extend([
            "++actor.optim.use_fp32_master_params=true",
            "actor.fsdp_config.strategy=fsdp",
            "actor.fsdp_config.sharding_strategy=no_shard",
        ])
    effective_scheduler = lr_scheduler if lr_scheduler is not None else ("constant" if lr_warmup_steps is not None else None)
    if effective_scheduler is not None:
        if effective_scheduler not in ("constant", "cosine", "openpi_cosine"):
            raise ValueError(f"Unsupported lr_scheduler: {effective_scheduler!r}")
        overrides.append(f"++actor.optim.lr_scheduler={effective_scheduler}")
        if effective_scheduler in ("cosine", "openpi_cosine"):
            overrides.append(f"++actor.optim.total_training_steps={int(max_steps)}")
    if lr_warmup_steps is not None:
        if int(lr_warmup_steps) < 0:
            raise ValueError(f"lr_warmup_steps must be nonnegative, got {lr_warmup_steps}")
        overrides.append(f"++actor.optim.lr_warmup_steps={int(lr_warmup_steps)}")
    if recompute_logprobs:
        if arm["name"] != "sync224full":
            raise ValueError("--recompute-logprobs requires mode sync224full")
        overrides.append("++algorithm.recompute_logprobs=true")
    if weight_syncer is not None:
        if weight_syncer not in ("patch", "bucket"):
            raise ValueError(f"Unsupported weight_syncer: {weight_syncer!r}")
        if weight_syncer == "bucket":
            overrides.extend([
                "weight_syncer.type=bucket",
                "+weight_syncer.bucket.bucket_size=536870912",
                "+weight_syncer.bucket.bucket_dtype=null",
                "+weight_syncer.bucket.is_agent=false",
                "+weight_syncer.bucket.load_instant=true",
            ])
    if task_ids is not None:
        overrides.append("++env.train.task_id_filter=[" + ",".join(map(str, task_ids)) + "]")
    if system_arm is not None:
        from weaver_run.reference_site.rlinf_system_arms import system_hydra_overrides
        overrides.extend(system_hydra_overrides(system_arm))
    return overrides


def compute_training_schedule(arm, *, target_env_steps=1_000_000, save_interval=50,
                              match_generated_actions=False):
    slots_per_step = int(arm["total_num_envs"]) * int(arm["max_steps_per_rollout_epoch"]) * arm.get("rollout_epoch", 1)
    if slots_per_step <= 0:
        raise ValueError(f"Invalid slots_per_step for arm: {arm}")
    if match_generated_actions and (target_env_steps < 4 or save_interval != 1):
        raise ValueError("Action matching requires at least four actions and a native callback each update")
    if arm.get("rollout_epoch") == 4 and arm["name"] == GRPO_MODE:
        if not match_generated_actions:
            raise ValueError("Wall-clock GRPO requires per-update action receipts")
        from weaver_run.reference_site.rlinf_counters.matched import WALLCLOCK_MINUTES
        return dict(slots_per_step=slots_per_step, max_steps=120, save_interval=1,
                    nominal_env_steps=120 * slots_per_step, max_steps_is_safety_cap=True,
                    wallclock_minutes=list(WALLCLOCK_MINUTES))
    # Fixed-horizon GRPO pads 512 slots per trajectory even when a policy finishes early.
    safety_factor = 8 if arm.get("name") == GRPO_MODE else 2
    raw_steps = (math.ceil(safety_factor * target_env_steps / slots_per_step) if match_generated_actions
                 else max(1, round(target_env_steps / slots_per_step)))
    interval = max(1, min(int(save_interval), raw_steps))
    # Round max_steps to an exact multiple of save_interval so RLinf always checkpoints the final step.
    max_steps = max(interval, int(math.ceil(raw_steps / interval) * interval))
    return {
        "slots_per_step": slots_per_step,
        "max_steps": max_steps,
        "save_interval": interval,
        "nominal_env_steps": max_steps * slots_per_step,
        **({"generated_action_target": target_env_steps, "max_steps_is_safety_cap": True}
           if match_generated_actions else {}),
    }


def select_best_arm(arm_reports):
    valid = [
        r for r in arm_reports
        if r.get("ok") and r.get("steady_nominal_env_steps_per_sec", 0.0) > 0.0 and r.get("grad_norm_finite", True)
    ]
    if not valid:
        return None
    return max(valid, key=lambda r: float(r["steady_nominal_env_steps_per_sec"]))


def resolve_arm_from_sweep(speed_sweep_dir):
    if speed_sweep_dir is not None:
        summary_path = Path(speed_sweep_dir) / "speed_sweep_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_bytes())
            winner = summary.get("winner")
            if isinstance(winner, dict) and all(
                k in winner for k in ("total_num_envs", "max_steps_per_rollout_epoch", "global_batch_size", "micro_batch_size", "gradient_checkpointing")
            ):
                return dict(winner), f"sweep:{summary_path}"
    return dict(DEFAULT_FALLBACK_ARM), "default_fallback"


def environment_for(root, gpu, *, model_dir=PUBLIC_MODEL, lora_dir=None, output_dir=None):
    env = base_run.environment(root, gpu)
    env["RLINF_SPATIAL_MODEL_DIR"] = str(model_dir)
    if lora_dir is not None:
        env["RLINF_SPATIAL_LORA_DIR"] = str(lora_dir)
    else:
        env.pop("RLINF_SPATIAL_LORA_DIR", None)
    env["RLINF_SPATIAL_OUTPUT_DIR"] = str(output_dir or root)
    return env


class GpuTelemetryRecorder:
    """Sample the four leased GPUs and integrate power over valid adjacent observations."""

    def __init__(self, path: Path, interval: float = 1.0):
        self.path = path
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.peaks_mib = {}
        self.util_sum = {}
        self.samples = 0
        self.energy_j = 0.
        self.energy_coverage_s = 0.

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        fields = "index,utilization.gpu,memory.used,power.draw"
        include_clock = True
        previous = None
        with self.path.open("a", encoding="utf-8", buffering=1) as fh:
            while not self._stop.is_set():
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=" + fields + (",clocks.sm" if include_clock else ""),
                            "--format=csv,noheader,nounits",
                            "-i", "4,5,6,7",
                        ],
                        text=True,
                        timeout=5,
                    )
                    row = {"ts": round(time.time(), 2), "gpus": {}}
                    for line in out.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 4:
                            idx = parts[0]
                            util = float(parts[1])
                            mem = float(parts[2])
                            try:
                                pwr = float(parts[3])
                            except ValueError:
                                pwr = None
                            try:
                                sm_clock = float(parts[4])
                            except (IndexError, ValueError):
                                sm_clock = None
                            row["gpus"][idx] = {"util": util, "mem_mib": mem, "power_w": pwr,
                                                "sm_clock_mhz": sm_clock}
                            self.peaks_mib[idx] = max(self.peaks_mib.get(idx, 0.0), mem)
                            self.util_sum[idx] = self.util_sum.get(idx, 0.0) + util
                    self.samples += 1
                    fh.write(json.dumps(row) + "\n")
                    powers = [r["power_w"] for r in row["gpus"].values()]
                    if (set(row["gpus"]) == {"4", "5", "6", "7"}
                            and all(p is not None and math.isfinite(p) and p >= 0 for p in powers)):
                        total = sum(powers)
                        if previous is not None:
                            elapsed = row["ts"] - previous[0]
                            if 0 < elapsed <= self.interval + 5:
                                self.energy_j += elapsed * (previous[1] + total) / 2
                                self.energy_coverage_s += elapsed
                        previous = (row["ts"], total)
                    else:
                        previous = None
                except subprocess.CalledProcessError:
                    # Drivers that reject the optional clock field still report power and memory.
                    include_clock = False
                    previous = None
                except Exception:
                    previous = None
                self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        mean_util = {
            k: round(v / self.samples, 2) for k, v in self.util_sum.items()
        } if self.samples else {}
        return {
            "samples": self.samples,
            "peak_mem_mib": {k: round(v, 1) for k, v in sorted(self.peaks_mib.items())},
            "mean_gpu_util_pct": dict(sorted(mean_util.items())),
            "measured_energy_j": round(self.energy_j, 2) if self.energy_coverage_s else None,
            "energy_coverage_s": round(self.energy_coverage_s, 2),
        }


def merge_eval_shards(shard_paths, modes):
    rows = []
    identities = []
    load_audits = []
    for sp in shard_paths:
        data = json.loads(Path(sp).read_bytes())
        if not data.get("complete"):
            raise ValueError(f"Incomplete evaluation shard: {sp}")
        rows.extend(data["rows"])
        identities.append(data.get("identity"))
        if "load_audit" in data:
            load_audits.append(data["load_audit"])
    rows.sort(key=lambda r: (int(r.get("task_id", 0)), int(r["initial_state_id"]), r["mode"]))
    by_mode = {}
    per_task = {}
    for mode in modes:
        mrows = [r for r in rows if r["mode"] == mode]
        succ = sum(1 for r in mrows if r["success"])
        by_mode[mode] = {
            "successes": succ,
            "episodes": len(mrows),
            "success_rate": round(succ / len(mrows), 6) if mrows else 0.0,
        }
    for tid in sorted({int(r.get("task_id", 0)) for r in rows}):
        tentry = {}
        for mode in modes:
            trows = [r for r in rows if r["mode"] == mode and int(r.get("task_id", 0)) == tid]
            succ = sum(1 for r in trows if r["success"])
            tentry[mode] = {
                "successes": succ,
                "episodes": len(trows),
                "success_rate": round(succ / len(trows), 6) if trows else 0.0,
            }
        per_task[str(tid)] = tentry
    profiles = [(identity or {}).get("eval_backend") for identity in identities]
    if any(x != profiles[0] for x in profiles):
        raise ValueError("Evaluation shard attention profiles disagree")
    return {
        **({"eval_backend": profiles[0]} if profiles and profiles[0] else {}),
        "complete": True,
        "total_episodes": len(rows),
        "by_mode": by_mode,
        "per_task": per_task,
        "load_audits": load_audits,
        "shard_count": len(shard_paths),
        "rows": rows,
    }


def summarize_paired_ab(path_a, path_b):
    a = json.loads(Path(path_a).read_bytes())
    b = json.loads(Path(path_b).read_bytes())
    map_a = {(int(r.get("task_id", 0)), int(r["initial_state_id"]), r["mode"]): r for r in a["rows"]}
    map_b = {(int(r.get("task_id", 0)), int(r["initial_state_id"]), r["mode"]): r for r in b["rows"]}
    keys = sorted(set(map_a) & set(map_b))
    recovered, regressed, both_ok, both_fail = [], [], [], []
    for k in keys:
        sa, sb = bool(map_a[k]["success"]), bool(map_b[k]["success"])
        sid = k[1]
        if not sa and sb:
            recovered.append(sid)
        elif sa and not sb:
            regressed.append(sid)
        elif sa and sb:
            both_ok.append(sid)
        else:
            both_fail.append(sid)
    return {
        "paired_episodes": len(keys),
        "a_rlinf_native_successes": sum(bool(map_a[k]["success"]) for k in keys),
        "b_weaver_preprocess_successes": sum(bool(map_b[k]["success"]) for k in keys),
        "delta_b_minus_a": len(recovered) - len(regressed),
        "recovered_initial_states": recovered,
        "regressed_initial_states": regressed,
        "both_success_count": len(both_ok),
        "both_fail_count": len(both_fail),
    }


def cpu_admission(mode, *, lr=None, value_lr=None, critic_warmup_steps=10, staleness_threshold=None,
                  target_env_steps=1_000_000, save_interval=50, native_recipe="reference",
                  training_seed=None, match_generated_actions=False,
                  temperature_train=None, update_epoch=None, fix_carry_chunk_reward=False, task_ids=None, system_arm=None,
                  total_num_envs=None, clip_grad=None, clip_ratio_high=None, use_fp32_master_params=False,
                  lr_scheduler=None, lr_warmup_steps=None, recompute_logprobs=False, weight_syncer=None,
                  grpo_wallclock_g16=False):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from ray._private.services import get_node_ip_address
    from libero.libero.benchmark import get_benchmark_dict
    from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor
    from rlinf.workers.rollout.hf.async_huggingface_worker import AsyncMultiStepRolloutWorker

    ray_address = get_node_ip_address()
    base_run.verify_private_ray_address(ray_address)
    rev = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    if rev != RLINF_COMMIT or dirty:
        raise ValueError(f"Upstream RLinf checkout differs from {RLINF_COMMIT}")
    if not PUBLIC_MODEL.is_dir() or not (PUBLIC_MODEL / "dataset_statistics.json").is_file():
        raise FileNotFoundError(f"Missing public Spatial traj1 model: {PUBLIC_MODEL}")

    paired_engine = None
    if mode == "rlinf-suite-p0-mj337":
        from weaver_run.reference_site.weaver_spatial_p0_eval import engine_identity
        paired_engine = engine_identity(MUJOCO_337)
        _stage1c_reference(all_cases=True)

    checked_arms = []
    arms_to_check = SPEED_SWEEP_ARMS if mode == "speed-sweep" else [DEFAULT_FALLBACK_ARM]
    if mode in TRAINING_MODES:
        import mujoco
        if mujoco.__version__ != "3.3.7":
            raise ValueError(f"Expected MuJoCo 3.3.7, found {mujoco.__version__}")
        arms_to_check = [training_arm(mode, native_recipe, training_seed, system_arm, total_num_envs=total_num_envs,
                                      grpo_wallclock_g16=grpo_wallclock_g16)]
    shape = {"actor": 4, "env": 4, "rollout": 4}
    placement = {"actor,env,rollout" if mode == GRPO_MODE else "env,rollout,actor": "0-3"}
    if system_arm is not None:
        from weaver_run.reference_site.rlinf_system_arms import system_shape
        verify_system_mode(system_arm, mode, task_ids, native_recipe)
        shape = system_shape(system_arm)
        if system_arm == "separated":
            placement = {"actor": "0-1", "rollout": "2-3", "env": "2-3"}
    for arm in arms_to_check:
        candidates = [arm] + ([arm["fallback"]] if "fallback" in arm else [])
        for cand in candidates:
            sched = compute_training_schedule(cand, target_env_steps=target_env_steps, save_interval=save_interval,
                                              match_generated_actions=match_generated_actions)
            overrides = arm_hydra_overrides(
                cand,
                max_steps=10 if mode == "speed-sweep" else sched["max_steps"],
                save_interval=-1 if mode == "speed-sweep" else sched["save_interval"],
                critic_warmup_steps=1 if mode == "speed-sweep" else critic_warmup_steps,
                lr=lr,
                value_lr=value_lr,
                staleness_threshold=staleness_threshold,
                temperature_train=temperature_train,
                update_epoch=update_epoch,
                task_ids=task_ids, system_arm=system_arm,
                clip_grad=clip_grad, clip_ratio_high=clip_ratio_high,
                use_fp32_master_params=use_fp32_master_params,
                lr_scheduler=lr_scheduler, lr_warmup_steps=lr_warmup_steps,
                recompute_logprobs=recompute_logprobs, weight_syncer=weight_syncer,
            )
            with initialize_config_dir(version_base="1.1", config_dir=str(CONFIG)):
                cfg = compose(config_name=training_config(mode), overrides=overrides)
                OmegaConf.resolve(cfg)
            rows_per_rank = int(cfg.actor.global_batch_size) // shape["actor"]
            if (
                int(cfg.actor.global_batch_size) % shape["actor"] != 0
                or rows_per_rank % int(cfg.actor.micro_batch_size) != 0
                or int(cfg.actor.model.num_images_in_input) != 1
                or bool(cfg.actor.model.use_proprio)
                or dict(cfg.cluster.component_placement) != placement
                or (task_ids is not None and tuple(cfg.env.train.task_id_filter) != tuple(task_ids))
                or cfg.actor.enable_offload or cfg.rollout.enable_offload or cfg.env.enable_offload
                or torch.cuda.is_initialized()
            ):
                raise ValueError(f"Invalid RLinf Spatial-10 config for {cand['name']}")
            checked_arms.append(cand["name"])
            if mode in TRAINING_MODES:
                if (cfg.algorithm.loss_type != cand["loss_type"]
                    or cfg.env.train.auto_reset != cand["auto_reset"] or cfg.env.train.ignore_terminations
                    or cfg.env.train.max_episode_steps != (512 if mode == GRPO_MODE else 220) or cfg.env.train.num_steps_wait != 10
                    or int(cfg.actor.model.num_action_chunks) != 8 or cfg.actor.seed != cand.get("training_seed", 1234)
                    or cfg.env.train.seed != cand.get("training_seed", 0)
                    or not (SOURCE / "examples/embodiment" / cand["entry"]).is_file()):
                    raise ValueError(f"Native training settings differ from the admitted mode {mode}")
                if mode == GRPO_MODE:
                    if (not cfg.env.train.use_fixed_reset_state_ids or cfg.env.train.specific_reset_id is not None
                        or cfg.algorithm.adv_type != "grpo" or cfg.algorithm.group_size != 8
                        or cfg.env.train.group_size != 8 or cfg.env.train.total_num_envs != 32
                        or cfg.env.train.rollout_epoch != cand.get("rollout_epoch", 1) or cfg.env.train.reset_gripper_open
                        or cfg.actor.global_batch_size != cand["global_batch_size"]
                        or cfg.actor.model.add_value_head or cfg.actor.model.is_lora
                        or not cfg.algorithm.filter_rewards or cfg.actor.optim.critic_warmup_steps != 0
                        or not match_generated_actions or not task_ids or system_arm != "sync"):
                        raise ValueError("Synchronous GRPO requires whole same-initial-state groups and an actor-only model")


                if match_generated_actions:
                    from weaver_run.reference_site.rlinf_counters.matched import verify_native_hooks
                    verify_native_hooks(mode, training_seed, system_arm=system_arm)
                if fix_carry_chunk_reward:
                    if mode != "async224carry":
                        raise ValueError("--fix-carry-chunk-reward requires mode async224carry")
                    from weaver_run.reference_site.rlinf_counters.counts import fix_carry_chunk_rewards
                    probe_r = torch.tensor([[0.0, 1.0, -1.0, 0.0]])
                    probe_m = torch.tensor([[True, True, False, False]])
                    probe_d = torch.tensor([True])
                    fixed_probe = fix_carry_chunk_rewards(probe_r, probe_m, probe_d)
                    if not torch.equal(fixed_probe, torch.tensor([[0.0, 0.0, 0.0, 1.0]])):
                        raise ValueError("Carry chunk reward fix self-check failed")
                if temperature_train is not None and float(cfg.rollout.sampling_params.temperature_train) != float(temperature_train):
                    raise ValueError("temperature_train override did not resolve")
                if update_epoch is not None and int(cfg.algorithm.update_epoch) != int(update_epoch):
                    raise ValueError("update_epoch override did not resolve")
                if clip_grad is not None and float(cfg.actor.optim.clip_grad) != float(clip_grad):
                    raise ValueError("clip_grad override did not resolve")
                if clip_ratio_high is not None and float(cfg.algorithm.clip_ratio_high) != float(clip_ratio_high):
                    raise ValueError("clip_ratio_high override did not resolve")
                if use_fp32_master_params:
                    if not bool(cfg.actor.optim.get("use_fp32_master_params", False)):
                        raise ValueError("use_fp32_master_params override did not resolve")
                    if (str(cfg.actor.fsdp_config.get("strategy", "")).lower() != "fsdp"
                            or str(cfg.actor.fsdp_config.get("sharding_strategy", "")).lower() != "no_shard"):
                        raise ValueError("use_fp32_master_params requires FSDP1 with strategy=fsdp and sharding_strategy=no_shard")
                from rlinf.config import validate_fsdp_cfg
                validate_fsdp_cfg(OmegaConf.create(OmegaConf.to_container(cfg.actor, resolve=True)))
                if lr_scheduler is not None and cfg.actor.optim.get("lr_scheduler") != lr_scheduler:
                    raise ValueError("lr_scheduler override did not resolve")
                if lr_warmup_steps is not None and (
                    int(cfg.actor.optim.get("lr_warmup_steps", -1)) != int(lr_warmup_steps)
                    or cfg.actor.optim.get("lr_scheduler") not in ("constant", "cosine", "openpi_cosine")
                ):
                    raise ValueError("lr_warmup_steps override did not resolve")
                if recompute_logprobs and not bool(cfg.algorithm.get("recompute_logprobs", False)):
                    raise ValueError("recompute_logprobs override did not resolve")
                if weight_syncer is not None:
                    from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer, PatchWeightSyncer, WeightSyncer
                    syncer_cfg = OmegaConf.create(OmegaConf.to_container(cfg.weight_syncer, resolve=True))
                    if weight_syncer == "bucket" and OmegaConf.select(syncer_cfg, "bucket.bucket_device") is None:
                        # CPU-only admission has CUDA_VISIBLE_DEVICES="", where Worker.torch_device_type is None.
                        syncer_cfg.bucket.bucket_device = "cpu"
                    syncer = WeightSyncer.create(syncer_cfg)
                    expected_cls = BucketWeightSyncer if weight_syncer == "bucket" else PatchWeightSyncer
                    if not isinstance(syncer, expected_cls):
                        raise ValueError(f"weight_syncer={weight_syncer!r} resolved to {type(syncer).__name__}")
                if native_recipe == "tuned":
                    from rlinf.data.schema.embodied_trajectory import RolloutGeometry
                    from rlinf.envs.layout import EnvLayout
                    stages = int(cfg.rollout.pipeline_stage_num)
                    layout = EnvLayout(cfg.env.train, shape["env"], "env.train")
                    geometry = RolloutGeometry(layout, stages, 8, shape["actor"])
                    if mode == GRPO_MODE:
                        from rlinf.config import validate_env_training_cfg
                        validate_env_training_cfg(cfg, layout, stage_num=stages, actor_world_size=shape["actor"])
                    if (int(cfg.runner.max_epochs) < int(cfg.runner.max_steps)
                        or int(cfg.runner.save_interval) != sched["save_interval"]
                        or stages != cand["pipeline_stage_num"] or cfg.actor.micro_batch_size != cand["micro_batch_size"]
                        or (mode.startswith("async") and cfg.algorithm.rollout_store_size_per_rank != geometry.shards_per_actor())):
                        raise ValueError("Tuned Spatial runner geometry differs from its short-test winner")
    if mode == "probe-ab-p0":
        with initialize_config_dir(version_base="1.1", config_dir=str(CONFIG)):
            t0_cfg = compose(config_name=TASK0_CONFIG_NAME)
            OmegaConf.resolve(t0_cfg)
        if list(t0_cfg.env.train.task_id_filter) != [0]:
            raise ValueError("Task 0 config filter drifted")
        if not WEAVER_PYTHON.is_file():
            raise FileNotFoundError(f"Missing WEAVER python: {WEAVER_PYTHON}")
        for helper in ("rlinf_spatial_eval.py", "weaver_spatial_p0_eval.py"):
            if not Path(__file__).with_name(helper).is_file():
                raise FileNotFoundError(f"Missing evaluator helper: {helper}")
        if not (TASK0_ACTOR / "model").is_dir() or not (TASK0_ACTOR / "lora/adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Missing exported Task 0 actor assets under {TASK0_ACTOR}")

    suite = get_benchmark_dict()["libero_spatial"]()
    if suite.n_tasks != 10 or any(len(suite.get_task_init_states(i)) != 50 for i in range(10)):
        raise ValueError("Unexpected LIBERO-Spatial 10-task initial-state pool")
    return {
        "valid": True,
        "mode": mode,
        "rlinf_git_commit": rev,
        "cuda_initialized": False,
        "ray_node_address": ray_address,
        "public_model": str(PUBLIC_MODEL),
        "checked_arms": checked_arms,
        **({"entry": cand["entry"], "resolved_overrides": overrides,
            "mujoco_version": mujoco.__version__, "schedule": sched} if mode in TRAINING_MODES else {}),
        **({"engine": paired_engine, "episodes": 100 * len(task_ids) if task_ids else 1000,
            "preprocess": "weaver"} if paired_engine else {}),
        "physical_gpu_uuids": list(GPU_UUIDS),
        **({"task_ids": list(task_ids), "system_arm": system_arm, "component_placement": placement,
            "world_sizes": shape} if task_ids is not None else {}),
    }


def _verify_inside_gpus(root):
    import torch
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    base_run.check_card_order(inventory)
    if torch.cuda.device_count() != len(GPU_UUIDS):
        raise ValueError("CUDA does not see the four reserved devices")
    torch_uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in range(4)]
    if [x.lower().removeprefix("gpu-") for x in torch_uuids] != [
        x.lower().removeprefix("gpu-") for x in GPU_UUIDS
    ]:
        raise ValueError(f"CUDA and NVML disagree on leased device order: {torch_uuids}")
    base_run.write_result(root / "gpu_binding.json", {"inventory": inventory.splitlines(), "cuda_uuids": torch_uuids})


def _run_sharded_rlinf_eval(root, tag, *, config_name, all_spatial_tasks, preprocess, modes, weights=None,
                            policy_step=0, eval_batch_size=1, task_ids=None):
    evaluator = Path(__file__).with_name("rlinf_spatial_eval.py")
    num_shards = 4 if all_spatial_tasks else 1

    def run_shard(shard_idx):
        gpu_uuid = GPU_UUIDS[shard_idx]
        out_path = root / f"{tag}_shard{shard_idx}.json"
        cmd = [
            str(VENV / "bin/python"), "-Bu", str(evaluator),
            "--weaver-root", str(REPO),
            "--config-dir", str(CONFIG),
            "--config-name", config_name,
            "--preprocess", preprocess,
            "--num-shards", str(num_shards),
            "--shard-index", str(shard_idx),
            "--policy-step", str(policy_step),
            "--output", str(out_path),
            "--modes", *modes,
        ]
        if eval_batch_size > 1:
            cmd += ["--eval-batch-size", str(int(eval_batch_size))]
        if task_ids is not None:
            cmd += ["--task-ids", ",".join(map(str, task_ids))]
        if all_spatial_tasks:
            cmd.append("--all-spatial-tasks")
        if task_ids is not None or tag == "paired_public_rlinf" or (weights is not None and preprocess == "weaver" and all_spatial_tasks):
            cmd += ["--mujoco-337-package", str(MUJOCO_337)]
            if task_ids is not None or list(modes) == ["greedy", "stochastic"]:
                cmd += ["--paired-stage1c-shard", str(STAGE1C_ROOT / f"public_p0_weaver_shard{shard_idx}.json")]
        if weights is not None:
            cmd.extend(["--weights", str(weights)])
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu_uuid,
            ACCERL_EXPERIMENT_ROOT=str(root),
            ACCERL_EVAL_RENDER_BACKEND="egl",
        )
        subprocess.run(cmd, env=env, check=True)
        return out_path

    with ThreadPoolExecutor(max_workers=num_shards) as pool:
        shard_paths = list(pool.map(run_shard, range(num_shards)))
    merged = merge_eval_shards(shard_paths, modes)
    if task_ids is not None:
        expected = {(tid, state, m) for tid in task_ids for state in range(50) for m in modes}
        actual = {(r["task_id"], r["initial_state_id"], r["mode"]) for r in merged["rows"]}
        if expected != actual or len(merged["rows"]) != len(expected):
            raise ValueError("Frozen evaluation did not cover every selected task/initial state/mode exactly once")
        merged["task_ids"] = list(task_ids)
    summary_only = {k: v for k, v in merged.items() if k != "rows"}
    base_run.write_result(root / f"{tag}_full.json", merged)
    base_run.write_result(root / f"{tag}_summary.json", summary_only)
    return summary_only


def _run_task0_ab_inside(root):
    evaluator = Path(__file__).with_name("rlinf_spatial_eval.py")

    def run_one(preprocess, gpu_uuid):
        out_path = root / f"task0_p0_greedy_{preprocess}.json"
        cmd = [
            str(VENV / "bin/python"), "-Bu", str(evaluator),
            "--weaver-root", str(REPO),
            "--config-dir", str(CONFIG),
            "--config-name", TASK0_CONFIG_NAME,
            "--preprocess", preprocess,
            "--num-shards", "1",
            "--shard-index", "0",
            "--policy-step", "0",
            "--output", str(out_path),
            "--modes", "greedy",
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu_uuid,
            ACCERL_EXPERIMENT_ROOT=str(root),
            ACCERL_EVAL_RENDER_BACKEND="egl",
        )
        subprocess.run(cmd, env=env, check=True)
        return out_path

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(run_one, "rlinf", GPU_UUIDS[0])
        f_b = pool.submit(run_one, "weaver", GPU_UUIDS[1])
        path_a, path_b = f_a.result(), f_b.result()
    paired = summarize_paired_ab(path_a, path_b)
    base_run.write_result(root / "task0_preprocess_ab_summary.json", paired)


def _stage1c_reference(*, all_cases=False):
    from weaver_run.reference_site.weaver_spatial_p0_eval import read_stage1c_reference
    grouped = {}
    for index,gpu in enumerate(GPU_UUIDS):
        path = STAGE1C_ROOT / f"public_p0_weaver_shard{index}.json"
        rows = read_stage1c_reference(path, gpu, index, PUBLIC_MODEL, all_cases=all_cases)
        if rows:
            grouped[index] = rows
    ids = [(r["task_id"], r["initial_state_id"], r["mode"]) for rows in grouped.values() for r in rows]
    tasks = range(10) if all_cases else [5]
    modes = ["greedy", "stochastic"] if all_cases else ["greedy"]
    if sorted(ids) != sorted((t, s, m) for t in tasks for s in range(50) for m in modes):
        raise ValueError("Stage 1C does not contain the requested unique cases")
    return grouped


def _isolated_engine_path(root):
    directory = root / "mujoco337-only"
    directory.mkdir(exist_ok=True)
    link = directory / "mujoco"
    if not link.exists():
        link.symlink_to(MUJOCO_337, target_is_directory=True)
    if link.resolve(strict=True) != MUJOCO_337.resolve(strict=True):
        raise ValueError(f"Unexpected engine override in {directory}")
    return os.pathsep.join(filter(None, (str(directory), os.environ.get("PYTHONPATH"))))


def _run_weaver_public_p0_host(root, *, task5=False, suite337=False, weights=None, policy_step=None,
                               greedy_only=False, deadline_unix=None, task_ids=None,
                               rlinf_weights=None, rlinf_lora_rank=32, rlinf_lora_alpha=32, trace_first_action=False,
                               replay_probe=None, eval_profile=None, eval_workers_per_gpu=1):
    if type(eval_workers_per_gpu) is not int or eval_workers_per_gpu not in (1, 2, 4, 6) or (
            eval_workers_per_gpu > 1 and (eval_profile != "no_cudnn_sdp" or not trace_first_action
            or weights is None or replay_probe is not None)):
        raise ValueError("Parallel workers require traced no_cudnn_sdp AcceRL evaluations")
    if eval_profile is not None and (eval_profile not in ("native", "no_cudnn_sdp")
            or replay_probe is not None or not suite337 or not task_ids or greedy_only):
        raise ValueError("Profile requires a full paired Spatial evaluation")
    if replay_probe is not None and (not suite337 or weights is None or not task_ids or trace_first_action):
        raise ValueError("Replay probes need the paired Spatial policy protocol")
    if weights is not None and rlinf_weights is not None:
        raise ValueError("Supply at most one of weights or rlinf_weights")
    if task_ids is not None:
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids
        task_ids = parse_task_ids(task_ids)
        if task5 or not suite337:
            raise ValueError("Spatial subset evaluation requires the paired public suite and MuJoCo 3.3.7")
    evaluator = Path(__file__).with_name("weaver_spatial_p0_eval.py")
    modes = ["greedy"] if task5 or greedy_only else ["greedy", "stochastic"]
    reference = _stage1c_reference(all_cases=suite337) if task5 or suite337 else {}
    engine_path = _isolated_engine_path(root) if reference else None
    for name in ("tmp", "home", "cache/hf", "weaver-libero-config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    host_libero_cfg = (STAGE1C_ROOT / "weaver-libero-config/config.yaml" if reference
                       else Path("/home/lcx1/.libero/config.yaml"))
    if reference and not host_libero_cfg.is_file():
        raise FileNotFoundError(host_libero_cfg)
    if host_libero_cfg.is_file():
        shutil.copyfile(host_libero_cfg, root / "weaver-libero-config/config.yaml")
    else:
        shutil.copyfile(BASE / "libero-config/config.yaml", root / "weaver-libero-config/config.yaml")

    def run_shard(shard_idx, lane=None):
        gpu_uuid = GPU_UUIDS[shard_idx]
        reference_name = f"public_p0_weaver_shard{shard_idx}.json"
        work = root
        if lane is not None:
            from weaver_run.reference_site.spatial_eval_lanes import worker_name
            work = root / worker_name(shard_idx, lane)
            work.mkdir(mode=0o700)
            for name in ("tmp", "home", "cache/hf"):
                (work / name).mkdir(parents=True)
        out_path = work / (f"probe_shard{shard_idx}.json" if replay_probe else reference_name)
        shader_cache = work / "rendering" / "cache" / f"weaver-p0-shard{shard_idx}"
        shader_cache.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(WEAVER_PYTHON), "-Bu", str(evaluator),
            "--weaver-root", str(REPO),
            "--pretrained-checkpoint", str(PUBLIC_MODEL),
            "--num-images-in-input", "1",
            "--all-spatial-tasks",
            "--num-shards", "4",
            "--shard-index", str(shard_idx),
            "--output", str(out_path),
            "--modes", *modes,
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu_uuid,
            ACCERL_EXPERIMENT_ROOT=str(work),
            ACCERL_EVAL_RENDER_BACKEND="egl",
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            HOME=str(work / "home"),
            TMPDIR=str(work / "tmp"),
            HF_HOME=str(work / "cache/hf"),
            XDG_CACHE_HOME=str(work / "cache"),
            LIBERO_CONFIG_PATH=str(root / "weaver-libero-config"),
            __GL_SHADER_DISK_CACHE="1",
            __GL_SHADER_DISK_CACHE_PATH=str(shader_cache),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        if reference:
            if not greedy_only or task_ids is not None:
                cmd += ["--stage1c-reference", str(STAGE1C_ROOT / reference_name)]
            if task_ids is not None:
                cmd += ["--task-ids", ",".join(map(str, task_ids))]
            cmd += ["--mujoco-337-package", str(MUJOCO_337)]
            env["PYTHONPATH"] = engine_path
        if trace_first_action:
            cmd.append("--trace-first-action")
        if eval_profile is not None:
            cmd += ["--eval-profile", eval_profile]
            env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        if lane is not None:
            env["ACCERL_RENDER_WORKER"] = work.name
            cmd += ["--shard-lane", str(lane), "--lane-count", str(eval_workers_per_gpu)]
        if replay_probe:
            order, profile, capture = replay_probe
            cmd += ["--probe-order", order, "--probe-profile", profile]
            if capture is not None:
                cmd += ["--probe-capture", str(capture)]
            if profile in ("workspace", "strict"):
                env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            else:
                env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        if weights is not None:
            cmd += ["--weights", str(weights), "--policy-step", str(policy_step)]
        elif rlinf_weights is not None:
            cmd += ["--rlinf-full-weights", str(rlinf_weights),
                    "--rlinf-lora-rank", str(int(rlinf_lora_rank)),
                    "--rlinf-lora-alpha", str(int(rlinf_lora_alpha)),
                    "--policy-step", str(policy_step)]
        timeout = None
        if deadline_unix is not None:
            timeout = int(deadline_unix - time.time())
            if timeout <= 0:
                raise TimeoutError("Comparison reached its wall-clock limit before evaluator launch")
            cmd += ["--timeout-seconds", str(timeout)]
        if lane is not None:
            return cmd, env, out_path
        subprocess.run(cmd, env=env, check=True, timeout=timeout)
        return out_path

    if eval_workers_per_gpu > 1:
        from weaver_run.reference_site import spatial_eval_lanes
        shard_paths = spatial_eval_lanes.run(root, reference, task_ids, GPU_UUIDS, run_shard,
                                             base_run.write_result, deadline_unix or time.time() + 7200,
                                             eval_workers_per_gpu)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            shard_paths = list(pool.map(run_shard, reference or range(4)))
    if replay_probe:
        return shard_paths  # Never mix diagnostic forwards with scored episodes.
    merged = merge_eval_shards(shard_paths, modes)
    if eval_workers_per_gpu > 1:
        merged.update(eval_workers_per_gpu=eval_workers_per_gpu, evaluator_processes=4*eval_workers_per_gpu)
    if eval_profile is not None:
        backend = merged.get("eval_backend", {})
        if (backend.get("profile") != eval_profile or backend.get("cublas_workspace") is not None
                or (eval_profile == "no_cudnn_sdp" and backend.get("cudnn_sdp") is not False)):
            raise ValueError("Incorrect frozen evaluation backend")
    if weights is not None or rlinf_weights is not None or task_ids is not None:
        wanted = {row["pair_id"]: row for shard in reference.values() for row in shard if row["mode"] in modes
                  and (task_ids is None or row["task_id"] in task_ids)}
        rows = merged["rows"]
        if len(rows) != (len(task_ids) * 50 if task_ids else 500) * len(modes) or {row["pair_id"] for row in rows} != set(wanted):
            raise RuntimeError("Frozen comparison panel has duplicated or missing cases")
        for row in rows:
            if any(row[field] != wanted[row["pair_id"]][field] for field in
                   ("initial_state_hash", "task_id", "initial_state_id", "env_seed", "action_seed", "mode")):
                raise RuntimeError(f"Frozen comparison identity changed for {row['pair_id']}")
    if task5:
        originals = {r["pair_id"]:r for cases in reference.values() for r in cases}
        rows = merged["rows"]
        if len(rows) != 50 or {r["pair_id"] for r in rows} != set(originals):
            raise ValueError("Incomplete paired Task 5 replay")
        paired = [{"initial_state_id":r["initial_state_id"], "pair_id":r["pair_id"], "env_seed":r["env_seed"],
                   "action_seed":r["action_seed"], "initial_state_hash":r["initial_state_hash"],
                   "historical_success":originals[r["pair_id"]]["success"], "replay_success":r["success"],
                   "historical_steps":originals[r["pair_id"]]["steps"], "replay_steps":r["steps"]} for r in rows]
        base_run.write_result(root / "task5_engine_pairs.json", {"historical_root":str(STAGE1C_ROOT),
                              "historical_successes":sum(r["historical_success"] for r in paired),
                              "replay_successes":sum(r["replay_success"] for r in paired),
                              "episodes":len(paired), "pairs":paired})
    summary_only = {k: v for k, v in merged.items() if k != "rows"}
    base_run.write_result(root / "public_p0_weaver_full.json", merged)
    base_run.write_result(root / "public_p0_weaver_summary.json", summary_only)
    return summary_only


def _parse_arm_tb_metrics(arm_dir: Path, arm: dict):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tb_dir = arm_dir / "tensorboard"
    if not tb_dir.is_dir():
        return {"ok": False, "error": "missing tensorboard dir"}
    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))

    def last_vals(tag):
        return [(e.step, float(e.value), float(e.wall_time)) for e in ea.Scalars(tag)] if tag in tags else []

    step_times = last_vals("time/step")
    actor_times = last_vals("time/actor_training")
    rollout_times = last_vals("time/rollout/serve_step")
    sync_times = last_vals("time/update_rollout_weights")
    grad_norms = last_vals("train/actor/grad_norm")
    ep_lens = last_vals("env/episode_len")
    num_trajs = last_vals("num_trajectories")
    success_once = last_vals("env/success_once")

    if len(step_times) < 4:
        return {"ok": False, "error": f"too few steps completed ({len(step_times)})"}
    # Drop warmup steps 1..3 for steady-state throughput.
    steady_steps = [v for s, v, _ in step_times if s >= 4]
    steady_actor = [v for s, v, _ in actor_times if s >= 4]
    steady_rollout = [v for s, v, _ in rollout_times if s >= 4]
    steady_sync = [v for s, v, _ in sync_times if s >= 4]
    mean_step = sum(steady_steps) / len(steady_steps)
    slots_per_step = int(arm["total_num_envs"]) * int(arm["max_steps_per_rollout_epoch"])
    finite_grads = all(math.isfinite(v) for _, v, _ in grad_norms)
    return {
        "ok": True,
        "steps_logged": len(step_times),
        "steady_step_seconds": round(mean_step, 3),
        "steady_actor_seconds": round(sum(steady_actor) / len(steady_actor), 3) if steady_actor else None,
        "steady_rollout_seconds": round(sum(steady_rollout) / len(steady_rollout), 3) if steady_rollout else None,
        "steady_sync_seconds": round(sum(steady_sync) / len(steady_sync), 3) if steady_sync else None,
        "slots_per_step": slots_per_step,
        "steady_nominal_env_steps_per_sec": round(slots_per_step / mean_step, 3) if mean_step > 0 else 0.0,
        "grad_norm_finite": finite_grads,
        "last_grad_norm": round(grad_norms[-1][1], 4) if grad_norms else None,
        "last_success_once": round(success_once[-1][1], 4) if success_once else None,
        "mean_episode_len": round(sum(v for _, v, _ in ep_lens) / len(ep_lens), 2) if ep_lens else None,
        "mean_num_trajectories": round(sum(v for _, v, _ in num_trajs) / len(num_trajs), 2) if num_trajs else None,
    }


def _invoke_inside(root, phase, extra_args=(), *, model_dir=PUBLIC_MODEL, lora_dir=None, output_dir=None,
                   enable_gpu=True, system_arm=None):
    for name in ("tmp", "home", "cache", "libero-config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE / "libero-config/config.yaml", root / "libero-config/config.yaml")
    cmd = [
        *base_run.namespace_argv(root, enable_gpu=enable_gpu),
        str(VENV / "bin/python"), "-Bu", str(Path(__file__).resolve()),
        "--output", str(root), "--inside", phase, *extra_args,
    ]
    env = environment_for(root, enable_gpu, model_dir=model_dir, lora_dir=lora_dir, output_dir=output_dir or root)
    if system_arm is not None:
        if phase != "train-rlinf":
            raise ValueError("System arm controls apply only to the training phase")
        from weaver_run.reference_site.rlinf_system_arms import run_system_training
        run_system_training(root, system_arm, cmd, env)
    else:
        subprocess.run(cmd, env=env, check=True)


def _link_tensorboard(root):
    try:
        TB_SPATIAL_DIR.mkdir(parents=True, exist_ok=True)
        link = TB_SPATIAL_DIR / root.name
        target = root / "tensorboard"
        target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or not link.exists():
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target)
    except Exception:
        pass


def inner(root, args):
    phase = args.inside
    if phase == "check":
        print(json.dumps(cpu_admission(
            args.mode,
            lr=args.lr,
            value_lr=args.value_lr,
            critic_warmup_steps=args.critic_warmup_steps,
            staleness_threshold=args.staleness_threshold,
            target_env_steps=args.target_env_steps, save_interval=args.save_interval,
            native_recipe=args.native_recipe, training_seed=args.training_seed,
            match_generated_actions=args.match_generated_actions,
            temperature_train=args.temperature_train,
            update_epoch=args.update_epoch,
            fix_carry_chunk_reward=args.fix_carry_chunk_reward,
            task_ids=args.task_ids, system_arm=args.system_arm,
            total_num_envs=args.total_num_envs, clip_grad=args.clip_grad,
            clip_ratio_high=args.clip_ratio_high,
            use_fp32_master_params=args.use_fp32_master_params,
            lr_scheduler=args.lr_scheduler, lr_warmup_steps=args.lr_warmup_steps,
            recompute_logprobs=args.recompute_logprobs, weight_syncer=args.weight_syncer,
            grpo_wallclock_g16=args.grpo_wallclock_g16,
        )))
        return
    _verify_inside_gpus(root)
    if phase == "task0-ab":
        _run_task0_ab_inside(root)
        return
    if phase == "paired-public-rlinf":
        _run_sharded_rlinf_eval(root, "paired_public_rlinf", config_name=training_config(args.mode),
                               all_spatial_tasks=True, preprocess="weaver", modes=["greedy", "stochastic"],
                               task_ids=args.task_ids, eval_batch_size=args.eval_batch_size)
        return
    if phase == "public-p0-rlinf":
        _run_sharded_rlinf_eval(
            root, "public_p0_rlinf_native",
            config_name=PUBLIC_CONFIG_NAME, all_spatial_tasks=True,
            preprocess="rlinf", modes=["greedy", "stochastic"],
        )
        _run_sharded_rlinf_eval(
            root, "public_p0_rlinf_weaver_preprocess",
            config_name=PUBLIC_CONFIG_NAME, all_spatial_tasks=True,
            preprocess="weaver", modes=["greedy"],
        )
        return
    if phase == "train-rlinf":
        env = dict(os.environ)
        entry = "train_async.py"
        if args.mode in TRAINING_MODES:
            entry = reference_arm(args.mode)["entry"]
            counter_path = Path(__file__).with_name("rlinf_counters")
            if not (counter_path / "sitecustomize.py").is_file():
                raise FileNotFoundError(f"Missing rollout counter observer in {counter_path}")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(counter_path), env.get("PYTHONPATH"))))
            env["ACCERL_ROLLOUT_COUNTER_DIR"] = str(root / "rollout_counters")
            (root / "rollout_counters").mkdir(exist_ok=True)
            if args.training_seed is not None:
                env["ACCERL_TRAINING_SEED"] = str(args.training_seed)
            if args.match_generated_actions:
                env["ACCERL_MATCH_ACTION_TARGET"] = str(args.target_env_steps)
                env["ACCERL_MATCH_MODE"] = args.mode
            if args.grpo_wallclock_g16:
                schedule = json.loads((root / "resolved_training_plan.json").read_bytes())["schedule"]
                env["ACCERL_GRPO_DISPATCHER_STARTED_NS"] = str(schedule["dispatcher_started_ns"])
            if args.fix_carry_chunk_reward:
                env["ACCERL_FIX_CARRY_CHUNK_REWARD"] = "1"
            if args.task_ids is not None:
                env["ACCERL_TRAIN_TASK_IDS"] = ",".join(map(str, args.task_ids))
            if args.system_arm is not None:
                env["ACCERL_SYSTEM_ARM"] = args.system_arm
        command = [
            str(VENV / "bin/python"), "-Bu", str(SOURCE / "examples/embodiment" / entry),
            "--config-path", str(CONFIG), "--config-name", training_config(args.mode),
            *args.hydra_override,
        ]
        subprocess.run(command, env=env, check=True)
        return
    if phase == "eval-final-rlinf":
        checkpoint = Path(args.weights)
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise FileNotFoundError(f"Missing final RLinf checkpoint: {checkpoint}")
        intermediate = args.intermediate_eval
        _run_sharded_rlinf_eval(
            root, f"frozen_step_{args.policy_step}_rlinf" if intermediate else "frozen_final_rlinf",
            config_name=training_config(args.mode), all_spatial_tasks=True,
            preprocess="weaver" if args.mode in TRAINING_MODES else "rlinf",
            modes=["greedy"] if intermediate else ["greedy", "stochastic"],
            weights=checkpoint, policy_step=args.policy_step,
            eval_batch_size=args.eval_batch_size,
            task_ids=args.task_ids,
        )
        return
    raise ValueError(f"Unknown inside phase: {phase!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluate-from", type=Path)
    parser.add_argument("--mode", choices=("probe-ab-p0", "task5-p0-mj337", "suite-p0-mj337", "rlinf-suite-p0-mj337", "speed-sweep", "train-1m", *TRAINING_MODES), default="train-1m")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inside", choices=("check", "task0-ab", "public-p0-rlinf", "paired-public-rlinf", "train-rlinf", "eval-final-rlinf"))
    parser.add_argument("--speed-sweep-dir", type=Path)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--value-lr", type=float)
    parser.add_argument("--critic-warmup-steps", type=int, default=10)
    parser.add_argument("--staleness-threshold", type=int)
    parser.add_argument("--target-env-steps", type=int, default=1_000_000)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--native-recipe", choices=("reference", "tuned"), default="reference")
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--match-generated-actions", action="store_true")
    parser.add_argument("--temperature-train", type=float)
    parser.add_argument("--update-epoch", type=int)
    parser.add_argument("--fix-carry-chunk-reward", action="store_true")
    parser.add_argument("--total-num-envs", type=int)
    parser.add_argument("--clip-grad", type=float)
    parser.add_argument("--clip-ratio-high", type=float)
    parser.add_argument("--use-fp32-master-params", action="store_true")
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine", "openpi_cosine"))
    parser.add_argument("--lr-warmup-steps", type=int)
    parser.add_argument("--recompute-logprobs", action="store_true")
    parser.add_argument("--weight-syncer", choices=("patch", "bucket"))
    parser.add_argument("--grpo-p0", action="store_true")
    parser.add_argument("--grpo-wallclock-g16", action="store_true")
    parser.add_argument("--final-eval-only", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--task-ids")
    from weaver_run.reference_site.rlinf_system_arms import SYSTEM_ARMS
    parser.add_argument("--system-arm", choices=SYSTEM_ARMS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--intermediate-eval", action="store_true")
    parser.add_argument("--hydra-override", action="append", default=[])
    args = parser.parse_args()
    if args.grpo_p0 and (args.mode != GRPO_MODE or args.evaluate_from is not None):
        parser.error("--grpo-p0 requires a fresh synchronous GRPO run")
    if args.grpo_wallclock_g16 and (args.mode != GRPO_MODE or args.evaluate_from or not args.match_generated_actions
                                    or args.final_eval_only or args.grpo_p0):
        parser.error("--grpo-wallclock-g16 requires fresh matched synchronous GRPO and intermediate evaluations")
    if args.task_ids is not None:
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids
        args.task_ids = parse_task_ids(args.task_ids)
    if args.system_arm is not None:
        verify_system_mode(args.system_arm, args.mode, args.task_ids, args.native_recipe)
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be >= 1")
    root = args.output.resolve()
    native_args = ["--native-recipe", args.native_recipe]
    if args.training_seed is not None:
        native_args += ["--training-seed", str(args.training_seed)]
    if args.match_generated_actions:
        native_args.append("--match-generated-actions")
    if args.grpo_wallclock_g16:
        native_args.append("--grpo-wallclock-g16")
    if args.temperature_train is not None:
        native_args += ["--temperature-train", str(args.temperature_train)]
    if args.update_epoch is not None:
        native_args += ["--update-epoch", str(args.update_epoch)]
    if args.fix_carry_chunk_reward:
        native_args.append("--fix-carry-chunk-reward")
    if args.total_num_envs is not None:
        native_args += ["--total-num-envs", str(args.total_num_envs)]
    if args.clip_grad is not None:
        native_args += ["--clip-grad", str(args.clip_grad)]
    if args.clip_ratio_high is not None:
        native_args += ["--clip-ratio-high", str(args.clip_ratio_high)]
    if args.use_fp32_master_params:
        native_args.append("--use-fp32-master-params")
    if args.lr_scheduler is not None:
        native_args += ["--lr-scheduler", args.lr_scheduler]
    if args.lr_warmup_steps is not None:
        native_args += ["--lr-warmup-steps", str(args.lr_warmup_steps)]
    if args.recompute_logprobs:
        native_args.append("--recompute-logprobs")
    if args.weight_syncer is not None:
        native_args += ["--weight-syncer", args.weight_syncer]
    if args.task_ids is not None:
        native_args += ["--task-ids", ",".join(map(str, args.task_ids))]
    if args.system_arm is not None:
        native_args += ["--system-arm", args.system_arm]

    if args.inside:
        inner(root, args)
        return
    if args.check_only:
        if args.evaluate_from is not None:
            from weaver_run.reference_site.rlinf_saved_final import load_saved_final

            saved = load_saved_final(args.evaluate_from, mode=args.mode)
            print(json.dumps({"valid": True, "cuda_initialized": False, "rlinf_git_commit": RLINF_COMMIT,
                              "saved_final": saved}))
            return
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".rlinf-sp10-check-") as scratch:
            if args.mode in ("task5-p0-mj337", "suite-p0-mj337"):
                groups = _stage1c_reference(all_cases=args.mode == "suite-p0-mj337")
                download = json.loads((PUBLIC_MODEL.parent / "spatial_traj1_download.done.json").read_bytes())
                if not download["ok"] or download["repo_id"] != "Haozhan72/Openvla-oft-SFT-libero-spatial-traj1":
                    raise ValueError("Missing verified public Spatial traj1 checkout")
                for filename, record in download["files"].items():
                    if (PUBLIC_MODEL / filename).stat().st_size != record["bytes"]:
                        raise ValueError(f"Public checkpoint file size changed: {filename}")
                env = dict(os.environ, PYTHONPATH=_isolated_engine_path(Path(scratch)),
                           CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
                code = ("import json, sys; from pathlib import Path; "
                        "from weaver_spatial_p0_eval import engine_identity; "
                        "print(json.dumps(engine_identity(Path(sys.argv[1]))))")
                engine = json.loads(subprocess.check_output([str(WEAVER_PYTHON), "-B", "-c", code, str(MUJOCO_337)],
                                    cwd=Path(__file__).parent, env=env, text=True))
                print(json.dumps({"valid":True, "cuda_initialized":False, "mode":args.mode,
                                  "rlinf_git_commit":RLINF_COMMIT, "engine":engine,
                                  "cases_by_shard":{i:len(cases) for i,cases in groups.items()},
                                  "pretrained_checkpoint":str(PUBLIC_MODEL), "model_repo":download["repo_id"],
                                  "weight_shas":{n:r["sha256"] for n,r in download["files"].items()
                                                 if n.endswith(".safetensors")}}))
                return
            extra = ["--mode", args.mode, "--critic-warmup-steps", str(args.critic_warmup_steps),
                     "--target-env-steps", str(args.target_env_steps), "--save-interval", str(args.save_interval), *native_args]
            if args.lr is not None:
                extra += ["--lr", str(args.lr)]
            if args.value_lr is not None:
                extra += ["--value-lr", str(args.value_lr)]
            if args.staleness_threshold is not None:
                extra += ["--staleness-threshold", str(args.staleness_threshold)]
            _invoke_inside(
                Path(scratch), "check", extra,
                model_dir=PUBLIC_MODEL, lora_dir=TASK0_ACTOR / "lora", enable_gpu=False,
            )
        return

    if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") != list(GPU_UUIDS):
        raise ValueError("Run through the original GPU 4-7 dispatcher")

    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    timings = {}
    phase = "init"
    try:
        def mark(p):
            nonlocal phase
            phase = p
            base_run.write_result(root / "worker_result.json", {
                "started": start, "mode": args.mode, "state": "running", "phase": phase,
                "elapsed_seconds_by_phase": timings,
            })

        if args.evaluate_from is not None:
            from weaver_run.reference_site.rlinf_saved_final import evaluate

            mark("eval-final-rlinf")
            t0 = time.monotonic()
            if args.eval_batch_size > 1:
                evaluate(root, args.evaluate_from, args.mode, eval_batch_size=args.eval_batch_size)
            else:
                evaluate(root, args.evaluate_from, args.mode)
            timings[phase] = round(time.monotonic() - t0, 2)
        elif args.mode in ("task5-p0-mj337", "suite-p0-mj337"):
            phase = "weaver-task5-p0" if args.mode == "task5-p0-mj337" else "weaver-suite-p0"
            mark(phase)
            t0 = time.monotonic()
            _run_weaver_public_p0_host(root, task5=args.mode == "task5-p0-mj337", suite337=args.mode == "suite-p0-mj337")
            timings[phase] = round(time.monotonic() - t0, 2)
        elif args.mode == "rlinf-suite-p0-mj337":
            phase = "paired-public-rlinf"
            mark(phase)
            t0 = time.monotonic()
            extra = []
            if args.task_ids is not None:
                extra += ["--task-ids", ",".join(map(str, args.task_ids))]
            if args.eval_batch_size > 1:
                extra += ["--eval-batch-size", str(args.eval_batch_size)]
            _invoke_inside(root, phase, extra)
            timings[phase] = round(time.monotonic() - t0, 2)
        elif args.mode == "probe-ab-p0":
            mark("task0-ab")
            t0 = time.monotonic()
            _invoke_inside(root, "task0-ab", model_dir=TASK0_ACTOR / "model", lora_dir=TASK0_ACTOR / "lora", enable_gpu=True)
            timings["task0-ab"] = round(time.monotonic() - t0, 2)

            mark("public-p0-rlinf")
            t0 = time.monotonic()
            _invoke_inside(root, "public-p0-rlinf", model_dir=PUBLIC_MODEL, lora_dir=None, enable_gpu=True)
            timings["public-p0-rlinf"] = round(time.monotonic() - t0, 2)

            mark("public-p0-weaver")
            t0 = time.monotonic()
            _run_weaver_public_p0_host(root)
            timings["public-p0-weaver"] = round(time.monotonic() - t0, 2)

        elif args.mode == "speed-sweep":
            reports = []
            for arm in SPEED_SWEEP_ARMS:
                candidates = [arm]
                if "fallback" in arm:
                    candidates.append(arm["fallback"])
                for idx, cand in enumerate(candidates):
                    arm_name = cand["name"]
                    mark(f"sweep:{arm_name}")
                    arm_dir = root / "arms" / arm_name
                    arm_dir.mkdir(parents=True, exist_ok=True)
                    # Clear shared bwrap /tmp before each arm so stale Ray session files never collide.
                    tmp_dir = root / "tmp"
                    if tmp_dir.exists():
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    print(f"[speed-sweep] starting {arm_name}: {cand}", flush=True)
                    overrides = arm_hydra_overrides(
                        cand, max_steps=10, save_interval=-1, critic_warmup_steps=1,
                        lr=args.lr, value_lr=args.value_lr, staleness_threshold=args.staleness_threshold,
                    )
                    extra = [arg for ov in overrides for arg in ("--hydra-override", ov)]
                    telemetry = GpuTelemetryRecorder(arm_dir / "gpu_telemetry.jsonl")
                    telemetry.start()
                    t0 = time.monotonic()
                    err_msg = None
                    try:
                        _invoke_inside(
                            root, "train-rlinf", extra,
                            model_dir=PUBLIC_MODEL, lora_dir=None, output_dir=arm_dir, enable_gpu=True,
                        )
                    except BaseException as exc:
                        err_msg = str(exc)
                    elapsed = round(time.monotonic() - t0, 2)
                    hw_summary = telemetry.stop()
                    timings[arm_name] = elapsed
                    if err_msg is None:
                        metrics = _parse_arm_tb_metrics(arm_dir, cand)
                    else:
                        metrics = {"ok": False, "error": err_msg}
                    rep = {**{k: v for k, v in cand.items() if k != "fallback"}, **metrics, "elapsed_seconds": elapsed, "hardware": hw_summary}
                    reports.append(rep)
                    base_run.write_result(root / "speed_sweep_partial.json", {"arms": reports})
                    print(
                        f"[speed-sweep] finished {arm_name}: ok={rep.get('ok')} "
                        f"step_s={rep.get('steady_step_seconds')} "
                        f"env_steps_per_s={rep.get('steady_nominal_env_steps_per_sec')} "
                        f"peak_mib={hw_summary.get('peak_mem_mib')}",
                        flush=True,
                    )
                    if rep.get("ok"):
                        break  # Do not run fallback if primary succeeded.
            winner = select_best_arm(reports)
            base_run.write_result(root / "speed_sweep_summary.json", {
                "arms": reports,
                "winner": winner or DEFAULT_FALLBACK_ARM,
                "winner_selected_by_measurement": winner is not None,
            })
            if winner is None:
                raise RuntimeError("All speed-sweep arms failed; inspect speed_sweep_summary.json")

        elif args.mode == "train-1m" or args.mode in TRAINING_MODES:
            if args.mode in TRAINING_MODES:
                arm = training_arm(args.mode, args.native_recipe, args.training_seed, args.system_arm,
                                   total_num_envs=args.total_num_envs, grpo_wallclock_g16=args.grpo_wallclock_g16)
                arm_source = "rlinf-upstream"
            else:
                arm, arm_source = resolve_arm_from_sweep(args.speed_sweep_dir)
            sched = compute_training_schedule(arm, target_env_steps=args.target_env_steps, save_interval=args.save_interval,
                                              match_generated_actions=args.match_generated_actions)
            if args.grpo_wallclock_g16:
                sched["dispatcher_started_ns"] = dispatcher_start_ns(root.name)
            overrides = arm_hydra_overrides(
                arm,
                max_steps=sched["max_steps"],
                save_interval=sched["save_interval"],
                critic_warmup_steps=args.critic_warmup_steps,
                lr=args.lr,
                value_lr=args.value_lr,
                staleness_threshold=args.staleness_threshold,
                temperature_train=args.temperature_train,
                update_epoch=args.update_epoch,
                task_ids=args.task_ids, system_arm=args.system_arm,
                clip_grad=args.clip_grad, clip_ratio_high=args.clip_ratio_high,
                use_fp32_master_params=args.use_fp32_master_params,
                lr_scheduler=args.lr_scheduler, lr_warmup_steps=args.lr_warmup_steps,
                recompute_logprobs=args.recompute_logprobs, weight_syncer=args.weight_syncer,
            )
            base_run.write_result(root / "resolved_training_plan.json", {
                "arm": arm,
                "arm_source": arm_source,
                "schedule": sched,
                "overrides": overrides,
                "final_eval_only": args.final_eval_only,
                **({"task_ids": list(args.task_ids), "system_arm": args.system_arm} if args.task_ids else {}),
                **({"eval_batch_size": args.eval_batch_size} if args.eval_batch_size > 1 else {}),
                **({"fix_carry_chunk_reward": True} if args.fix_carry_chunk_reward else {}),
                **({"total_num_envs": args.total_num_envs} if args.total_num_envs is not None else {}),
                **({"clip_grad": args.clip_grad} if args.clip_grad is not None else {}),
                **({"clip_ratio_high": args.clip_ratio_high} if args.clip_ratio_high is not None else {}),
                **({"use_fp32_master_params": True} if args.use_fp32_master_params else {}),
                **({"lr_scheduler": args.lr_scheduler} if args.lr_scheduler is not None else {}),
                **({"lr_warmup_steps": args.lr_warmup_steps} if args.lr_warmup_steps is not None else {}),
                **({"recompute_logprobs": True} if args.recompute_logprobs else {}),
                **({"weight_syncer": args.weight_syncer} if args.weight_syncer is not None else {}),
            })
            if args.grpo_p0:
                mark("paired-public-rlinf")
                p0_started = time.monotonic()
                _invoke_inside(root, "paired-public-rlinf",
                               ["--mode", args.mode, "--task-ids", ",".join(map(str, args.task_ids)),
                                "--eval-batch-size", str(args.eval_batch_size)])
                timings["paired-public-rlinf"] = round(time.monotonic() - p0_started, 2)
            _link_tensorboard(root)
            mark("train-rlinf")
            extra = [arg for ov in overrides for arg in ("--hydra-override", ov)]
            extra += ["--mode", args.mode, "--target-env-steps", str(args.target_env_steps), *native_args]
            telemetry = GpuTelemetryRecorder(root / "gpu_telemetry.jsonl")
            telemetry.start()
            t0 = time.monotonic()
            train_started = time.time()
            try:
                _invoke_inside(root, "train-rlinf", extra, model_dir=PUBLIC_MODEL, lora_dir=None, output_dir=root,
                               enable_gpu=True, system_arm=args.system_arm)
            finally:
                hw_summary = telemetry.stop()
                timings["train-rlinf"] = round(time.monotonic() - t0, 2)
                base_run.write_result(root / "hardware_summary.json", hw_summary)

            final_ckpt = (
                root / training_config(args.mode) / f"checkpoints/global_step_{sched['max_steps']}/actor/model_state_dict/full_weights.pt"
            )
            if args.match_generated_actions:
                from weaver_run.reference_site.rlinf_counters.matched import read_boundaries

                matched = read_boundaries(root / "rollout_counters", sched, args.mode)
                final_ckpt = exact_checkpoint(root / training_config(args.mode), matched[-1]["global_step"])
            elif args.mode in TRAINING_MODES:
                final_ckpt = exact_checkpoint(root / training_config(args.mode), sched["max_steps"])
            elif not final_ckpt.is_file():
                # Fall back to latest available full_weights.pt (sorted numerically by global_step).
                found = sorted(
                    (root / training_config(args.mode) / "checkpoints").glob("global_step_*/actor/model_state_dict/full_weights.pt"),
                    key=lambda p: int(p.parents[2].name.removeprefix("global_step_")),
                )
                if not found:
                    raise FileNotFoundError(f"Missing final RLinf full_weights.pt under {root / training_config(args.mode)}")
                final_ckpt = found[-1]
            step_num = int(final_ckpt.parents[2].name.removeprefix("global_step_"))
            base_run.write_result(root / "training_complete.json", {"global_step": step_num, "full_weights": str(final_ckpt)})

            saved_steps = reference_checkpoints(sched) if args.mode in TRAINING_MODES else [step_num]
            if args.match_generated_actions:
                saved_steps = [item["global_step"] for item in matched]
            # Keep optimizer states (dcp_checkpoint) only on the final milestone to avoid multi-run disk bloat.
            from weaver_run.reference_site.rlinf_counters.matched import prune_nonfinal_optimizer_state
            pruned_summary = {}
            for step in saved_steps:
                if step != step_num:
                    ckpt_dir = root / training_config(args.mode) / "checkpoints" / f"global_step_{step}"
                    pruned_summary[str(step)] = prune_nonfinal_optimizer_state(ckpt_dir)
            if pruned_summary:
                base_run.write_result(root / "nonfinal_dcp_pruned.json", {
                    "final_step_retained": step_num,
                    "pruned_steps": pruned_summary,
                })
            counts_by_step = {}
            action_targets = None
            if args.mode in TRAINING_MODES:
                from weaver_run.reference_site.rlinf_counters.counts import counts_at_checkpoints

                cutoffs = [(step, exact_checkpoint(root / training_config(args.mode), step).stat().st_mtime_ns)
                           for step in saved_steps]
                if args.match_generated_actions:
                    cutoffs = [(row["global_step"], row["update_completed_ns"]) for row in matched]
                world = 4
                if args.system_arm is not None:
                    from weaver_run.reference_site.rlinf_system_arms import system_shape
                    world = system_shape(args.system_arm)["actor"]
                actual_counts = counts_at_checkpoints(root / "rollout_counters", cutoffs, world_size=world)
                if len(actual_counts) != len(saved_steps):
                    raise ValueError("Missing executed-action counts for a frozen RLinf checkpoint")
                counts_by_step = dict(zip(saved_steps, actual_counts))
                if args.match_generated_actions:
                    if any(counts_by_step[row["global_step"]]["generated_valid_actions"] != row["generated_valid_actions"]
                           for row in matched):
                        raise ValueError("Offline action audit disagrees with live checkpoint gate")
                    if args.grpo_wallclock_g16:
                        from weaver_run.reference_site.rlinf_counters.paper_task_subset import read_grpo_group_coverage
                        coverage = read_grpo_group_coverage(root / "rollout_counters", args.task_ids,
                                                            steps=step_num, epochs=arm["rollout_epoch"])
                        base_run.write_result(root / "grpo_group_coverage.json", coverage)
                        base_run.write_result(root / "wallclock_budget.json", {
                            "dispatcher_started_ns": sched["dispatcher_started_ns"],
                            "target_minutes": sched["wallclock_minutes"], "boundaries": matched,
                        })
                    else:
                        action_targets = select_action_milestones(counts_by_step, args.target_env_steps)
                        base_run.write_result(root / "action_budget.json", {
                            "target": args.target_env_steps, "reached": action_targets[-1]["global_step"] is not None,
                            "maximum_overshoot_actions": max((item["overshoot_actions"] for item in action_targets
                                                             if item["global_step"] is not None), default=None),
                            "boundaries": matched, "milestones": action_targets,
                        })
                if args.task_ids is not None:
                    from weaver_run.reference_site.rlinf_counters.paper_task_subset import read_training_task_histogram
                    histogram = read_training_task_histogram(root / "rollout_counters", args.task_ids,
                                                             cutoff_ns=dict(cutoffs)[step_num])
                    if histogram["generated_valid_actions"] != counts_by_step[step_num]["generated_valid_actions"]:
                        raise ValueError("Task histogram disagrees with the global generated-action budget")
                    base_run.write_result(root / "training_task_histogram.json", histogram)
            milestones = []
            steps_to_eval = [step_num] if args.final_eval_only else saved_steps
            for step in steps_to_eval:
                intermediate = step != step_num
                checkpoint = exact_checkpoint(root / training_config(args.mode), step)
                phase_name = f"eval-step-{step}" if intermediate else "eval-final-rlinf"
                mark(phase_name)
                t0 = time.monotonic()
                extra = ["--weights", str(checkpoint), "--policy-step", str(step), "--mode", args.mode]
                if args.eval_batch_size > 1:
                    extra += ["--eval-batch-size", str(args.eval_batch_size)]
                if args.task_ids is not None:
                    extra += ["--task-ids", ",".join(map(str, args.task_ids))]
                if intermediate:
                    extra.append("--intermediate-eval")
                _invoke_inside(root, "eval-final-rlinf", extra,
                               model_dir=PUBLIC_MODEL, lora_dir=None, output_dir=root, enable_gpu=True)
                timings[phase_name] = round(time.monotonic() - t0, 2)
                if args.mode in TRAINING_MODES:
                    tag = f"frozen_step_{step}_rlinf" if intermediate else "frozen_final_rlinf"
                    summary = json.loads((root / f"{tag}_summary.json").read_bytes())
                    clock = {}
                    if args.grpo_wallclock_g16:
                        boundary = next(b for b in matched if b["global_step"] == step)
                        clock = {"crossed_wall_minutes": boundary["crossed_wall_minutes"],
                                 "policy_available_minutes": (boundary["checkpoint_completed_ns"]
                                                              - sched["dispatcher_started_ns"]) / 60e9,
                                 "result_available_minutes": (time.time_ns() - sched["dispatcher_started_ns"]) / 60e9}
                    milestones.append({"global_step": step, "nominal_env_steps": step * sched["slots_per_step"], **clock,
                                       "actual_action_counts": counts_by_step[step],
                                       **({"update_seconds_since_train_start": dict(cutoffs)[step] / 1e9 - train_started}
                                          if args.match_generated_actions else {}),
                                       "checkpoint_seconds_since_train_start": checkpoint.stat().st_mtime - train_started,
                                       "evaluation_seconds": timings[phase_name], "by_mode": summary["by_mode"]})
                    base_run.write_result(root / "frozen_milestones.json", {
                        "checkpoints": milestones, **({"action_targets": action_targets} if action_targets else {}),
                    })
            if action_targets and action_targets[-1]["global_step"] is None:
                raise RuntimeError("Native safety cap reached before the executed generated-action target")

        base_run.write_result(root / "worker_result.json", {
            "started": start, "mode": args.mode, "state": "completed",
            "elapsed_seconds_by_phase": timings,
        })
    except BaseException as err:
        base_run.write_result(root / "worker_result.json", {
            "started": start, "mode": args.mode, "state": "failed", "phase": phase,
            "elapsed_seconds_by_phase": timings, "error": str(err),
        })
        raise


if __name__ == "__main__":
    main()
