import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import ray
import torch
from torch.utils.tensorboard import SummaryWriter

from accerl.core.interfaces import BackendSpec
from accerl.core.replay import EpisodeStats, ReplayBuffer
from accerl.runtime.inference import InferenceActor
from accerl.runtime.rollout import RolloutWorkerActor
from accerl.runtime.trainer import TrainerActor

StatsActor = ray.remote(EpisodeStats)
ReplayBufferActor = ray.remote(ReplayBuffer)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def _validate_first_version_args(args: argparse.Namespace) -> None:
    if args.num_trainer_gpus != 1:
        raise ValueError("The first AcceRL version supports exactly one Trainer GPU")
    if args.num_inference_actors != 1:
        raise ValueError("The first AcceRL version supports exactly one InferenceActor GPU")
    if args.num_rollout_workers < 1:
        raise ValueError("num_rollout_workers must be positive")
    if args.inference_batch <= 0:
        raise ValueError("inference_batch must be positive")
    if args.inference_timeout_ms < 0:
        raise ValueError("inference_timeout_ms must be non-negative")
    if min(args.reset_timeout_seconds, args.rollout_request_timeout_seconds, args.replay_wait_timeout_seconds) <= 0:
        raise ValueError("reset, rollout request and replay wait timeouts must be positive")
    if args.train_batch_size <= 0 or args.accumulation_steps <= 0:
        raise ValueError("train_batch_size and accumulation_steps must be positive")
    if args.rollout_local_buf <= 0:
        raise ValueError("rollout_local_buf must be positive")
    if args.replay_capacity <= 0:
        raise ValueError("replay_capacity must be positive")
    if args.max_policy_lag < 0 or args.max_sample_reuse < 0:
        raise ValueError("max_policy_lag and max_sample_reuse must be non-negative")
    if not 0 <= args.policy_warmup_steps < args.train_iters:
        raise ValueError("policy_warmup_steps must be in [0, train_iters)")
    if not 0 <= args.value_warmup_steps < args.train_iters:
        raise ValueError("value_warmup_steps must be in [0, train_iters)")
    rollout_python = Path(args.rollout_python)
    if not rollout_python.is_file():
        raise FileNotFoundError(f"Rollout Python executable not found: {rollout_python}")
    if not os.access(rollout_python, os.X_OK):
        raise PermissionError(f"Rollout Python is not executable: {rollout_python}")
    libero_repo = Path(args.libero_repo_dir)
    if not (libero_repo / "libero" / "libero" / "bddl_files").is_dir():
        raise FileNotFoundError(f"LIBERO repository or benchmark assets missing: {libero_repo}")


def main(args: argparse.Namespace, cfg: BackendSpec) -> None:
    _validate_first_version_args(args)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    task = f"task_{args.task_id}"
    args.ckpt_dir = str(Path(args.ckpt_dir) / args.benchmark / task / timestamp)
    log_dir = Path(args.log_dir) / args.benchmark / task / f"{timestamp}_{args.exp_name}"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.dry_run:
        print(json.dumps({"args": vars(args), "backend": asdict(cfg)}, indent=2))
        print("Dry run passed: paths and first-version constraints are valid.")
        return

    ray_kwargs: dict[str, Any] = {"ignore_reinit_error": True}
    if args.num_cpus is not None:
        ray_kwargs["num_cpus"] = args.num_cpus
    if args.object_store_memory_gb > 0:
        ray_kwargs["object_store_memory"] = int(args.object_store_memory_gb * 1024**3)
    ray.init(**ray_kwargs)

    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=True), encoding="utf-8")
    writer = SummaryWriter(str(log_dir))

    stats_actor = StatsActor.remote()
    replay_buffer = ReplayBufferActor.remote(args.replay_capacity)
    trainer = TrainerActor.remote(
        rank=0,
        world_size=1,
        replay_buffer=replay_buffer,
        cfg=cfg,
        train_batch_size=args.train_batch_size,
        accumulation_steps=args.accumulation_steps,
        policy_lr=args.policy_lr,
        value_lr=args.value_lr,
        policy_warmup_steps=args.policy_warmup_steps,
        value_warmup_steps=args.value_warmup_steps,
        lr_schedule=args.lr_schedule,
        train_iters=args.train_iters,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        recompute_value=args.recompute_value,
        max_policy_lag=args.max_policy_lag,
        max_sample_reuse=args.max_sample_reuse,
        use_bf16=args.use_bf16,
        replay_wait_timeout_seconds=args.replay_wait_timeout_seconds,
    )
    inference_actor = InferenceActor.remote(
        actor_id=0,
        cfg=cfg,
        inference_batch=args.inference_batch,
        inference_timeout_ms=args.inference_timeout_ms,
    )

    broadcast_port = _find_free_port()
    train_port = _find_free_port()
    while train_port == broadcast_port:
        train_port = _find_free_port()
    master_addr = ray.get(trainer.get_node_ip.remote())
    broadcast_participants = [trainer, inference_actor]
    ray.get(
        [
            actor.setup_broadcast_group.remote(
                master_addr,
                broadcast_port,
                args.broadcast_group_name,
                len(broadcast_participants),
                rank,
            )
            for rank, actor in enumerate(broadcast_participants)
        ]
    )
    trainer_summary = ray.get(trainer.setup_deepspeed_group.remote(master_addr, train_port))

    trainer_signature = ray.get(trainer.get_broadcast_signature.remote())
    ray.get(inference_actor.align_broadcast_dtypes.remote(trainer_signature))
    inference_signature = ray.get(inference_actor.get_broadcast_signature.remote())
    if trainer_signature != inference_signature:
        first_mismatch = next(
            (
                (index, left, right)
                for index, (left, right) in enumerate(zip(trainer_signature, inference_signature, strict=False))
                if left != right
            ),
            None,
        )
        raise RuntimeError(
            "Trainer/Inference broadcast signatures differ: "
            f"lengths={len(trainer_signature)}/{len(inference_signature)}, "
            f"first_mismatch={first_mismatch}"
        )

    for dtype_name in ("float32", "bfloat16", "int64"):
        # Every NCCL rank must enter collectives in the same order. Submit one
        # dtype round at a time because Ray async actors may otherwise reorder
        # the independently queued calls.
        ray.get(
            [
                actor.broadcast_sanity_check.remote(args.broadcast_group_name, dtype_name, 8)
                for actor in broadcast_participants
            ]
        )
    ray.get(
        [
            trainer.broadcast_weights.remote(args.broadcast_group_name),
            inference_actor.receive_and_update_weights.remote(
                args.broadcast_group_name, trainer_summary["policy_version"]
            ),
        ]
    )

    rollout_workers = []
    try:
        rollout_python = str(Path(args.rollout_python).resolve())
        inference_uuid = None
        if args.render_backend == "egl" and args.render_gpu == "inference":
            inference_uuid = ray.get(inference_actor.get_gpu_uuid.remote())
        for worker_id in range(args.num_rollout_workers):
            if args.render_backend == "egl":
                from accerl.envs.libero_rendering import worker_options

                options = worker_options(args.render_backend, args.render_gpu, inference_uuid, worker_id, rollout_python)
            else:
                options = {"runtime_env": {
                    "py_executable": rollout_python,
                    "env_vars": {"ACCERL_RENDER_BACKEND": "osmesa", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"},
                }}
            worker = RolloutWorkerActor.options(**options).remote(
                inference_actor=inference_actor,
                replay_buffer=replay_buffer,
                stats_actor=stats_actor,
                worker_id=worker_id,
                cfg=cfg,
                benchmark=args.benchmark,
                libero_repo_dir=args.libero_repo_dir,
                action_chunk_steps=args.action_chunk_steps,
                task_id=args.task_id,
                rollout_local_buf=args.rollout_local_buf,
                max_episode_steps=args.max_episode_steps,
                gamma=args.gamma,
                seed=args.seed,
                libero_hard_reset=args.libero_hard_reset,
                reset_timeout_seconds=args.reset_timeout_seconds,
                rollout_request_timeout_seconds=args.rollout_request_timeout_seconds,
            )
            rollout_workers.append(worker)
        if args.render_backend == "egl":
            renderers = ray.get(
                [worker.get_renderer_info.remote() for worker in rollout_workers],
                timeout=args.reset_timeout_seconds,
            )
            (log_dir / "rendering.json").write_text(json.dumps(renderers, indent=2))
        rollout_tasks = [worker.run.remote() for worker in rollout_workers]
        print(
            f"AcceRL started: trainer={trainer_summary}, workers={len(rollout_workers)}, "
            f"log_dir={log_dir}, ckpt_dir={args.ckpt_dir}",
            flush=True,
        )
        global_step = 0
        while global_step < args.train_iters:
            started_at = time.perf_counter()
            training_task = trainer.run_training_epoch.remote()
            ready, _ = ray.wait([training_task, *rollout_tasks], num_returns=1)
            if ready[0] != training_task:
                ray.get(ready[0])
                raise RuntimeError("A rollout worker exited unexpectedly")
            metrics = ray.get(training_task)
            global_step = int(metrics["global_step"])
            sync_started_at = time.perf_counter()
            ray.get(
                [
                    trainer.broadcast_weights.remote(args.broadcast_group_name),
                    inference_actor.receive_and_update_weights.remote(
                        args.broadcast_group_name, int(metrics["policy_version"])
                    ),
                ]
            )
            sync_finished_at = time.perf_counter()
            metrics["system/weight_sync_seconds"] = sync_finished_at - sync_started_at
            metrics["system/train_and_sync_seconds"] = sync_finished_at - started_at
            metrics.update(ray.get(inference_actor.get_timing_stats.remote()))
            metrics.update(ray.get(stats_actor.get_stats.remote()))
            metrics.update(ray.get(replay_buffer.get_stats.remote()))

            if global_step % args.log_every_steps == 0:
                print(
                    f"step={global_step} total={metrics['loss/total']:.5f} "
                    f"lag={metrics['rollout/version_lag_mean']:.1f} "
                    f"return={metrics['rollout/return_mean']:.3f} "
                    f"wait={metrics['system/replay_wait_seconds']:.3f}s "
                    f"prepare={metrics['system/prepare_batch_seconds']:.3f}s "
                    f"ppo={metrics['system/ppo_update_seconds']:.3f}s "
                    f"infer_batch={metrics['system/inference_batch_seconds_mean']:.3f}s "
                    f"infer_request={metrics['system/inference_request_latency_seconds_mean']:.3f}s "
                    f"sync={metrics['system/weight_sync_seconds']:.3f}s",
                    flush=True,
                )
                for name, value in metrics.items():
                    writer.add_scalar(name, value, global_step)
                writer.flush()

            if global_step > 0 and global_step % args.ckpt_every_steps == 0:
                ray.get(trainer.save_checkpoint.remote(args.ckpt_dir, global_step))
    finally:
        for worker in rollout_workers:
            ray.kill(worker, no_restart=True)
        writer.close()
        ray.shutdown()
