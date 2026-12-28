from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import ray
import torch

from accerl.core.interfaces import BackendSpec, TrainBatch
from accerl.core.learner_batch import LearnerBatchMixin
from accerl.core.math import warmup_cosine_lr_scale
from accerl.core.replay import SampledTrajectory
from accerl.runtime.weight_sync import TrainerActorCom


@ray.remote(num_gpus=1)
class TrainerActor(LearnerBatchMixin, TrainerActorCom):
    def __init__(
        self,
        rank: int,
        world_size: int,
        replay_buffer: Any,
        cfg: BackendSpec,
        train_batch_size: int,
        accumulation_steps: int,
        policy_lr: float,
        value_lr: float,
        policy_warmup_steps: int,
        value_warmup_steps: int,
        lr_schedule: str,
        train_iters: int,
        gamma: float,
        gae_lambda: float,
        recompute_value: bool,
        max_policy_lag: int,
        max_sample_reuse: int,
        use_bf16: bool,
        replay_wait_timeout_seconds: float,
    ):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.replay_buffer = replay_buffer
        self.cfg = cfg
        self.train_batch_size = train_batch_size
        self.accumulation_steps = accumulation_steps
        self.super_batch_size = train_batch_size * accumulation_steps
        self.policy_lr = policy_lr
        self.value_lr = value_lr
        self.policy_warmup_steps = policy_warmup_steps
        self.value_warmup_steps = value_warmup_steps
        self.lr_schedule = lr_schedule
        self.train_iters = train_iters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.recompute_value = recompute_value
        self.max_policy_lag = max_policy_lag
        self.max_sample_reuse = max_sample_reuse
        self.replay_wait_timeout_seconds = replay_wait_timeout_seconds
        self.use_bf16 = use_bf16
        self.global_step = 0
        self.policy_version = 0
        self.model = None
        self.base_model = None
        self.policy = None

    def get_node_ip(self) -> str:
        return ray.util.get_node_ip_address()

    def setup_deepspeed_group(self, master_addr: str, master_port: int) -> dict[str, int]:
        import deepspeed

        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["LOCAL_RANK"] = "0"
        deepspeed.init_distributed(dist_backend="nccl")

        self.policy = self.cfg.backend().build_policy(self.cfg.options, "trainer", "cuda")
        self.base_model = self.policy.model
        parameter_groups = self.policy.parameter_groups(self.policy_lr, self.value_lr)
        self.group_schedules = {
            group["name"]: (group["lr"], self.value_warmup_steps if group["name"] == "value" else self.policy_warmup_steps)
            for group in parameter_groups
        }
        ds_config = {
            "train_micro_batch_size_per_gpu": self.train_batch_size,
            "gradient_accumulation_steps": self.accumulation_steps,
            "optimizer": {"type": "AdamW", "params": {"betas": [0.9, 0.95], "eps": 1e-8}},
            "bf16": {"enabled": self.use_bf16},
            "fp16": {"enabled": False},
            "zero_optimization": {
                "stage": 2,
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_scatter": True,
            },
            "gradient_clipping": 1.0,
        }
        self.model, self.optimizer, _, _ = deepspeed.initialize(
            model=self.base_model,
            model_parameters=parameter_groups,
            config=ds_config,
        )
        summary = {
            "parameters": sum(parameter.numel() for parameter in self.base_model.parameters()),
            "trainable": sum(
                parameter.numel() for parameter in self.base_model.parameters() if parameter.requires_grad
            ),
            "policy_version": self.policy_version,
        }
        print(f"TrainerActor {self.rank}: DeepSpeed policy initialized: {summary}", flush=True)
        return summary

    def run_training_epoch(self) -> dict[str, float]:
        waiting_started_at = time.perf_counter()
        samples: list[SampledTrajectory] = []
        while not samples:
            remaining = self.replay_wait_timeout_seconds - (time.perf_counter() - waiting_started_at)
            if remaining <= 0:
                replay_stats = ray.get(self.replay_buffer.get_stats.remote(), timeout=5)
                raise TimeoutError(
                    f"Replay wait exceeded {self.replay_wait_timeout_seconds:g}s: "
                    f"step={self.global_step}, policy_version={self.policy_version}, "
                    f"required_steps={self.super_batch_size}, stats={replay_stats}"
                )
            samples = ray.get(
                self.replay_buffer.sample_trajectories.remote(
                    self.super_batch_size,
                    self.policy_version,
                    self.max_policy_lag,
                    self.max_sample_reuse,
                ),
                timeout=remaining,
            )
            if samples:
                break
            time.sleep(0.5)
        batch_started_at = time.perf_counter()
        batch = self._flatten_trajectories(samples)
        training_started_at = time.perf_counter()
        metrics = self._train_super_batch(batch)
        metrics["system/replay_wait_seconds"] = batch_started_at - waiting_started_at
        metrics["system/prepare_batch_seconds"] = training_started_at - batch_started_at
        metrics["system/ppo_update_seconds"] = time.perf_counter() - training_started_at
        metrics["system/training_compute_seconds"] = (
            metrics["system/prepare_batch_seconds"] + metrics["system/ppo_update_seconds"]
        )
        metrics["global_step"] = float(self.global_step)
        metrics["policy_version"] = float(self.policy_version)
        return metrics

    def _compute_current_values(self, observations: list[Any]) -> np.ndarray:
        if not observations:
            return np.empty((0,), dtype=np.float32)
        values: list[np.ndarray] = []
        was_training = self.base_model.training
        self.base_model.eval()
        with torch.no_grad():
            for start in range(0, len(observations), self.train_batch_size):
                batch_values = self.policy.predict_values(observations[start : start + self.train_batch_size])
                values.append(batch_values.detach().cpu().float().numpy())
        if was_training:
            self.base_model.train()
        return np.concatenate(values, axis=0).astype(np.float32)


    def _update_learning_rates(self) -> dict[str, float]:
        learning_rates = {}
        for group in self.optimizer.param_groups:
            name = group["name"]
            initial, warmup = self.group_schedules[name]
            scale = 1.0 if self.lr_schedule == "constant" else warmup_cosine_lr_scale(self.global_step, warmup, self.train_iters)
            group["lr"] = initial * scale
            learning_rates[f"optim/{name}_lr"] = group["lr"]
        return learning_rates

    def _train_super_batch(self, batch: dict[str, Any]) -> dict[str, float]:
        device = next(self.base_model.parameters()).device
        count = len(batch["observations"])
        training_policy_version = self.policy_version
        learning_rates = self._update_learning_rates()
        order = np.random.permutation(count)
        advantages = torch.from_numpy(batch["advantages"]).to(device=device, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)

        metric_rows: list[dict[str, float]] = []
        # Rollout actors keep the behavior model in eval mode. Gradients still
        # flow in eval mode, and matching dropout/mode semantics is essential
        # for a meaningful current-vs-behavior likelihood ratio.
        self.base_model.eval()
        for start in range(0, count, self.train_batch_size):
            indices_np = order[start : start + self.train_batch_size]
            if len(indices_np) != self.train_batch_size:
                break
            indices = torch.as_tensor(indices_np, device=device, dtype=torch.long)
            observations = [batch["observations"][index] for index in indices_np.tolist()]
            minibatch = TrainBatch(observations, {name: values[indices_np] for name, values in batch["policy_data"].items()},
                                   advantages[indices], torch.from_numpy(batch["returns"][indices_np]).to(device))
            output = self.policy.ppo_loss(minibatch)

            update_boundary = self.model.is_gradient_accumulation_boundary()
            self.model.backward(output.loss)
            self.model.step()
            if update_boundary:
                self.global_step += 1
                self.policy_version += 1

            metric_rows.append({**output.metrics, "loss/total": output.loss.detach().item()})

        if not metric_rows:
            raise RuntimeError("No complete policy PPO minibatch was produced")
        metrics = {key: float(np.mean([row[key] for row in metric_rows])) for key in metric_rows[0]}
        metrics.update(learning_rates)
        policy_versions = batch["policy_versions"].astype(np.int64)
        version_lags = np.maximum(training_policy_version - policy_versions, 0)
        sample_ages = np.maximum(int(time.time() * 1000) - batch["insert_times_ms"], 0)
        metrics["rollout/version_lag_mean"] = float(version_lags.mean())
        metrics["rollout/version_lag_p95"] = float(np.quantile(version_lags, 0.95))
        metrics["rollout/version_lag_max"] = float(version_lags.max())
        metrics["rollout/sample_age_ms_mean"] = float(sample_ages.mean())
        metrics["rollout/sample_age_ms_p95"] = float(np.quantile(sample_ages, 0.95))
        metrics["rollout/sample_age_ms_max"] = float(sample_ages.max())
        return metrics

    def save_checkpoint(self, checkpoint_dir: str, step: int) -> str:
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        tag = f"step-{step:08d}"
        self.model.save_checkpoint(str(checkpoint_path / "deepspeed"), tag=tag)
        if self.rank == 0:
            torch.save(
                self.policy.export_weights(),
                checkpoint_path / f"{tag}-trainable.pt",
            )
            (checkpoint_path / f"{tag}.json").write_text(json.dumps(asdict(self.cfg), indent=2))
            manifest = checkpoint_path / "latest.json.tmp"
            manifest.write_text(
                json.dumps({"step": step, "tag": tag}, indent=2), encoding="utf-8"
            )
            manifest.replace(checkpoint_path / "latest.json")
        return str(checkpoint_path / f"{tag}-trainable.pt")
