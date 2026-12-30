from __future__ import annotations

import asyncio
import time
from typing import Any

import ray
import torch

from accerl.core.interfaces import BackendSpec, SampleResult
from accerl.runtime.weight_sync import InferenceActorCom


@ray.remote(num_gpus=1)
class InferenceActor(InferenceActorCom):
    def __init__(
        self,
        actor_id: int,
        cfg: BackendSpec,
        inference_batch: int,
        inference_timeout_ms: int,
    ):
        super().__init__()
        self.actor_id = actor_id
        self.cfg = cfg
        self.policy = cfg.backend().build_policy(cfg.options, "inference", "cuda")
        self.model = self.policy.model
        self.model.eval()
        self.policy_version = 0
        self.batch_size = int(inference_batch)
        self.timeout_seconds = float(inference_timeout_ms) / 1000.0
        self.requests: list[tuple[Any, bool]] = []
        self.promises: list[asyncio.Future[tuple[SampleResult, int]]] = []
        self.last_process_time = time.monotonic()
        self.inference_seconds = 0.0
        self.inference_batches = 0
        self.inference_requests = 0
        self.inference_latency_seconds = 0.0
        self.inference_completed_requests = 0
        self.background_task = asyncio.get_event_loop().create_task(self._batch_loop())
        self.background_task.add_done_callback(self._on_background_task_done)
        print(
            f"InferenceActor {actor_id}: policy loaded on {ray.get_gpu_ids()}, "
            f"dynamic_batch={self.batch_size}, timeout_ms={inference_timeout_ms}",
            flush=True,
        )

    def get_gpu_uuid(self) -> str:
        from openpi.shared.libero_rendering import gpu_uuid

        return gpu_uuid()

    async def request(
        self,
        observation: Any,
        deterministic: bool = False,
    ) -> tuple[SampleResult, int]:
        started_at = time.perf_counter()
        promise = asyncio.get_running_loop().create_future()
        self.requests.append((observation, deterministic))
        self.promises.append(promise)
        result = await promise
        self.inference_latency_seconds += time.perf_counter() - started_at
        self.inference_completed_requests += 1
        return result

    async def get_timing_stats(self) -> dict[str, float]:
        metrics = {
            "system/inference_busy_seconds": self.inference_seconds,
            "system/inference_batch_seconds_mean": self.inference_seconds / max(self.inference_batches, 1),
            "system/inference_seconds_per_action_chunk": self.inference_seconds / max(self.inference_requests, 1),
            "system/inference_request_latency_seconds_mean": self.inference_latency_seconds
            / max(self.inference_completed_requests, 1),
            "system/inference_batches": float(self.inference_batches),
            "system/inference_requests": float(self.inference_requests),
        }
        self.inference_seconds = 0.0
        self.inference_batches = 0
        self.inference_requests = 0
        self.inference_latency_seconds = 0.0
        self.inference_completed_requests = 0
        return metrics

    async def _batch_loop(self) -> None:
        while True:
            ready = self.requests and (
                len(self.requests) >= self.batch_size
                or time.monotonic() - self.last_process_time >= self.timeout_seconds
            )
            if not ready:
                await asyncio.sleep(0.0005)
                continue

            batch_count = min(len(self.requests), self.batch_size)
            requests = self.requests[:batch_count]
            promises = self.promises[:batch_count]
            del self.requests[:batch_count]
            del self.promises[:batch_count]
            self.last_process_time = time.monotonic()
            try:
                started_at = time.perf_counter()
                results = self._run_dynamic_batch(requests)
                self.inference_seconds += time.perf_counter() - started_at
                self.inference_batches += 1
                self.inference_requests += batch_count
                for promise, result in zip(promises, results, strict=True):
                    if not promise.done():
                        promise.set_result(result)
            except Exception as exc:
                for promise in promises:
                    if not promise.done():
                        promise.set_exception(exc)

    def _run_dynamic_batch(
        self,
        requests: list[tuple[Any, bool]],
    ) -> list[tuple[SampleResult, int]]:
        results: list[tuple[SampleResult, int] | None] = [None] * len(requests)
        policy_version = self.policy_version
        for deterministic in (False, True):
            request_indices = [index for index, (_, flag) in enumerate(requests) if bool(flag) == deterministic]
            if not request_indices:
                continue
            rollout = self.policy.sample([requests[index][0] for index in request_indices], deterministic)
            for sample, request_index in zip(rollout, request_indices, strict=True):
                results[request_index] = (sample, policy_version)
        if any(result is None for result in results):
            raise RuntimeError("Dynamic policy inference batch produced an incomplete result set")
        return [result for result in results if result is not None]

    @staticmethod
    def _on_background_task_done(task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            print(f"InferenceActor dynamic batch loop failed: {exception}", flush=True)

    async def value(self, observation: Any) -> float:
        return float(self.policy.predict_values([observation])[0].cpu().item())

    def receive_and_update_weights(self, group_name: str, policy_version: int) -> None:
        super().receive_and_update_weights(group_name)
        self.policy_version = policy_version

    def align_broadcast_dtypes(self, trainer_signature: list[tuple[str, str, tuple[int, ...], str]]) -> None:
        """Match inference parameter dtypes after DeepSpeed applies BF16 casting."""

        parameters = dict(self.model.named_parameters(recurse=True))
        for tensor_kind, name, shape, dtype_name in trainer_signature:
            if tensor_kind != "param":
                continue
            parameter = parameters.get(name)
            if parameter is None or tuple(parameter.shape) != tuple(shape):
                raise RuntimeError(f"Inference broadcast parameter does not match Trainer: {name}")
            dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Unsupported Trainer broadcast dtype: {dtype_name}")
            if parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype=dtype)

    def get_model_summary(self) -> dict[str, Any]:
        return {
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
            "trainable": sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad),
            "policy_version": self.policy_version,
        }
