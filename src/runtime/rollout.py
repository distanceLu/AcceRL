from __future__ import annotations

import time
import traceback
from typing import Any

import numpy as np
import ray

from accerl.core.interfaces import BackendSpec
from accerl.core.trajectory import Trajectory
from accerl.envs.libero import make_env, reset_env, step_env


@ray.remote
class RolloutWorkerActor:
    def __init__(
        self,
        inference_actor: Any,
        replay_buffer: Any,
        stats_actor: Any,
        worker_id: int,
        cfg: BackendSpec,
        benchmark: str,
        libero_repo_dir: str,
        action_chunk_steps: int,
        task_id: int,
        rollout_local_buf: int,
        max_episode_steps: int,
        gamma: float,
        seed: int,
        libero_hard_reset: bool,
        reset_timeout_seconds: float,
        rollout_request_timeout_seconds: float,
    ):
        self.inference_actor = inference_actor
        self.replay_buffer = replay_buffer
        self.stats_actor = stats_actor
        self.worker_id = worker_id
        self.cfg = cfg
        self.rollout_local_buf = rollout_local_buf
        self.max_episode_steps = max_episode_steps
        self.gamma = gamma
        self.reset_timeout_seconds = reset_timeout_seconds
        self.rollout_request_timeout_seconds = rollout_request_timeout_seconds
        self.io = cfg.backend().build_io(cfg.options)
        self.action_chunk_steps = action_chunk_steps
        self.env, self.task_description = make_env(libero_repo_dir,
            task_suite_name=benchmark,
            task_id=task_id,
            seed=seed + worker_id,
            cycle_init_states=True,
            hard_reset=libero_hard_reset,
        )

    def get_renderer_info(self) -> dict:
        return self.env.renderer_info

    def run(self) -> None:
        try:
            self._run_rollouts()
        except Exception:
            print(f"RolloutWorker {self.worker_id} failed:\n{traceback.format_exc()}", flush=True)
            raise

    def _run_rollouts(self) -> None:
        np.random.seed(self.worker_id)
        while True:
            observation = reset_env(self.env, self.reset_timeout_seconds)
            episode_return = 0.0
            episode_length = 0
            success = False
            segment: list[dict[str, Any]] = []

            while episode_length < self.max_episode_steps:
                model_observation = self.io.encode(observation, self.task_description)
                sample, policy_version = ray.get(
                    self.inference_actor.request.remote(model_observation, False),
                    timeout=self.rollout_request_timeout_seconds,
                )
                env_actions = self.io.decode(sample.action, observation, self.action_chunk_steps)

                discounted_chunk_reward = 0.0
                raw_chunk_reward = 0.0
                terminated = False
                truncated = False
                duration = 0
                next_observation = observation
                for env_action in env_actions:
                    next_observation, reward, terminated, truncated, info = step_env(self.env, env_action)
                    discounted_chunk_reward += (self.gamma**duration) * reward
                    raw_chunk_reward += reward
                    duration += 1
                    episode_length += 1
                    success = success or bool(info.get("success", reward > 0.0))
                    if terminated or truncated or episode_length >= self.max_episode_steps:
                        break

                episode_return += raw_chunk_reward
                segment.append(
                    {
                        "observation": model_observation,
                        "policy_data": sample.policy_data,
                        "reward": discounted_chunk_reward,
                        "old_value": sample.value,
                        "duration": duration,
                        "policy_version": policy_version,
                        "insert_time_ms": int(time.time() * 1000),
                    }
                )
                observation = next_observation
                episode_done = terminated or truncated or episode_length >= self.max_episode_steps

                if episode_done:
                    # True termination has no bootstrap. Gym truncation and
                    # our time limit remain valid MDP states and must bootstrap.
                    is_terminal = bool(terminated)
                    bootstrap_observation = None
                    bootstrap_value = 0.0
                    if not is_terminal:
                        bootstrap_observation = self.io.encode(next_observation, self.task_description)
                        bootstrap_value = ray.get(
                            self.inference_actor.value.remote(bootstrap_observation),
                            timeout=self.rollout_request_timeout_seconds,
                        )
                    self.replay_buffer.add_trajectory.remote(
                        _pack_trajectory(
                            segment,
                            bootstrap_value=bootstrap_value,
                            bootstrap_observation=bootstrap_observation,
                            is_terminal=is_terminal,
                        )
                    )
                    segment = []
                elif len(segment) == self.rollout_local_buf + 1:
                    # Match the original AcceRL overlap rule: the newest sample's
                    # rollout value bootstraps the preceding segment, then that
                    # sample is retained as the first item of the next segment.
                    bootstrap_value = float(segment[-1]["old_value"])
                    self.replay_buffer.add_trajectory.remote(
                        _pack_trajectory(
                            segment[:-1],
                            bootstrap_value=bootstrap_value,
                            bootstrap_observation=segment[-1]["observation"],
                            is_terminal=False,
                        )
                    )
                    segment = [segment[-1]]

                if episode_done:
                    break

            self.stats_actor.add_episode.remote(episode_return, episode_length, success)


def _pack_trajectory(
    segment: list[dict[str, Any]],
    bootstrap_value: float,
    bootstrap_observation: Any | None,
    is_terminal: bool,
) -> Trajectory:
    return Trajectory(
        observations=[item["observation"] for item in segment],
        policy_data={name: np.stack([item["policy_data"][name] for item in segment])
                     for name in segment[0]["policy_data"]},
        rewards=np.asarray([item["reward"] for item in segment], dtype=np.float32),
        old_values=np.asarray([item["old_value"] for item in segment], dtype=np.float32),
        durations=np.asarray([item["duration"] for item in segment], dtype=np.int64),
        bootstrap_value=float(bootstrap_value),
        bootstrap_observation=bootstrap_observation,
        is_terminal=bool(is_terminal),
        policy_versions=np.asarray([item["policy_version"] for item in segment], dtype=np.int64),
        insert_times_ms=np.asarray([item["insert_time_ms"] for item in segment], dtype=np.int64),
    )
