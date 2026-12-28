from collections import deque
from dataclasses import dataclass

import numpy as np

from accerl.core.trajectory import Trajectory


@dataclass
class ReplayEntry:
    trajectory: Trajectory
    available_indices: np.ndarray
    sample_uses: np.ndarray


@dataclass
class SampledTrajectory:
    # Retain the full trajectory for GAE, but train only on the selected steps.
    trajectory: Trajectory
    indices: np.ndarray


class EpisodeStats:
    def __init__(self, window_size: int = 100):
        self.returns = deque(maxlen=window_size)
        self.lengths = deque(maxlen=window_size)
        self.successes = deque(maxlen=window_size)
        self.total_episodes = 0
        self.total_env_steps = 0

    def add_episode(self, episode_return: float, episode_length: int, success: bool) -> None:
        self.returns.append(float(episode_return))
        self.lengths.append(int(episode_length))
        self.successes.append(float(success))
        self.total_episodes += 1
        self.total_env_steps += int(episode_length)

    def get_stats(self) -> dict[str, float]:
        return {
            "rollout/return_mean": float(np.mean(self.returns)) if self.returns else 0.0,
            "rollout/episode_length_mean": float(np.mean(self.lengths)) if self.lengths else 0.0,
            "rollout/success_rate": float(np.mean(self.successes)) if self.successes else 0.0,
            "rollout/total_episodes": float(self.total_episodes),
            "rollout/total_env_steps": float(self.total_env_steps),
        }


class ReplayBuffer:
    """Freshness-aware trajectory replay for asynchronous PPO."""

    def __init__(self, capacity: int):
        # Keep capacity in trajectories, matching ds_libero_ppo_discrete.py.
        self.trajectories: deque[ReplayEntry] = deque(maxlen=int(capacity))
        self.total_added = 0
        self.total_sampled = 0
        self.total_stale_discarded = 0

    def add_trajectory(self, trajectory: Trajectory) -> None:
        if trajectory.num_steps <= 0:
            return
        self.trajectories.append(
            ReplayEntry(
                trajectory=trajectory,
                available_indices=np.arange(trajectory.num_steps, dtype=np.int64),
                sample_uses=np.zeros(trajectory.num_steps, dtype=np.int64),
            )
        )
        self.total_added += 1

    def total_steps(self) -> int:
        return sum(len(entry.available_indices) for entry in self.trajectories)

    def size(self) -> int:
        return len(self.trajectories)

    def sample_trajectories(
        self,
        minimum_steps: int,
        current_policy_version: int,
        max_policy_lag: int,
        max_sample_reuse: int,
    ) -> list[SampledTrajectory]:
        """Select exactly the requested number of steps, with full GAE context."""
        if not self.trajectories:
            return []

        def is_fresh(entry: ReplayEntry) -> bool:
            if max_policy_lag <= 0:
                return True
            oldest_version = int(np.min(entry.trajectory.policy_versions[entry.available_indices]))
            return current_policy_version - oldest_version <= max_policy_lag

        fresh: list[ReplayEntry] = []
        for entry in self.trajectories:
            if is_fresh(entry):
                fresh.append(entry)
            else:
                self.total_stale_discarded += 1
        self.trajectories = deque(fresh, maxlen=self.trajectories.maxlen)
        if not fresh:
            return []

        selected: list[tuple[ReplayEntry, np.ndarray]] = []
        selected_steps = 0
        # Prefer newest data; random order is actively harmful when the learner
        # can update faster than rollout workers produce trajectories.
        candidates = sorted(
            fresh,
            key=lambda entry: int(np.max(entry.trajectory.insert_times_ms[entry.available_indices])),
            reverse=True,
        )
        for entry in candidates:
            indices = entry.available_indices[: minimum_steps - selected_steps]
            selected.append((entry, indices))
            selected_steps += len(indices)
            if selected_steps == minimum_steps:
                break
        if selected_steps < minimum_steps:
            return []

        # Commit usage only after a complete batch has been assembled.
        for entry, indices in selected:
            entry.sample_uses[indices] += 1
            self.total_sampled += 1
            if max_sample_reuse > 0:
                available = entry.available_indices
                entry.available_indices = available[entry.sample_uses[available] < max_sample_reuse]
        self.trajectories = deque(
            (entry for entry in self.trajectories if len(entry.available_indices) > 0),
            maxlen=self.trajectories.maxlen,
        )
        return [SampledTrajectory(entry.trajectory, indices) for entry, indices in selected]

    def get_stats(self) -> dict[str, float]:
        return {
            "replay/trajectories": float(len(self.trajectories)),
            "replay/outer_steps": float(self.total_steps()),
            "replay/total_added": float(self.total_added),
            "replay/total_sampled": float(self.total_sampled),
            "replay/stale_discarded": float(self.total_stale_discarded),
        }
