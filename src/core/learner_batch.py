from typing import Any

import numpy as np

from accerl.core.math import compute_smdp_gae
from accerl.core.replay import SampledTrajectory
from accerl.core.trajectory import Trajectory


class LearnerBatchMixin:
    def _compute_gae(
        self,
        trajectory: Trajectory,
        values: np.ndarray | None = None,
        bootstrap_value: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected_values = trajectory.old_values if values is None else values
        selected_bootstrap = trajectory.bootstrap_value if bootstrap_value is None else bootstrap_value
        return compute_smdp_gae(
            trajectory.rewards,
            selected_values,
            trajectory.durations,
            bootstrap_value=selected_bootstrap,
            is_terminal=trajectory.is_terminal,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

    def _flatten_trajectories(self, samples: list[SampledTrajectory]) -> dict[str, Any]:
        trajectories = [sample.trajectory for sample in samples]
        observations: list[Any] = []
        private = {name: [] for name in trajectories[0].policy_data}
        arrays: dict[str, list[np.ndarray]] = {
            "policy_versions": [],
            "insert_times_ms": [],
            "advantages": [],
            "returns": [],
        }
        current_values: list[np.ndarray] | None = None
        current_bootstraps: list[float] | None = None
        if self.recompute_value:
            value_observations = [observation for trajectory in trajectories for observation in trajectory.observations]
            flat_values = self._compute_current_values(value_observations)
            current_values = []
            offset = 0
            for trajectory in trajectories:
                current_values.append(flat_values[offset : offset + trajectory.num_steps])
                offset += trajectory.num_steps

            bootstrap_observations = [
                trajectory.bootstrap_observation
                for trajectory in trajectories
                if not trajectory.is_terminal and trajectory.bootstrap_observation is not None
            ]
            flat_bootstraps = self._compute_current_values(bootstrap_observations)
            bootstrap_index = 0
            current_bootstraps = []
            for trajectory in trajectories:
                if trajectory.is_terminal:
                    current_bootstraps.append(0.0)
                elif trajectory.bootstrap_observation is not None:
                    current_bootstraps.append(float(flat_bootstraps[bootstrap_index]))
                    bootstrap_index += 1
                else:
                    current_bootstraps.append(float(trajectory.bootstrap_value))

        for trajectory_index, sample in enumerate(samples):
            trajectory = sample.trajectory
            indices = sample.indices
            values = None if current_values is None else current_values[trajectory_index]
            bootstrap = None if current_bootstraps is None else current_bootstraps[trajectory_index]
            advantages, returns = self._compute_gae(trajectory, values, bootstrap)
            observations.extend(trajectory.observations[index] for index in indices)
            for name, data in trajectory.policy_data.items():
                private[name].append(data[indices])
            arrays["policy_versions"].append(trajectory.policy_versions[indices])
            arrays["insert_times_ms"].append(trajectory.insert_times_ms[indices])
            arrays["advantages"].append(advantages[indices])
            arrays["returns"].append(returns[indices])

        if len(observations) != self.super_batch_size:
            raise RuntimeError(f"Expected {self.super_batch_size} replay samples, got {len(observations)}")
        flattened = {name: np.concatenate(values, axis=0) for name, values in arrays.items()}
        flattened["policy_data"] = {name: np.concatenate(values) for name, values in private.items()}
        flattened["observations"] = observations
        return flattened
