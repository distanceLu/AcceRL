from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Trajectory:
    """A sequence of outer-MDP transitions and their backend payloads."""

    observations: list[Any]
    policy_data: dict[str, np.ndarray]
    rewards: np.ndarray
    old_values: np.ndarray
    durations: np.ndarray
    bootstrap_value: float
    bootstrap_observation: Any | None
    is_terminal: bool
    policy_versions: np.ndarray
    insert_times_ms: np.ndarray

    @property
    def num_steps(self) -> int:
        return len(self.rewards)
