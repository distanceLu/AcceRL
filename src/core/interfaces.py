from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol

import numpy as np
import torch


@dataclass
class SampleResult:
    action: Any
    value: float
    policy_data: dict[str, np.ndarray]


@dataclass
class TrainBatch:
    observations: list
    policy_data: dict
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass
class LossOutput:
    loss: torch.Tensor
    metrics: dict[str, float]


@dataclass
class BackendSpec:
    factory: str
    options: dict

    def backend(self):
        module, name = self.factory.split(":")
        return getattr(import_module(module), name)()


class PolicyIO(Protocol):
    def encode(self, observation, prompt): ...
    def decode(self, action, observation, horizon): ...


class PPOPolicy(Protocol):
    model: torch.nn.Module
    def sample(self, observations, deterministic=False) -> list[SampleResult]: ...
    def predict_values(self, observations) -> torch.Tensor: ...
    def ppo_loss(self, batch: TrainBatch) -> LossOutput: ...
    def parameter_groups(self, policy_lr, value_lr): ...
    def sync_tensors(self): ...
    def export_weights(self): ...
    def load_weights(self, state, *, full=False): ...


class BackendFactory(Protocol):
    def build_io(self, options) -> PolicyIO: ...
    def build_policy(self, options, role, device) -> PPOPolicy: ...
    def add_arguments(self, parser): ...
    def options(self, args) -> dict: ...
