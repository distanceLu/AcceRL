from __future__ import annotations

import numpy as np
import pytest
import torch

from accerl.legacy.AcceRL_run.accerl_math import compute_smdp_gae  # noqa: E402
from accerl.legacy.AcceRL_run.accerl_math import warmup_cosine_lr_scale  # noqa: E402
from accerl.legacy.AcceRL_run.ds_libero_ppo_pi05 import InferenceActor  # noqa: E402
from accerl.legacy.AcceRL_run.ds_libero_ppo_pi05 import ReplayBufferActor  # noqa: E402
from accerl.legacy.AcceRL_run.ds_libero_ppo_pi05 import TrainerActor  # noqa: E402
from accerl.legacy.AcceRL_run.ds_libero_ppo_pi05 import Trajectory  # noqa: E402
from accerl.legacy.AcceRL_run.pi05_ds_com import InferenceActorCom  # noqa: E402

from accerl.legacy.rl.pi05_losses import compute_diagonal_gaussian_kl_loss  # noqa: E402


def _trajectory(version: int, timestamp: int, steps: int = 2) -> Trajectory:
    scalar = np.zeros((steps, 1), dtype=np.float32)
    return Trajectory(
        observations=[None] * steps,
        chains=scalar.copy(),
        old_logprobs=scalar.copy(),
        old_means=scalar.copy(),
        old_stds=np.ones_like(scalar),
        denoise_timesteps=scalar.copy(),
        denoise_indices=np.zeros((steps, 1), dtype=np.int64),
        old_velocities=scalar.copy(),
        rewards=np.zeros(steps, dtype=np.float32),
        old_values=np.zeros(steps, dtype=np.float32),
        durations=np.ones(steps, dtype=np.int64),
        bootstrap_value=0.0,
        bootstrap_observation=None,
        is_terminal=True,
        policy_versions=np.full(steps, version, dtype=np.int64),
        insert_times_ms=np.full(steps, timestamp, dtype=np.int64),
    )


def test_smdp_gae_uses_duration_and_bootstrap() -> None:
    advantages, returns = compute_smdp_gae(
        rewards=np.array([1.0, 2.0], dtype=np.float32),
        values=np.array([0.5, 0.25], dtype=np.float32),
        durations=np.array([2, 1], dtype=np.int64),
        bootstrap_value=0.75,
        is_terminal=False,
        gamma=0.9,
        gae_lambda=0.8,
    )

    last_delta = 2.0 + 0.9 * 0.75 - 0.25
    first_delta = 1.0 + 0.9**2 * 0.25 - 0.5
    expected_first = first_delta + (0.9 * 0.8) ** 2 * last_delta
    np.testing.assert_allclose(advantages, [expected_first, last_delta], rtol=1e-6)
    np.testing.assert_allclose(returns, advantages + np.array([0.5, 0.25]), rtol=1e-6)


def test_terminal_gae_ignores_bootstrap() -> None:
    advantages, _ = compute_smdp_gae(
        rewards=np.array([1.0], dtype=np.float32),
        values=np.array([0.4], dtype=np.float32),
        durations=np.array([1], dtype=np.int64),
        bootstrap_value=100.0,
        is_terminal=True,
        gamma=0.99,
        gae_lambda=0.95,
    )
    np.testing.assert_allclose(advantages, [0.6])


def test_warmup_cosine_schedule_boundaries() -> None:
    assert warmup_cosine_lr_scale(0, 10, 100) == 0.0
    assert warmup_cosine_lr_scale(5, 10, 100) == 0.5
    assert warmup_cosine_lr_scale(10, 10, 100) == 1.0
    assert warmup_cosine_lr_scale(100, 10, 100) == pytest.approx(0.0)


def test_diagonal_gaussian_kl_is_exact_and_differentiable() -> None:
    old_means = torch.tensor([0.0, 1.0])
    old_stds = torch.tensor([1.0, 2.0])
    new_means = torch.tensor([1.0, 1.0], requires_grad=True)
    new_stds = torch.tensor([1.0, 1.0], requires_grad=True)

    loss = compute_diagonal_gaussian_kl_loss(old_means, old_stds, new_means, new_stds)
    expected = torch.tensor([0.5, -torch.log(torch.tensor(2.0)) + 1.5]).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert new_means.grad is not None
    assert new_stds.grad is not None


def test_diagonal_gaussian_kl_zero_for_identical_policies() -> None:
    means = torch.randn(2, 3, 4)
    stds = torch.rand(2, 3, 4) + 0.1
    loss = compute_diagonal_gaussian_kl_loss(means, stds, means, stds)
    torch.testing.assert_close(loss, torch.zeros(()))


def test_replay_discards_stale_and_consumes_selected_trajectory() -> None:
    replay_class = ReplayBufferActor.__ray_metadata__.modified_class
    replay = replay_class(10)
    replay.add_trajectory(_trajectory(version=0, timestamp=1))
    replay.add_trajectory(_trajectory(version=9, timestamp=2))

    selected = replay.sample_trajectories(
        minimum_steps=2,
        current_policy_version=10,
        max_policy_lag=8,
        max_sample_reuse=1,
    )

    assert [int(item.trajectory.policy_versions[item.indices[0]]) for item in selected] == [9]
    assert replay.size() == 0
    assert replay.get_stats()["replay/stale_discarded"] == 1.0


def test_replay_honors_bounded_reuse() -> None:
    replay_class = ReplayBufferActor.__ray_metadata__.modified_class
    replay = replay_class(10)
    replay.add_trajectory(_trajectory(version=3, timestamp=1))

    first = replay.sample_trajectories(2, 3, 1, 2)
    second = replay.sample_trajectories(2, 3, 1, 2)

    assert len(first) == len(second) == 1
    assert replay.size() == 0


def test_replay_retains_unused_steps_and_preserves_full_trajectory_gae() -> None:
    replay = ReplayBufferActor.__ray_metadata__.modified_class(10)
    newest = _trajectory(version=3, timestamp=3, steps=8)
    middle = _trajectory(version=3, timestamp=2, steps=7)
    oldest = _trajectory(version=3, timestamp=1, steps=8)
    oldest.observations = list(range(8))
    oldest.chains[:, 0] = np.arange(8)
    oldest.rewards[-1] = 1.0
    for trajectory in (newest, middle, oldest):
        replay.add_trajectory(trajectory)

    first = replay.sample_trajectories(16, 3, 8, 1)
    assert [len(sample.indices) for sample in first] == [8, 7, 1]
    assert replay.size() == 1
    assert replay.total_steps() == 7

    trainer = object.__new__(TrainerActor.__ray_metadata__.modified_class)
    trainer.super_batch_size = 16
    trainer.recompute_value = False
    trainer.gamma = 0.99
    trainer.gae_lambda = 0.95
    batch = trainer._flatten_trajectories(first)
    assert len(batch["observations"]) == 16
    assert batch["observations"][-1] == 0
    assert batch["advantages"][-1] == pytest.approx((0.99 * 0.95) ** 7)

    # An incomplete batch must not consume any remaining samples.
    assert replay.sample_trajectories(16, 3, 8, 1) == []
    assert replay.total_steps() == 7

    second = replay.sample_trajectories(7, 3, 8, 1)
    np.testing.assert_array_equal(second[0].indices, np.arange(1, 8))
    trainer.super_batch_size = 7
    batch = trainer._flatten_trajectories(second)
    assert batch["observations"] == list(range(1, 8))
    np.testing.assert_array_equal(batch["chains"][:, 0], np.arange(1, 8))
    assert batch["advantages"][-1] == pytest.approx(1.0)
    assert replay.size() == 0


def test_partial_replay_reuse_is_counted_per_step() -> None:
    replay = ReplayBufferActor.__ray_metadata__.modified_class(10)
    replay.add_trajectory(_trajectory(version=3, timestamp=1, steps=3))

    for expected in ([0, 1], [0, 1], [2], [2]):
        sampled = replay.sample_trajectories(len(expected), 3, 8, 2)
        np.testing.assert_array_equal(sampled[0].indices, expected)
    assert replay.total_steps() == 0


def test_partial_replay_gae_uses_recomputed_values_and_bootstrap() -> None:
    replay = ReplayBufferActor.__ray_metadata__.modified_class(1)
    trajectory = _trajectory(version=3, timestamp=1, steps=3)
    trajectory.observations = [0.1, 0.2, 0.3]
    trajectory.rewards[:] = [0.0, 1.0, 0.0]
    trajectory.durations[:] = [1, 3, 2]
    trajectory.bootstrap_observation = 0.4
    trajectory.is_terminal = False
    replay.add_trajectory(trajectory)

    trainer = object.__new__(TrainerActor.__ray_metadata__.modified_class)
    trainer.super_batch_size = 1
    trainer.recompute_value = True
    trainer.gamma = 0.9
    trainer.gae_lambda = 0.8
    trainer._compute_current_values = lambda observations: np.asarray(observations, dtype=np.float32)
    expected_advantages, expected_returns = compute_smdp_gae(
        trajectory.rewards,
        np.array([0.1, 0.2, 0.3], dtype=np.float32),
        trajectory.durations,
        bootstrap_value=0.4,
        is_terminal=False,
        gamma=0.9,
        gae_lambda=0.8,
    )

    for index in range(3):
        samples = replay.sample_trajectories(1, 3, 8, 1)
        batch = trainer._flatten_trajectories(samples)
        assert batch["observations"] == [trajectory.observations[index]]
        np.testing.assert_allclose(batch["advantages"], expected_advantages[index : index + 1], rtol=1e-6)
        np.testing.assert_allclose(batch["returns"], expected_returns[index : index + 1], rtol=1e-6)
    assert replay.total_steps() == 0


def test_replay_retains_fresh_remainder_after_old_step_is_consumed() -> None:
    replay = ReplayBufferActor.__ray_metadata__.modified_class(10)
    trajectory = _trajectory(version=0, timestamp=1, steps=2)
    trajectory.policy_versions[:] = [0, 8]
    replay.add_trajectory(trajectory)

    first = replay.sample_trajectories(1, 8, 8, 1)
    np.testing.assert_array_equal(first[0].indices, [0])
    second = replay.sample_trajectories(1, 9, 8, 1)
    np.testing.assert_array_equal(second[0].indices, [1])
    assert replay.get_stats()["replay/stale_discarded"] == 0.0


def test_inference_policy_version_matches_synced_trainer_version(monkeypatch) -> None:
    inference = object.__new__(InferenceActor.__ray_metadata__.modified_class)
    inference.policy_version = 0
    monkeypatch.setattr(InferenceActorCom, "receive_and_update_weights", lambda self, group_name: None)

    for version in (0, 1, 2, 2, 10):
        inference.receive_and_update_weights("test", version)
        assert inference.policy_version == version

    def failed_sync(self, group_name):
        raise RuntimeError("broadcast failed")

    monkeypatch.setattr(InferenceActorCom, "receive_and_update_weights", failed_sync)
    with pytest.raises(RuntimeError, match="broadcast failed"):
        inference.receive_and_update_weights("test", 11)
    assert inference.policy_version == 10
