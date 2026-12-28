import numpy as np

from accerl.core.learner_batch import LearnerBatchMixin
from accerl.core.replay import ReplayBuffer
from accerl.core.trajectory import Trajectory


def test_backend_payload_survives_partial_replay_without_openpi():
    class Learner(LearnerBatchMixin):
        recompute_value = False
        gamma = 0.9
        gae_lambda = 0.8
        super_batch_size = 1

    replay = ReplayBuffer(capacity=1)
    replay.add_trajectory(Trajectory(
        observations=["first", "second"], policy_data={"toy_action": np.array([7, 8])},
        rewards=np.array([0, 1]), old_values=np.zeros(2), durations=np.array([2, 1]),
        bootstrap_value=0, bootstrap_observation=None, is_terminal=True,
        policy_versions=np.zeros(2), insert_times_ms=np.arange(2),
    ))
    for expected in (7, 8):
        samples = replay.sample_trajectories(1, 0, 1, 1)
        batch = Learner()._flatten_trajectories(samples)
        assert batch["policy_data"]["toy_action"].tolist() == [expected]
    assert replay.total_steps() == 0
