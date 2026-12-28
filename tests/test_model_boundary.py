import numpy as np
import torch

from accerl.core.interfaces import LossOutput
from accerl.runtime.trainer import TrainerActor


def test_discrete_backend_updates_without_gaussian_payload():
    class Policy:
        def __init__(self):
            self.model = torch.nn.Linear(2, 2)
        def ppo_loss(self, batch):
            assert set(batch.policy_data) == {"token", "old"}
            logits = self.model(torch.tensor(np.stack(batch.observations)))
            current = torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(batch.policy_data["token"]))
            ratio = (current - torch.tensor(batch.policy_data["old"])).exp()
            loss = -torch.minimum(ratio * batch.advantages, ratio.clamp(.8, 1.2) * batch.advantages).mean()
            return LossOutput(loss, {})

    policy = Policy()
    trainer = object.__new__(TrainerActor.__ray_metadata__.modified_class)
    trainer.policy = policy
    trainer.base_model = policy.model
    optimizer = torch.optim.SGD(policy.model.parameters(), lr=.1)
    class Engine:
        def is_gradient_accumulation_boundary(self): return True
        def backward(self, loss): loss.backward()
        def step(self): optimizer.step()
    trainer.model = Engine()
    trainer.global_step = trainer.policy_version = 0
    trainer.train_batch_size = 2
    trainer._update_learning_rates = lambda: {}
    observations = np.eye(2, dtype=np.float32)
    tokens = np.array([0, 1])
    with torch.no_grad():
        old = torch.distributions.Categorical(logits=policy.model(torch.from_numpy(observations))).log_prob(torch.from_numpy(tokens))
    before = policy.model.weight.detach().clone()
    metrics = trainer._train_super_batch(dict(observations=observations, returns=np.zeros(2),
        advantages=np.array([0., 1.]), policy_versions=np.zeros(2), insert_times_ms=np.zeros(2),
        policy_data={"token": tokens, "old": old.numpy()}))
    assert trainer.global_step == trainer.policy_version == 1
    assert "loss/total" in metrics and not torch.equal(before, policy.model.weight)
