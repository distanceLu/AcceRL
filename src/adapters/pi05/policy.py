import torch

from accerl.core.interfaces import SampleResult, LossOutput
from accerl.adapters.pi05.objective import loss_terms
from accerl.adapters.pi05.adapter import trainable_state_dict

from accerl.adapters.pi05.adapter import (
    build_pi05_actor_critic, prepare_inputs_batch, run_rollout_forward,
    run_training_forward, split_parameter_groups,
)


class Pi05Policy:
    def __init__(self, config, device, loss_options):
        self.loss_options = loss_options
        self.io, self.model, self.mdp = build_pi05_actor_critic(config, device=device)
        self.dtype = config.compute_dtype

    @torch.no_grad()
    def sample(self, observations, deterministic=False):
        batch = prepare_inputs_batch(self.io, observations)
        output = run_rollout_forward(self.mdp, batch, deterministic=deterministic, return_values=not deterministic, torch_dtype=self.dtype)
        results = []
        for index in range(len(observations)):
            payload = {} if deterministic else {
                "chains": output.chains[index].cpu().float().numpy(),
                "old_logprobs": output.denoise_logprobs[index].cpu().float().numpy(),
                "old_means": output.denoise_means[index].cpu().float().numpy(),
                "old_stds": output.denoise_stds[index].cpu().float().numpy(),
                "denoise_timesteps": output.denoise_timesteps[index].cpu().float().numpy(),
                "denoise_indices": output.denoise_indices[index].cpu().numpy(),
                "old_velocities": output.velocities[index].cpu().float().numpy(),
                }
            value = 0.0 if deterministic else output.values[index].item()
            results.append(SampleResult(output.actions[index].detach().float().cpu().numpy(), value, payload))
        return results

    @torch.no_grad()
    def predict_values(self, observations):
        return self.mdp.compute_value(prepare_inputs_batch(self.io, observations))

    def evaluate_saved(self, observations, payload):
        batch = prepare_inputs_batch(self.io, observations)
        return run_training_forward(
            self.mdp, batch, chains=payload["chains"], denoise_indices=payload["denoise_indices"],
            denoise_timesteps=payload["denoise_timesteps"], torch_dtype=self.dtype,
        )

    def parameter_groups(self, policy_lr, value_lr):
        return split_parameter_groups(self.model, policy_lr, value_lr)

    def ppo_loss(self, batch):
        payload = batch.policy_data
        current = self.evaluate_saved(batch.observations, payload)
        old = [torch.as_tensor(payload[name], device=batch.advantages.device)
               for name in ("old_logprobs", "old_means", "old_stds")]
        total, policy, value, kl, entropy, metrics = loss_terms(
            current, *old, batch.advantages, batch.returns, **self.loss_options
        )
        return LossOutput(total, {
            "loss/policy": policy.detach().item(), "loss/value": value.detach().item(),
            "loss/behavior_kl": kl.detach().item(), "policy/entropy": entropy.detach().item(),
            "policy/approx_kl": metrics.approx_kl.detach().item(),
            "policy/clip_fraction": metrics.clip_fraction.detach().item(),
            "policy/ratio_mean": metrics.ratio_mean.detach().item(),
        })

    def sync_tensors(self):
        return sorted((name, param) for name, param in self.model.named_parameters() if param.requires_grad), []

    def export_weights(self):
        return trainable_state_dict(self.model)

    def load_weights(self, state, *, full=False):
        if not full and set(state) != {name for name, param in self.model.named_parameters() if param.requires_grad}:
            raise ValueError("Checkpoint does not match the configured trainable scope")
        self.model.load_state_dict(state, strict=full)
