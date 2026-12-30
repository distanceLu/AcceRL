from accerl.adapters.pi05.rl.pi05_denoising import normal_entropy
from accerl.adapters.pi05.rl.pi05_losses import compute_diagonal_gaussian_kl_loss
from accerl.adapters.pi05.rl.pi05_losses import compute_pi05_ppo_loss
from accerl.adapters.pi05.rl.pi05_losses import compute_value_loss


def loss_terms(recomputed, old_logprobs, old_means, old_stds, advantages, returns, *, clip_eps,
               log_ratio_clip, path_logprob_reduce, value_coef, entropy_coef, kl_coef):
    entropy = normal_entropy(recomputed.stds)
    policy_loss, ppo_metrics = compute_pi05_ppo_loss(
        new_logprobs=recomputed.logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        clip_eps=clip_eps,
        normalize_advantages=False,
        entropy=entropy,
        mode="path",
        log_ratio_clip=log_ratio_clip,
        path_logprob_reduce=path_logprob_reduce,
    )
    value_loss = compute_value_loss(recomputed.values, returns)
    behavior_kl = compute_diagonal_gaussian_kl_loss(
        old_means=old_means,
        old_stds=old_stds,
        new_means=recomputed.means,
        new_stds=recomputed.stds,
    )
    entropy_mean = entropy.float().mean()
    total_loss = (
        policy_loss
        + value_coef * value_loss
        - entropy_coef * entropy_mean
        + kl_coef * behavior_kl
    )

    return total_loss, policy_loss, value_loss, behavior_kl, entropy_mean, ppo_metrics
