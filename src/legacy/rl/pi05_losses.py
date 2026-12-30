"""Compatibility imports for the original pi0.5 runner."""

from accerl.adapters.pi05.rl.pi05_losses import (
    PPOLossMode as PPOLossMode,
    PathLogprobReduceMode as PathLogprobReduceMode,
    Pi05PPOMetrics as Pi05PPOMetrics,
    expand_outer_advantage as expand_outer_advantage,
    compute_pi05_ppo_loss as compute_pi05_ppo_loss,
    _expand_mask as _expand_mask,
    _safe_ratio as _safe_ratio,
    _masked_mean as _masked_mean,
    _ppo_kl_estimate as _ppo_kl_estimate,
    _compute_element_ppo_loss as _compute_element_ppo_loss,
    _compute_path_ppo_loss as _compute_path_ppo_loss,
    _ratio_metrics as _ratio_metrics,
    compute_value_loss as compute_value_loss,
    compute_fm_anchor_loss as compute_fm_anchor_loss,
    compute_reference_kl_loss as compute_reference_kl_loss,
    compute_diagonal_gaussian_kl_loss as compute_diagonal_gaussian_kl_loss,
)
