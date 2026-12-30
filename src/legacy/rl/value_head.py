"""Compatibility imports for the original pi0.5 runner."""

from accerl.adapters.pi05.rl.value_head import (
    Pi05ValueHeadConfig as Pi05ValueHeadConfig,
    Pi05ValueHead as Pi05ValueHead,
    attach_pi05_value_head as attach_pi05_value_head,
    pool_prefix_hidden_states as pool_prefix_hidden_states,
    _make_activation as _make_activation,
    _infer_prefix_hidden_dim as _infer_prefix_hidden_dim,
)
