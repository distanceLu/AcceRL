"""Canonical LIBERO benchmark specifications shared across launch, collection, and evaluation."""
from __future__ import annotations

from pathlib import Path

DEFAULT_BENCHMARK = 'libero_spatial'
SUPPORTED_BENCHMARKS = ('libero_spatial', 'libero_10')
SUPPORTED_PRETRAINED_POLICIES = ('default', 'trajall')
SITE_LIBERO10_POLICY = Path('/mnt/data/lcx1/dong/WEAVER/library/models/Openvla-oft-SFT-libero10-traj1')
SITE_LIBERO10_TRAJALL_POLICY = Path('/mnt/data/lcx1/dong/WEAVER/library/models/Openvla-oft-SFT-libero10-trajall')

BENCHMARK_SPECS = {
    'libero_spatial': {
        'n_tasks': 10,
        'states_per_task': 50,
        'benchmark_action_horizon': 220,
        'single_task_training_horizon': 150,
        'all_tasks_training_horizons': tuple([150] + [220] * 9),
        'default_all_tasks_budget': 1_000_000,
        'default_num_images_in_input': 2,
        'default_replay_capacity': 10_000,
        'default_unnorm_key': 'libero_spatial_no_noops',
        'uses_distilled_checkpoint2': True,
        'uses_spatial_reference_initial_policy': True,
        'tensorboard_task_prefix': 'Rollout/Spatial_Task_',
    },
    'libero_10': {
        'n_tasks': 10,
        'states_per_task': 50,
        'benchmark_action_horizon': 520,
        'single_task_training_horizon': 520,
        'all_tasks_training_horizons': tuple([520] * 10),
        'default_all_tasks_budget': 5_000_000,
        'default_num_images_in_input': 1,
        'default_replay_capacity': 20_000,
        'default_unnorm_key': 'libero_10_no_noops',
        'uses_distilled_checkpoint2': False,
        'uses_spatial_reference_initial_policy': False,
        'tensorboard_task_prefix': 'Rollout/Libero10_Task_',
    },
}

MAX_BENCHMARK_ACTION_HORIZON = max(spec['benchmark_action_horizon'] for spec in BENCHMARK_SPECS.values())


def benchmark_spec(name: str = DEFAULT_BENCHMARK) -> dict:
    if not isinstance(name, str) or name not in BENCHMARK_SPECS:
        raise ValueError(f'Unsupported LIBERO benchmark: {name!r} (expected one of {SUPPORTED_BENCHMARKS})')
    return BENCHMARK_SPECS[name]


def benchmark_action_horizon(name: str = DEFAULT_BENCHMARK) -> int:
    return int(benchmark_spec(name)['benchmark_action_horizon'])


def policy_asset_config(benchmark: str = DEFAULT_BENCHMARK, pretrained_policy: str = 'default') -> tuple[str, str]:
    """Return (settings key, checksum filename) for the requested LIBERO base policy."""
    benchmark_spec(benchmark)
    if not isinstance(pretrained_policy, str) or pretrained_policy not in SUPPORTED_PRETRAINED_POLICIES:
        raise ValueError(
            f'Unsupported pretrained policy: {pretrained_policy!r} (expected one of {SUPPORTED_PRETRAINED_POLICIES})'
        )
    if pretrained_policy == 'trajall':
        if benchmark != 'libero_10':
            raise ValueError('Pretrained policy trajall requires --benchmark libero_10')
        return 'policy_libero_10_trajall', 'libero_10-trajall-policy-checksums.json'
    if benchmark == DEFAULT_BENCHMARK:
        return 'policy', 'policy-checksums.json'
    return 'policy_libero_10', f'{benchmark}-policy-checksums.json'
