"""Canonical LIBERO benchmark specifications shared across launch, collection, and evaluation."""
from __future__ import annotations

from pathlib import Path

DEFAULT_BENCHMARK = 'libero_spatial'
SUPPORTED_BENCHMARKS = ('libero_spatial', 'libero_10')
SITE_LIBERO10_POLICY = Path('/mnt/data/lcx1/dong/WEAVER/library/models/Openvla-oft-SFT-libero10-traj1')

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
