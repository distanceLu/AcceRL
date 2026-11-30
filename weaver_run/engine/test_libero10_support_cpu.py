"""CPU-only unit tests for LIBERO-10 multi-task training, launch, and frozen evaluation."""
import argparse
import copy
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ENGINE = Path(__file__).resolve().parent
WEAVER_RUN = ENGINE.parent
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
if str(WEAVER_RUN) not in sys.path:
    sys.path.insert(0, str(WEAVER_RUN))
if str(WEAVER_RUN / 'reference_site' / 'parallel_eval') not in sys.path:
    sys.path.insert(0, str(WEAVER_RUN / 'reference_site' / 'parallel_eval'))
if str(WEAVER_RUN / 'reference_site' / 'queue_wrapper') not in sys.path:
    sys.path.insert(0, str(WEAVER_RUN / 'reference_site' / 'queue_wrapper'))

if os.name != 'posix':
    sys.modules.setdefault('fcntl', types.SimpleNamespace())

import launch
from frozen_policy_eval import CHECKPOINT_FORMAT, PROTOCOL, make_plan, summarize, validate_checkpoint_payload, validate_row
from initial_state_env import SpatialTrainingEnvs, set_real_training_action_horizon
from libero_benchmark import benchmark_action_horizon, benchmark_spec
from pipeline_budget import PipelineBudgetConfig
from real_collection import RealCollectionCoordinator
import plan_contract
import training_entry as training
from reference_site import cli as site


class FakeLibero10Suite:
    n_tasks = 10

    def get_task_init_states(self, task):
        dims = [123, 47, 51, 84, 45, 71, 63, 101, 58, 77]
        return np.arange(50 * dims[task], dtype=np.float32).reshape(50, dims[task]) + task

    def get_task(self, task):
        return types.SimpleNamespace(name=f'libero10-task-{task}')


class FakeLibero10Env:
    benchmark_name = 'libero_10'
    num_steps_wait = 10

    def __init__(self, task_id, suite):
        self.task_id = task_id
        self.task = suite.get_task(task_id)
        self.task_description = f'libero10 instruction {task_id}'
        self.initial_states = suite.get_task_init_states(task_id)
        self.max_episode_steps = 520
        self.env = types.SimpleNamespace(seed=lambda seed: None)
        self.closed = False

    def reset(self, seed):
        return self.initial_states[self.episode_idx], {}

    def close(self):
        self.closed = True


class Libero10SupportTests(unittest.TestCase):
    def test_benchmark_specs_preserve_spatial_and_configure_libero10(self):
        self.assertEqual(benchmark_action_horizon('libero_spatial'), 220)
        self.assertEqual(benchmark_action_horizon('libero_10'), 520)
        l10 = benchmark_spec('libero_10')
        self.assertEqual(l10['default_num_images_in_input'], 1)
        self.assertEqual(l10['default_all_tasks_budget'], 5_000_000)
        self.assertEqual(l10['default_replay_capacity'], 20_000)
        self.assertEqual(l10['all_tasks_training_horizons'], (520,) * 10)
        self.assertFalse(l10['uses_distilled_checkpoint2'])
        self.assertFalse(l10['uses_spatial_reference_initial_policy'])

    def test_libero10_ten_task_collection_and_520_horizon_accounting(self):
        suite = FakeLibero10Suite()
        first = FakeLibero10Env(0, suite)
        set_real_training_action_horizon(first, 520)
        horizons = [520] * 10
        scenes = SpatialTrainingEnvs(first, suite, lambda t: FakeLibero10Env(t, suite), horizons)
        self.assertEqual(scenes.pool['task_suite'], 'libero_10')
        self.assertEqual(scenes.pool['max_action_steps'], 520)
        self.assertEqual(scenes.pool['benchmark_action_horizon'], 520)
        cfg = PipelineBudgetConfig(
            model_free=True, real_workers=12, max_real_in_flight=12,
            imagination_workers=0, max_imagine_in_flight=0,
            initial_state_enabled=True, initial_state_count=500,
            real_env_step_budget=5_000_000,
            real_training_action_horizon=520,
            real_training_action_horizons_by_task=horizons,
        )
        with patch.dict(os.environ, {}, clear=True):
            owner = RealCollectionCoordinator(cfg)
            lease = owner.acquire_real('w0', scenes.pool)
            self.assertEqual(lease['initial_state']['reserved_env_steps'], 530)
            obs, info = scenes.reset(lease['initial_state'])
            self.assertEqual(info['task_suite'], 'libero_10')
            self.assertEqual(info['benchmark_action_horizon'], 520)
            self.assertEqual(info['task_action_horizon'], 520)
            owner.finish_real_episode(lease['token'], dict(
                episode_id='l10-ep-0',
                metadata=dict(info, action_steps=412, success=True, termination_reason='success'),
            ))
            self.assertEqual(owner.pipeline_status()['initial_states']['consumed_env_steps'], 422)

    def test_libero10_frozen_eval_plan_and_parallel_contract(self):
        names = ['vla.lora_A.weight', 'vla.lm_head.weight', 'attn_pool.0.weight',
                 'value_head.0.weight', 'proprio_projector.linear.weight']
        payload = {
            'format': CHECKPOINT_FORMAT,
            'manifest': {
                'format': CHECKPOINT_FORMAT, 'weights_only': True, 'steps': {'policy': 10},
                'tensor_counts': {'policy': len(names)},
                'metadata': {
                    'run_id': 'l10_run',
                    'args': {
                        'pretrained_checkpoint': '/weights/l10', 'checkpoint2': None,
                        'benchmark': 'libero_10', 'num_images_in_input': 1,
                        'use_proprio': False, 'use_bf16': True,
                    },
                },
            },
            'models': {'policy': {'state_dict': dict.fromkeys(names, 'p'),
                                  'trainable_names': names, 'full_state': False}},
        }
        meta = validate_checkpoint_payload(payload)
        ckpts = [{'name': n, 'path': f'/{n}.pt', 'sha256': c * 64, 'metadata': copy.deepcopy(meta)}
                 for n, c in (('baseline', 'a'), ('final', 'b'))]
        plan = make_plan(ckpts, modes=('greedy', 'stochastic'), all_spatial_tasks=True, benchmark='libero_10')
        self.assertEqual(plan['task_suite'], 'libero_10')
        self.assertEqual(plan['horizon_action_steps'], 520)
        self.assertEqual(plan['expected_episode_records'], 2000)
        plan_contract.check_plan(plan)
        shards = plan_contract.make_shards(plan)
        plan_contract.validate_shards(plan, shards)
        case = plan['cases'][0]
        row = {
            'protocol': PROTOCOL, 'plan_sha256': plan['sha256'], 'checkpoint': 'final',
            'checkpoint_sha256': ckpts[1]['sha256'], 'policy_version': 10,
            **case, 'initial_state_hash': '%064x' % case['initial_state_id'],
            'success': False, 'steps': 520, 'episode_return': 0.0, 'termination': 'horizon',
        }
        validate_row(row, plan)
        with self.assertRaises(ValueError):
            validate_row(dict(row, steps=521), plan)
        summary = summarize(plan, [row])
        self.assertNotIn('successes_by_150_actions', summary['groups']['final:greedy'])

    def test_libero10_launch_queue_and_driver_propagation(self):
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        parsed = parser.parse_args(['--benchmark', 'libero_10', '--all-tasks', '--real-env-step-budget', '4000000'])
        self.assertEqual(parsed.benchmark, 'libero_10')
        self.assertTrue(parsed.all_spatial_tasks)
        self.assertEqual(parsed.real_env_step_budget, 4_000_000)

        rollout = launch.rollout_options(
            True, real_workers=12, no_micro_cache_trim=True, rollout_inventory_gate=True,
            trajectory_jit=True, real_sampling='uniform_blocks',
            compile_action_inference=True, trainer_mps_percent=95,
            trainer_compile='on', all_spatial_tasks=True, fp8_base_linear=True,
            benchmark='libero_10',
        )
        self.assertEqual(rollout['benchmark'], 'libero_10')
        self.assertNotIn('real_env_step_budget', rollout)
        flags = launch.rollout_arguments(**rollout)
        self.assertIn('--benchmark', flags)
        self.assertEqual(flags[flags.index('--benchmark') + 1], 'libero_10')

        pipeline = launch.effective_pipeline(True, real_workers=12, all_spatial_tasks=True, benchmark='libero_10')
        self.assertEqual(pipeline['initial_state_count'], 500)
        self.assertEqual(pipeline['real_env_step_budget'], 5_000_000)
        self.assertEqual(pipeline['real_training_action_horizon'], 520)
        self.assertEqual(pipeline['real_training_action_horizons_by_task'], [520] * 10)

        pipeline_3m = launch.effective_pipeline(
            True, real_workers=12, all_spatial_tasks=True, benchmark='libero_10', real_env_step_budget=3_000_000
        )
        self.assertEqual(pipeline_3m['real_env_step_budget'], 3_000_000)

        options = dict(model_free=True, num_eval_workers=0, batch_autotune=True,
                       trajectory_jit=True, real_sampling='uniform_blocks', **rollout)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'mps.json').write_bytes(b'{}')
            with patch.object(site, 'PARENT', root), patch.object(site, 'revision', return_value='c' * 40), \
                    patch.object(site, 'PROFILES', {'restore': {'mps_receipt': site.digest(b'{}')}}):
                record = site.make_spec('restore', 'l10-run', root, root, checkout=WEAVER_RUN.parent, **options)
            self.assertEqual(record['benchmark'], 'libero_10')
            self.assertEqual(record['base_task_action_horizon'], 520)
            self.assertEqual(record['final_evaluation_action_horizon'], 520)
            self.assertEqual(record['real_training_action_horizons_by_task'], [520] * 10)
            self.assertEqual(record['pipeline']['real_env_step_budget'], 5_000_000)
            self.assertNotIn('initial_policy', record)

            args = types.SimpleNamespace(source=ENGINE, root=root, **options)
            kwargs = training.mode_kwargs(args)
            self.assertEqual(kwargs['benchmark'], 'libero_10')
            q_env = training.launch_environment(root, ENGINE, {}, **kwargs)
            self.assertEqual(q_env['ACCERL_BENCHMARK'], 'libero_10')
            cmd = training.runner_command(args)
            with patch.dict(os.environ, {'ACCERL_PIPELINE_CONFIG': 'p', 'ACCERL_FINAL_CHECKPOINT': 'w'}, clear=True), \
                    patch.object(os, 'chdir'), patch.object(os, 'execve') as execute:
                launch.exec_managed_driver(cmd[cmd.index('--model-free'):])
            _, drv_argv, drv_env = execute.call_args.args
            self.assertEqual(drv_argv[drv_argv.index('--benchmark') + 1], 'libero_10')
            self.assertEqual(drv_argv[drv_argv.index('--num-images-in-input') + 1], '1')
            self.assertEqual(drv_argv[drv_argv.index('--replay-capacity') + 1], '20000')
            self.assertNotIn('--checkpoint2', drv_argv)
            self.assertEqual(drv_env['ACCERL_BENCHMARK'], 'libero_10')


if __name__ == '__main__':
    unittest.main()
