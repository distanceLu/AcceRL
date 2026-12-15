"""Offline admission, identity, and worker propagation of the early-refill switch."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

if sys.platform == 'win32':
    sys.modules.setdefault('fcntl', types.SimpleNamespace())
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.reference_site import cli
from weaver_run.reference_site.queue_wrapper import training_entry
import launch
sys.path.insert(0, str(launch.ENGINE))
from spatial_startup_probe import RECIPE


class EarlyRefillQueueTests(unittest.TestCase):
    def make(self, root, **options):
        (root / 'mps.json').write_bytes(b'{}')
        with (patch.object(cli, 'PARENT', root),
              patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
              patch.object(cli, 'revision', return_value='e' * 40)):
            return cli.make_spec('restore', 'probe', root, root, checkout=REPO, **dict(RECIPE, **options))

    def test_default_is_absent_and_rejects_inherited_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            without = self.make(root)
            self.assertEqual(without, self.make(root, early_refill='off'))
            self.assertNotIn('early_refill', without)
            self.assertNotIn('--early-refill', without['job']['argv'])
            env = training_entry.launch_environment(root, launch.ENGINE, {'ACCERL_EARLY_REFILL': 'limited'})
            self.assertNotIn('ACCERL_EARLY_REFILL', env)

    def test_forecast_is_bound_to_three_tasks_and_propagated(self):
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        for mode in ('forecast-shadow','forecast'):
            flag = '--trainer-yield-' + mode
            self.assertEqual(parser.parse_args([flag]).trainer_yield_control,mode)
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                opts = dict(jit_train_micro=24, trainer_yield_control=mode, training_seed=137)
                with self.assertRaises(ValueError):
                    self.make(root,**opts)
                with self.assertRaises(ValueError):
                    self.make(root,train_task_ids=(1,2,3),**opts)
                record = self.make(root,train_task_ids=(5,7,8),**opts)
                self.assertEqual(record['trainer_yield_control'],mode)
                self.assertEqual(record['steady_seconds'],720)
                self.assertIn(flag,record['job']['argv'])
                self.assertEqual(record['pipeline']['train_task_ids'],[5,7,8])

    def test_opt_in_round_trip(self):
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        self.assertEqual(parser.parse_args([]).early_refill, 'off')
        for mode in ('shadow', 'limited', 'first-two'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                record = self.make(root, early_refill=mode, training_seed=41)
                self.assertEqual(record['early_refill'], mode)
                self.assertEqual(record['steady_seconds'], 1080)
                self.assertEqual(record['wall_limit_seconds'], 2040)
                self.assertEqual(record['job']['timeout_seconds'], 2040)
                self.assertEqual(cli.summary(record, None)['early_refill'], mode)
                argv = record['job']['argv']
                self.assertEqual(argv[argv.index('--early-refill')+1], mode)
                args, _ = parser.parse_known_args(argv)
                args.source, args.root = launch.ENGINE, root
                args.model_free = args.trajectory_jit = args.batch_autotune = True
                args.num_eval_workers = 0
                args.real_sampling = 'uniform_blocks'
                opts = training_entry.mode_kwargs(args)
                self.assertEqual(opts['early_refill'], mode)
                run = training_entry.runner_command(args)
                self.assertEqual(run[run.index('--early-refill')+1], mode)
                env = training_entry.launch_environment(root, launch.ENGINE, {}, **opts)
                self.assertEqual(env['ACCERL_EARLY_REFILL'], mode)
                self.assertEqual(env['ACCERL_ROLLOUT_INVENTORY_GATE'], '1')

    def test_scope_and_phase_conflicts(self):
        for bad in (dict(rollout_inventory_gate=False), dict(train_task_ids=(5, 7, 8)),
                    dict(trainer_yield_gate=True), dict(jit_train_micro=24, trainer_yield_control='fixed'),
                    dict(jit_train_micro=24, trainer_yield_control='threshold'), dict(spatial_startup_probe=True),
                    dict(spatial_comparison=False, spatial_short_run=False), dict(all_spatial_tasks=False),
                    dict(benchmark='libero_10', pretrained_policy='trajall'), dict(early_refill='typo')):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
                self.make(Path(folder), **dict({'early_refill': 'limited'}, **bad))

    def test_only_refill_short_runs_use_extended_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plain = self.make(root)
            self.assertEqual((plain['steady_seconds'], plain['wall_limit_seconds']), (720, 1680))
            for mode in ('shadow', 'limited', 'first-two'):
                full = self.make(root, early_refill=mode, spatial_short_run=False)
                self.assertEqual(full['job']['timeout_seconds'], 86400)
                self.assertNotIn('steady_seconds', full)

    def test_refill_short_rejects_stale_window_before_training(self):
        with patch.dict(sys.modules, {'training_entry': training_entry}):
            from weaver_run.reference_site.queue_wrapper import queue_entry
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = self.make(root, early_refill='shadow')
            args = types.SimpleNamespace(**RECIPE, root=root, source=launch.ENGINE,
                                         early_refill='shadow', validate_only=False)
            for changed in (dict(steady_seconds=720), dict(wall_limit_seconds=1680)):
                cli.json_write(root / 'experiment.json', dict(record, **changed))
                with patch.object(queue_entry, 'validate_budgets', return_value={}), self.assertRaisesRegex(
                        ValueError, 'Spatial'):
                    queue_entry.run(args)

    def test_refill_short_timeout_and_initial_receipt(self):
        for mode in ('shadow', 'limited', 'first-two'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                args = types.SimpleNamespace(**RECIPE, root=root, source=launch.ENGINE,
                                             git_commit='e' * 40, early_refill=mode, validate_only=False,
                                             post_stop_grace_seconds=1800, comparison_deadline_unix=12345)
                env = dict(EXPERIMENT_QUEUE_JOB_ID='test', EXPERIMENT_QUEUE_MANUAL='0',
                           CUDA_VISIBLE_DEVICES=','.join(training_entry.GPUS),
                           CUDA_MPS_PIPE_DIRECTORY=training_entry.PIPE,
                           EXPERIMENT_QUEUE_TIMEOUT_SECONDS='1680')
                with (patch.dict(os.environ, env), patch.object(sys, 'platform', 'linux'),
                      patch.object(os, 'getuid', create=True, return_value=1004),
                      patch.object(training_entry, 'validate', return_value={}),
                      patch.object(training_entry, 'launch_environment', return_value={}),
                      patch.object(training_entry, 'runner_command', return_value=[]),
                      patch.object(training_entry, 'atomic_json', side_effect=InterruptedError) as write):
                    with self.assertRaisesRegex(ValueError, 'timeout'):
                        training_entry.run(args)
                    self.assertFalse((root/'queue_entry.lock').exists())
                    os.environ['EXPERIMENT_QUEUE_TIMEOUT_SECONDS'] = '2040'
                    with self.assertRaises(InterruptedError):
                        training_entry.run(args)
                    receipt = write.call_args.args[1]
                    self.assertEqual(receipt['expected_queue_timeout_seconds'], 2040)
                    self.assertEqual(receipt['early_refill'], mode)
                    self.assertEqual(receipt['short_measurement'], {'steady_seconds': 1080})

    def test_refill_short_report_matches_admission(self):
        with patch.dict(sys.modules, {'training_entry': training_entry}):
            from weaver_run.reference_site.queue_wrapper import queue_entry
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make(root, early_refill='limited')
            args = types.SimpleNamespace(**RECIPE, root=root, source=launch.ENGINE, evaluation_seconds=0,
                                         early_refill='limited', validate_only=False)
            cli.json_write(root/'queue_receipt.json', dict(early_refill='limited',
                                                       short_measurement=dict(steady_seconds=1080)))
            with (patch.object(queue_entry, 'validate_budgets', return_value={'ordered_phases': []}),
                  patch('spatial_action_comparison.engine_overlay', return_value=root),
                  patch.object(queue_entry.subprocess, 'run'),
                  patch.object(queue_entry.training, 'run', return_value=0),
                  patch('spatial_short_run.build_report', return_value={'steady_window': {'complete': True}}),
                  patch.object(queue_entry.time, 'time', return_value=100)):
                self.assertEqual(queue_entry.run(args), 0)
            self.assertEqual(args.comparison_deadline_unix, 100 + 2040 - 30)
            report = training_entry.read_json(root/'spatial_short_run.json')
            self.assertEqual((report['early_refill'], report['steady_seconds'], report['wall_limit_seconds']),
                             ('limited', 1080, 2040))

    def test_manifest_mismatch_fails_before_training(self):
        with patch.dict(sys.modules, {'training_entry': training_entry}):
            from weaver_run.reference_site.queue_wrapper import queue_entry
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = self.make(root, early_refill='shadow')
            cli.json_write(root / 'experiment.json', record)
            args = types.SimpleNamespace(**RECIPE, root=root, source=launch.ENGINE,
                                         early_refill='limited', validate_only=False)
            with patch.object(queue_entry, 'validate_budgets', return_value={}), self.assertRaisesRegex(
                    ValueError, 'refill'):
                queue_entry.run(args)

    def test_driver_environment_is_selected_by_argv(self):
        argv = ['--model-free', '--num-eval-workers', '0', '--all-spatial-tasks', '--trajectory-jit',
                '--batch-autotune', '--real-workers', '12', '--rollout-inventory-gate',
                '--real-sampling', 'uniform_blocks']
        inherited = dict(ACCERL_EARLY_REFILL='limited', ACCERL_FINAL_CHECKPOINT='ckpts',
                         ACCERL_PIPELINE_CONFIG='pipeline.json')
        for mode in ('off', 'shadow', 'limited', 'first-two'):
            extra = [] if mode == 'off' else ['--early-refill', mode]
            with (self.subTest(mode=mode), patch.dict(os.environ, inherited, clear=True),
                  patch.object(launch, 'settings', return_value={}),
                  patch.object(launch, 'training_arguments', return_value=[]),
                  patch.object(launch.os, 'chdir'), patch.object(launch.os, 'execve') as execute):
                launch.exec_managed_driver(argv + extra)
                cmd, env = execute.call_args.args[1:]
                self.assertNotIn('--early-refill', cmd)
                self.assertEqual(env.get('ACCERL_EARLY_REFILL'), None if mode == 'off' else mode)

    def test_reuse_requires_same_refill_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'probe'
            root.mkdir()
            record = self.make(root, early_refill='limited')
            with (patch.object(cli, 'EXPERIMENTS', root.parent), patch.object(cli, 'latest', return_value=None),
                  patch.object(cli, 'recorded', return_value=record), patch.object(cli, 'lookup') as lookup):
                for requested in ('off', 'shadow'):
                    with self.assertRaisesRegex(ValueError, '配置'):
                        cli.start('restore', 'probe', early_refill=requested, **RECIPE)
                lookup.assert_not_called()


if __name__ == '__main__':
    unittest.main()
