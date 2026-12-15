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

    def test_opt_in_round_trip(self):
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        self.assertEqual(parser.parse_args([]).early_refill, 'off')
        for mode in ('shadow', 'limited'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                record = self.make(root, early_refill=mode, training_seed=41)
                self.assertEqual(record['early_refill'], mode)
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
        for mode in ('off', 'shadow', 'limited'):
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
