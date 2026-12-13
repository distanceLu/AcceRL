import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

if sys.platform == 'win32':
    sys.modules.setdefault('fcntl', types.SimpleNamespace())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weaver_run.reference_site import cli
from launch import ENGINE, effective_pipeline
sys.path.insert(0, str(ENGINE))


class SpatialQueueTest(unittest.TestCase):
    def test_three_task_short_run_retains_budget_and_skips_paired_p0(self):
        from spatial_startup_probe import RECIPE
        from weaver_run.reference_site.queue_wrapper import training_entry
        with patch.dict(sys.modules, {'training_entry': training_entry}):
            from weaver_run.reference_site.queue_wrapper import queue_entry
        repo = Path(__file__).resolve().parents[2]
        subset = dict(RECIPE, training_seed=41, train_task_ids=(5, 7, 8))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'mps.json').write_bytes(b'{}')
            with (patch.object(cli, 'PARENT', root),
                  patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
                  patch.object(cli, 'revision', return_value='a' * 40)):
                for changed in (dict(policy_action_budget=1_000_000), dict(spatial_startup_probe=True),
                                dict(real_env_step_budget=2_640_000)):
                    with self.assertRaises(ValueError):
                        cli.make_spec('restore', 'invalid', root, root, checkout=repo, **dict(subset, **changed))
                record = cli.make_spec('restore', 'tri', root, root, checkout=repo, **subset,
                                       jit_train_micro=24, trainer_yield_control='fixed')
            self.assertEqual(record['action_milestones'], [])
            self.assertEqual(record['policy_action_budget'], 1_000_000)
            self.assertEqual(record['real_env_step_budget'], 11_000_000)
            self.assertEqual(record['job']['timeout_seconds'], 1680)
            self.assertEqual(record['pipeline']['train_task_ids'], [5, 7, 8])
            self.assertEqual(cli.summary(record, None)['trainer_yield_control'], 'fixed')
            argv = record['job']['argv']
            self.assertIn('--trainer-yield-fixed', argv)
            self.assertIn('--spatial-short-run', argv)
            self.assertEqual(argv[argv.index('--train-task-ids') + 1], '5,7,8')
            self.assertNotIn('--policy-action-budget', argv)
            args = types.SimpleNamespace(**subset, root=root, source=ENGINE, validate_only=False)
            with (patch.object(queue_entry, 'validate_budgets', return_value={}),
                  patch('spatial_action_comparison.engine_overlay', return_value=root),
                  patch.object(queue_entry.subprocess, 'run'),
                  patch.object(queue_entry.training, 'run', side_effect=InterruptedError) as training):
                with self.assertRaises(InterruptedError):
                    queue_entry.run(args)
                training.assert_called_once_with(args)

    def test_healthy_busy_queue_allows_comparison_and_only_comparison(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(cli, 'QUEUE', Path(folder)), patch.object(cli, 'active_jobs', return_value=[{'state':'running'}]):
            state = {'observed_ns':time.time_ns(), 'error':None, 'external_process_count':3, 'mps':{'clients':2}}
            (Path(folder)/'state.json').write_text(json.dumps(state))
            cli.ready(allow_waiting=True)
            with self.assertRaises(ValueError):
                cli.ready()
            state['error'] = 'broken'
            (Path(folder)/'state.json').write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                cli.ready(allow_waiting=True)

    def test_startup_probe_preserves_recipe_and_bounds_the_real_queue_job(self):
        from spatial_startup_probe import RECIPE
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"mps.json").write_bytes(b"{}")
            with (patch.object(cli,"PARENT",root),
                  patch.dict(cli.PROFILES,{"restore":{"mps_receipt":cli.digest(b"{}")}}),
                  patch.object(cli,"revision",return_value="e"*40)):
                def spec(probe):
                    return cli.make_spec("restore","test",root,root,checkout=repo,
                                         spatial_startup_probe=probe,**RECIPE)
                regular, startup = spec(False), spec(True)
                self.assertEqual(startup["job"]["timeout_seconds"],660)
                self.assertEqual(startup["wall_limit_seconds"],660)
                self.assertFalse(startup["job"]["manual"])
                self.assertNotIn("steady_seconds", startup)
                self.assertEqual(regular["job"]["timeout_seconds"],1680)
                self.assertEqual(startup["job"]["argv"], regular["job"]["argv"] + ["--spatial-startup-probe"])
                self.assertEqual(startup["pipeline"], regular["pipeline"])

    def test_native_three_task_manifest_reaches_worker_and_pipeline(self):
        from spatial_startup_probe import RECIPE
        from model_free_mode import pipeline_configuration
        from weaver_run.reference_site.queue_wrapper.training_entry import check_cost_scheduler_state
        repo = Path(__file__).resolve().parents[2]
        recipe = dict(RECIPE, spatial_short_run=False, training_seed=41, train_task_ids=(5, 7, 8),
                      real_env_step_budget=2_640_000, policy_action_budget=240_000)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'mps.json').write_bytes(b'{}')
            with (patch.object(cli, 'PARENT', root),
                  patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
                  patch.object(cli, 'revision', return_value='e' * 40)):
                record = cli.make_spec('restore', 'three', root, root, checkout=repo, **recipe)
                with self.assertRaises(ValueError):
                    cli.make_spec('restore', 'wrong_cap', root, root, checkout=repo,
                                  **dict(recipe, real_env_step_budget=11_000_000))
            self.assertEqual(record['action_milestones'], [60000, 120000, 180000, 240000])
            self.assertEqual(record['train_task_ids'], [5, 7, 8])
            for option, value in (('--policy-action-budget', '240000'), ('--train-task-ids', '5,7,8')):
                self.assertEqual(record['job']['argv'][record['job']['argv'].index(option) + 1], value)
            frozen = json.loads((root/'git-pipeline.json').read_bytes())
            runtime = pipeline_configuration(types.SimpleNamespace(model_free=True, pipeline_config=frozen),
                                             real_workers=12, all_spatial_tasks=True)
            self.assertEqual(runtime.train_task_ids, (5, 7, 8))
            state = dict(record, cost_scheduler=None, pipeline_config=runtime.to_dict(),
                         pipeline_config_path=str(root/'formal_v3/pipeline_config.json'))
            check_cost_scheduler_state(state, None, root)

    def test_existing_published_comparison_checkout_is_never_repinned(self):
        sha = '0'*40
        with tempfile.TemporaryDirectory() as folder, patch.object(cli, 'HOME', Path(folder)), patch.object(cli, 'revision') as verify, patch.object(cli, 'pin_worktree') as pin:
            runtime = cli.runtime_for(sha, True)
            runtime.mkdir(parents=True)
            cli.prepare_runtime(sha, True)
            verify.assert_called_once_with(runtime, sha)
            pin.assert_not_called()
            self.assertNotEqual(runtime, cli.RUNTIME)

    def test_frozen_spatial_pipeline_keeps_ten_matching_worker_horizons(self):
        from types import SimpleNamespace
        from model_free_mode import pipeline_configuration
        from weaver_run.reference_site.queue_wrapper.training_entry import check_cost_scheduler_state
        for compared, expected in ((False,[150]+[220]*9), (True,[220]*10)):
            frozen = effective_pipeline(True,real_workers=12,all_spatial_tasks=True,
                                        real_env_step_budget=11_000_000,spatial_comparison=compared)
            self.assertEqual(frozen['real_training_action_horizons_by_task'], expected)
            runtime = pipeline_configuration(SimpleNamespace(model_free=True,pipeline_config=frozen),
                                            real_workers=12,all_spatial_tasks=True)
            self.assertEqual(list(runtime.real_training_action_horizons_by_task), expected)
            self.assertEqual(runtime.real_training_action_horizon, expected[0])
            root = Path('/data/my-comparison')
            state = dict(model_free=True, real_workers=12, all_spatial_tasks=True,
                         real_env_step_budget=11_000_000, spatial_comparison=compared,
                         pipeline_config=runtime.to_dict(), pipeline_config_path=str(root/'formal_v3/pipeline_config.json'))
            check_cost_scheduler_state(state, None, root)

    def test_accerl_recipe_overrides_reach_manifest_and_train_argv(self):
        from spatial_startup_probe import RECIPE, validate_recipe
        from launch import rollout_options, training_arguments, settings
        repo = Path(__file__).resolve().parents[2]
        overrides = dict(policy_lr=2.5e-5, value_lr=2e-4, kl_coef=0.03, policy_warmup_steps=20, value_warmup_steps=20)
        recipe = dict(RECIPE, spatial_short_run=False, training_seed=41, train_task_ids=(5, 7, 8),
                      real_env_step_budget=10_560_000, policy_action_budget=960_000, **overrides)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'mps.json').write_bytes(b'{}')
            with (patch.object(cli, 'PARENT', root),
                  patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
                  patch.object(cli, 'revision', return_value='e' * 40)):
                record = cli.make_spec('restore', 'boost3', root, root, checkout=repo, **recipe)
            for key, val in overrides.items():
                self.assertEqual(record[key], val)
                flag = '--' + key.replace('_', '-')
                self.assertEqual(record['job']['argv'][record['job']['argv'].index(flag) + 1], str(val))
            self.assertEqual(record['action_milestones'], [240000, 480000, 720000, 960000])
            with self.assertRaises(ValueError):
                validate_recipe(dict(RECIPE, policy_lr=2.5e-5))
            with self.assertRaises(ValueError):
                rollout_options(False, policy_lr=2.5e-5)
            with self.assertRaises(ValueError):
                rollout_options(True, kl_coef=-0.1)
            values = dict(settings(), ids='4,5,6,7', world='', pipeline='p.json', checkpoints='c',
                          agent='a.yaml', trainer='t.yaml')
            train_argv = training_arguments(values, model_free=True, all_spatial_tasks=True,
                                            pretrained_policy='traj1', **overrides)
            for key, val in overrides.items():
                flag = '--' + key.replace('_', '-')
                self.assertEqual(train_argv.count(flag), 1)
                self.assertEqual(train_argv[train_argv.index(flag) + 1], str(val))

    def test_jit_micro_and_distributed_deferred_vote_reach_manifest_and_queue_argv(self):
        from spatial_startup_probe import RECIPE
        from reference_site.queue_wrapper import training_entry
        repo = Path(__file__).resolve().parents[2]
        recipe = dict(RECIPE, spatial_short_run=False, training_seed=41, train_task_ids=(5, 7, 8),
                      real_env_step_budget=2_640_000, policy_action_budget=240_000,
                      jit_train_micro=24, distributed_deferred_forward_vote=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'mps.json').write_bytes(b'{}')
            with (patch.object(cli, 'PARENT', root),
                  patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
                  patch.object(cli, 'revision', return_value='f' * 40)):
                record = cli.make_spec('restore', 'sat24', root, root, checkout=repo, **recipe)
            self.assertEqual(record['jit_train_micro'], 24)
            self.assertTrue(record['distributed_deferred_forward_vote'])
            argv = record['job']['argv']
            self.assertEqual(argv[argv.index('--jit-train-micro') + 1], '24')
            self.assertIn('--distributed-deferred-forward-vote', argv)
            brief = cli.summary(record, None)
            self.assertEqual(brief['jit_train_micro'], 24)
            self.assertTrue(brief['distributed_deferred_forward_vote'])
            parsed_args = types.SimpleNamespace(
                source=repo / 'weaver_run/engine', root=root, git_commit='f' * 40,
                model_free=True, num_eval_workers=0, batch_autotune=True, trajectory_jit=True,
                real_sampling='uniform_blocks', real_workers=12, no_micro_cache_trim=True,
                rollout_inventory_gate=True, compile_action_inference=True, real_episodes_per_minute=0.0,
                trainer_mps_percent=95, trainer_compile='on', all_spatial_tasks=True,
                fp8_base_linear=True, fp8_bf16_forward=True, benchmark='libero_spatial',
                real_env_step_budget=2_640_000, pretrained_policy='traj1', policy_train_start_step=0,
                fixed_validation_interval_env_steps=0, fixed_validation_patience=3,
                fixed_validation_min_env_steps=300000, fixed_validation_min_delta_successes=1,
                jit_train_micro=24, distributed_deferred_forward_vote=True,
            )
            mk = training_entry.mode_kwargs(parsed_args)
            self.assertEqual(mk['jit_train_micro'], 24)
            self.assertTrue(mk['distributed_deferred_forward_vote'])
            runner_cmd = training_entry.runner_command(parsed_args)
            self.assertEqual(runner_cmd[runner_cmd.index('--jit-train-micro') + 1], '24')
            self.assertIn('--distributed-deferred-forward-vote', runner_cmd)
            # check_state rejects mismatched overrides.
            with self.assertRaises(ValueError):
                training_entry.check_state(
                    dict(jit_train_micro=16, distributed_deferred_forward_vote=True,
                         model_free=True, num_eval_workers=0, batch_autotune=True, trajectory_jit=True,
                         real_sampling='uniform_blocks', real_workers=12, no_micro_cache_trim=True,
                         rollout_inventory_gate=True, compile_action_inference=True,
                         real_episodes_per_minute=0.0, trainer_mps_percent=95, trainer_compile='on',
                         all_spatial_tasks=True, fp8_base_linear=True, fp8_bf16_forward=True,
                         benchmark='libero_spatial', real_env_step_budget=2_640_000,
                         pretrained_policy='traj1', policy_train_start_step=0),
                    repo / 'weaver_run/engine', root, **mk)

    def test_ddp_backend_flat_ipc_and_full_saturation_control_plane_wiring(self):
        from spatial_startup_probe import RECIPE, validate_recipe
        from reference_site.queue_wrapper import training_entry
        repo = Path(__file__).resolve().parents[2]
        recipe = dict(RECIPE, spatial_short_run=True, trainer_mps_percent=100, real_workers=12,
                      jit_train_micro=24, distributed_deferred_forward_vote=True,
                      policy_backend='ddp', flat_ipc_weights=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'mps.json').write_bytes(b'{}')
            with (patch.object(cli, 'PARENT', root),
                  patch.dict(cli.PROFILES, {'restore': {'mps_receipt': cli.digest(b'{}')}}),
                  patch.object(cli, 'revision', return_value='e' * 40)):
                record = cli.make_spec('restore', 'sat_ddp24', root, root, checkout=repo, **recipe)
            self.assertEqual(record['policy_backend'], 'ddp')
            self.assertTrue(record['flat_ipc_weights'])
            self.assertEqual(record['trainer_mps_percent'], 100)
            self.assertEqual(record['real_workers'], 12)
            argv = record['job']['argv']
            self.assertEqual(argv[argv.index('--policy-backend') + 1], 'ddp')
            self.assertIn('--flat-ipc-weights', argv)
            brief = cli.summary(record, None)
            self.assertEqual(brief['policy_backend'], 'ddp')
            self.assertTrue(brief['flat_ipc_weights'])
            with self.assertRaises(ValueError):
                validate_recipe(record)

            parsed_args = types.SimpleNamespace(
                source=repo / 'weaver_run/engine', root=root, git_commit='e' * 40,
                model_free=True, num_eval_workers=0, batch_autotune=True, trajectory_jit=True,
                real_sampling='uniform_blocks', real_workers=12, no_micro_cache_trim=True,
                rollout_inventory_gate=True, compile_action_inference=True, real_episodes_per_minute=0.0,
                trainer_mps_percent=100, trainer_compile='on', all_spatial_tasks=True,
                fp8_base_linear=True, fp8_bf16_forward=True, benchmark='libero_spatial',
                real_env_step_budget=11_000_000, pretrained_policy='traj1', policy_train_start_step=0,
                fixed_validation_interval_env_steps=0, fixed_validation_patience=3,
                fixed_validation_min_env_steps=300000, fixed_validation_min_delta_successes=1,
                jit_train_micro=24, distributed_deferred_forward_vote=True,
                policy_backend='ddp', flat_ipc_weights=True,
            )
            mk = training_entry.mode_kwargs(parsed_args)
            self.assertEqual(mk['policy_backend'], 'ddp')
            self.assertTrue(mk['flat_ipc_weights'])
            runner_cmd = training_entry.runner_command(parsed_args)
            self.assertEqual(runner_cmd[runner_cmd.index('--policy-backend') + 1], 'ddp')
            self.assertIn('--flat-ipc-weights', runner_cmd)
            env = training_entry.launch_environment(root, repo / 'weaver_run/engine', {}, **mk)
            self.assertEqual(env['ACCERL_POLICY_BACKEND'], 'ddp')
            self.assertEqual(env['ACCERL_FLAT_IPC_WEIGHTS'], '1')

            pre = {'cards': [{'uuid': f'GPU-{i}'} for i in range(4)], 'mps_pipe': '/tmp/p', 'mps_log': '/tmp/l'}
            import os
            import sys
            fake_safe = types.ModuleType('gpu47_safety')
            fake_safe.cpu_helper_environment = lambda: {}
            fake_safe.MASTER = root
            with patch.dict(os.environ, {'ACCERL_EXPERIMENT_ROOT': str(root)}), \
                 patch.dict(sys.modules, {'gpu47_safety': fake_safe}):
                import importlib
                runner = importlib.import_module('runner')
                with patch.object(runner.safe, 'cpu_helper_environment', return_value={}):
                    f_env = runner.formal_environment(
                        dict(run_id='weaverintegrated_test', started_ns=1, model_free=True,
                             policy_backend='ddp', flat_ipc_weights=True, jit_train_micro=24,
                             distributed_deferred_forward_vote=True, no_micro_cache_trim=True),
                        root / 'formal_v3', pre,
                    )
            self.assertEqual(f_env['ACCERL_POLICY_BACKEND'], 'ddp')
            self.assertEqual(f_env['ACCERL_FLAT_IPC_WEIGHTS'], '1')

            # check_state rejects mismatched policy_backend or flat_ipc_weights.
            with self.assertRaises(ValueError):
                training_entry.check_state(
                    dict(jit_train_micro=24, distributed_deferred_forward_vote=True,
                         policy_backend='zero2', flat_ipc_weights=True,
                         model_free=True, num_eval_workers=0, batch_autotune=True, trajectory_jit=True,
                         real_sampling='uniform_blocks', real_workers=12, no_micro_cache_trim=True,
                         rollout_inventory_gate=True, compile_action_inference=True,
                         real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='on',
                         all_spatial_tasks=True, fp8_base_linear=True, fp8_bf16_forward=True,
                         benchmark='libero_spatial', real_env_step_budget=11_000_000,
                         pretrained_policy='traj1', policy_train_start_step=0),
                    repo / 'weaver_run/engine', root, **mk)
