"""CPU-only unit tests for --benchmark libero_spatial --pretrained-policy traj1."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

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
from frozen_policy_eval import CHECKPOINT_FORMAT, make_plan, validate_checkpoint_payload
from libero_benchmark import (
    SITE_LIBERO_SPATIAL_TRAJ1_POLICY,
    policy_asset_config,
    policy_recipe,
)
import plan_contract
import trajectory_jit_initial as tji
import training_entry as training
from reference_site import cli as site


class SpatialTraj1SupportTests(unittest.TestCase):
    def test_policy_recipe_and_validation_contracts(self):
        self.assertEqual(
            policy_asset_config('libero_spatial', 'traj1'),
            ('policy_libero_spatial_traj1', 'libero_spatial-traj1-policy-checksums.json'),
        )
        traj1 = policy_recipe('libero_spatial', 'traj1')
        self.assertEqual(traj1['asset_key'], 'policy_libero_spatial_traj1')
        self.assertEqual(traj1['checksum_file'], 'libero_spatial-traj1-policy-checksums.json')
        self.assertEqual(traj1['num_images_in_input'], 1)
        self.assertFalse(traj1['uses_distilled_checkpoint2'])
        self.assertFalse(traj1['uses_spatial_reference_initial_policy'])
        self.assertFalse(traj1['uses_legacy_spatial_default'])

        legacy = policy_recipe('libero_spatial', 'default')
        self.assertEqual(legacy['asset_key'], 'policy')
        self.assertEqual(legacy['checksum_file'], 'policy-checksums.json')
        self.assertEqual(legacy['num_images_in_input'], 2)
        self.assertTrue(legacy['uses_distilled_checkpoint2'])
        self.assertTrue(legacy['uses_spatial_reference_initial_policy'])
        self.assertTrue(legacy['uses_legacy_spatial_default'])

        with self.assertRaisesRegex(ValueError, 'libero_spatial'):
            policy_asset_config('libero_10', 'traj1')
        with self.assertRaisesRegex(ValueError, 'libero_10'):
            policy_asset_config('libero_spatial', 'trajall')
        with self.assertRaisesRegex(ValueError, 'traj1'):
            launch.rollout_options(False, 4, benchmark='libero_spatial', pretrained_policy='traj1')
        with self.assertRaisesRegex(ValueError, 'traj1'):
            launch.rollout_options(True, 12, benchmark='libero_10', pretrained_policy='traj1')

    def test_checksum_recipe_matches_canonical_18_policy_files(self):
        spatial_path = WEAVER_RUN / 'recipe' / 'libero_spatial-traj1-policy-checksums.json'
        l10_trajall_path = WEAVER_RUN / 'recipe' / 'libero_10-trajall-policy-checksums.json'
        self.assertTrue(spatial_path.is_file())
        spatial_hashes = json.loads(spatial_path.read_bytes())
        l10_hashes = json.loads(l10_trajall_path.read_bytes())
        self.assertEqual(set(spatial_hashes.keys()), set(l10_hashes.keys()))
        self.assertEqual(len(spatial_hashes), 18)
        self.assertNotIn('@distilled', spatial_hashes)
        for name, digest in spatial_hashes.items():
            self.assertEqual(len(digest), 64, name)
            int(digest, 16)

    def test_training_arguments_prepare_and_checksum_check_skip_checkpoint2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy_dir = root / 'Openvla-oft-SFT-libero-spatial-traj1'
            policy_dir.mkdir()
            (policy_dir / 'config.json').write_bytes(b'{"model_type":"openvla"}\n')
            expected_sha = hashlib.sha256((policy_dir / 'config.json').read_bytes()).hexdigest()
            fake_recipe = root / 'recipe'
            fake_recipe.mkdir()
            for fn in ('argv.json', 'env.json', 'pipeline_config.json', 'visualization.json'):
                (fake_recipe / fn).write_bytes((WEAVER_RUN / 'recipe' / fn).read_bytes())
            (fake_recipe / 'libero_spatial-traj1-policy-checksums.json').write_text(
                json.dumps({'config.json': expected_sha}) + '\n',
                encoding='utf-8',
            )
            libero_cfg = root / 'libero-cfg'
            libero_cfg.mkdir()
            work = root / 'work'
            work.mkdir()

            host = dict(
                launch.settings(),
                policy=str(root / 'missing_legacy_policy'),
                distilled=str(root / 'missing_distilled.pt'),
                policy_libero_spatial_traj1=str(policy_dir),
            )
            with patch.object(launch, 'settings', return_value=host), \
                    patch.object(launch, 'RECIPE', fake_recipe), \
                    patch.object(os, 'getuid', create=True, return_value=1004), \
                    patch.dict(os.environ, {'LIBERO_CONFIG_PATH': str(libero_cfg)}, clear=False):
                cmd, env, resources = launch.prepare(
                    work,
                    ['4', '5', '6', '7'],
                    'weaverintegrated_spatial_traj1_test',
                    model_free=True,
                    num_eval_workers=0,
                    batch_autotune=True,
                    trajectory_jit=True,
                    real_sampling='uniform_blocks',
                    real_workers=12,
                    no_micro_cache_trim=True,
                    rollout_inventory_gate=True,
                    compile_action_inference=True,
                    trainer_mps_percent=95,
                    trainer_compile='on',
                    all_spatial_tasks=True,
                    fp8_base_linear=True,
                    fp8_bf16_forward=True,
                    benchmark='libero_spatial',
                    pretrained_policy='traj1',
                )
                self.assertEqual(cmd[cmd.index('--benchmark') + 1], 'libero_spatial')
                self.assertEqual(cmd[cmd.index('--num-images-in-input') + 1], '1')
                self.assertEqual(cmd[cmd.index('--pretrained-checkpoint') + 1], str(policy_dir))
                self.assertEqual(cmd[cmd.index('--replay-capacity') + 1], '10000')
                self.assertNotIn('--checkpoint2', cmd)
                self.assertIn('OpenVLA_ModelFree_libero_spatial_traj1_Real12_Imag0_Eval0_Manual_gpu47_fresh', cmd)
                self.assertEqual(env['ACCERL_PRETRAINED_POLICY'], 'traj1')
                self.assertNotIn('ACCERL_BENCHMARK', env)
                self.assertEqual(env['ACCERL_FP8_BASE_LINEAR'], '1')
                self.assertEqual(env['ACCERL_FP8_BF16_FORWARD'], '1')

                # launch.check must validate traj1 checksums without touching missing distilled.pt.
                with patch.object(launch.subprocess, 'run') as sub_run:
                    launch.check(work, cmd, env, resources)
                sub_run.assert_called_once()
                self.assertEqual(sub_run.call_args.kwargs['env']['ACCERL_PRETRAINED_POLICY'], 'traj1')

                # Corrupting the traj1 file must fail checksum admission.
                (policy_dir / 'config.json').write_bytes(b'{"corrupted":true}\n')
                with patch.object(launch.subprocess, 'run'):
                    with self.assertRaisesRegex(ValueError, 'libero_spatial policy asset mismatch'):
                        launch.check(work, cmd, env, resources)

    def test_model_free_optimization_mode_reaches_the_training_environment(self):
        from test_manual_controller_cpu import env as formal_env
        state = dict(run_id='weaverintegrated_opt', started_ns=1, model_free=True)
        self.assertNotIn('ACCERL_MODEL_FREE_OPT', formal_env(state=state))
        for mode, recompute in (('throughput', '0'), ('memory', '1')):
            env = formal_env(state=dict(state, model_free_opt=mode))
            self.assertEqual(env['ACCERL_MODEL_FREE_OPT'], '1')
            self.assertEqual(env['ACCERL_MF_H2D_PREFETCH'], '1')
            self.assertEqual(env['ACCERL_MF_MLP_RECOMPUTE'], recompute)
            from training_topology import ray_init_options, SPLIT_LAYOUT
            with patch.dict(os.environ, env, clear=True):
                child = ray_init_options([], SPLIT_LAYOUT, ('policy',))['runtime_env']['env_vars']
                for key in ('ACCERL_MODEL_FREE_OPT', 'ACCERL_MF_H2D_PREFETCH', 'ACCERL_MF_MLP_RECOMPUTE'):
                    self.assertEqual(child[key], env[key])
        with self.assertRaises(ValueError):
            formal_env(state=dict(state, model_free=False, model_free_opt='memory'))

    def test_queue_runner_driver_and_warmstart_propagation(self):
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        parsed = parser.parse_args([
            '--benchmark', 'libero_spatial',
            '--pretrained-policy', 'traj1',
            '--all-spatial-tasks',
            '--real-workers', '12',
            '--fp8-base-linear',
            '--fp8-bf16-forward',
        ])
        self.assertEqual(parsed.benchmark, 'libero_spatial')
        self.assertEqual(parsed.pretrained_policy, 'traj1')

        rollout = launch.rollout_options(
            True,
            12,
            no_micro_cache_trim=True,
            rollout_inventory_gate=True,
            compile_action_inference=True,
            trainer_mps_percent=95,
            trainer_compile='on',
            all_spatial_tasks=True,
            fp8_base_linear=True,
            fp8_bf16_forward=True,
            benchmark='libero_spatial',
            pretrained_policy='traj1',
            trajectory_jit=True,
            real_sampling='uniform_blocks',
        )
        self.assertEqual(rollout['pretrained_policy'], 'traj1')
        self.assertNotIn('benchmark', rollout)

        options = dict(
            model_free=True,
            num_eval_workers=0,
            batch_autotune=True,
            trajectory_jit=True,
            real_sampling='uniform_blocks',
            **rollout,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'mps.json').write_bytes(b'{}')
            with patch.object(site, 'PARENT', root), patch.object(site, 'revision', return_value='e' * 40), \
                    patch.object(site, 'PROFILES', {'restore': {'mps_receipt': site.digest(b'{}')}}):
                record = site.make_spec('restore', 'sp10-traj1', root, root, checkout=WEAVER_RUN.parent, **options)
                self.assertNotIn('model_free_opt', record)
                for mode in ('throughput', 'memory'):
                    opt_dir = root / mode
                    opt_dir.mkdir()
                    opt_record = site.make_spec('restore', 'sp10-' + mode, opt_dir, opt_dir,
                                                checkout=WEAVER_RUN.parent, model_free_opt=mode, **options)
                    self.assertEqual(opt_record['model_free_opt'], mode)
                    argv = opt_record['job']['argv']
                    self.assertEqual(argv[argv.index('--model-free-opt') + 1], mode)
                legacy_options = dict(options)
                legacy_options.pop('pretrained_policy')
                legacy_dir = root / 'legacy'
                legacy_dir.mkdir()
                legacy_record = site.make_spec(
                    'restore', 'sp10-legacy', legacy_dir, legacy_dir, checkout=WEAVER_RUN.parent, **legacy_options
                )

            self.assertEqual(record['pretrained_policy'], 'traj1')
            self.assertNotIn('initial_policy', record)
            self.assertIn('initial_policy', legacy_record)
            self.assertIn('--pretrained-policy', record['job']['argv'])
            self.assertEqual(
                record['job']['argv'][record['job']['argv'].index('--pretrained-policy') + 1],
                'traj1',
            )

            args = types.SimpleNamespace(source=ENGINE, root=root, benchmark='libero_spatial', **options)
            kwargs = training.mode_kwargs(args)
            self.assertEqual(kwargs['pretrained_policy'], 'traj1')
            q_env = training.launch_environment(root, ENGINE, {}, **kwargs)
            self.assertEqual(q_env['ACCERL_PRETRAINED_POLICY'], 'traj1')
            self.assertNotIn('ACCERL_BENCHMARK', q_env)

            cmd = training.runner_command(args)
            expected_ckpt = str(launch.settings()['policy_libero_spatial_traj1'])
            with patch.dict(os.environ, {'ACCERL_PIPELINE_CONFIG': 'p', 'ACCERL_FINAL_CHECKPOINT': 'w'}, clear=True), \
                    patch.object(os, 'chdir'), patch.object(os, 'execve') as execute:
                launch.exec_managed_driver(cmd[cmd.index('--model-free'):])
            _, drv_argv, drv_env = execute.call_args.args
            self.assertEqual(drv_argv[drv_argv.index('--pretrained-checkpoint') + 1], expected_ckpt)
            self.assertEqual(drv_argv[drv_argv.index('--num-images-in-input') + 1], '1')
            self.assertNotIn('--checkpoint2', drv_argv)
            self.assertEqual(drv_env['ACCERL_PRETRAINED_POLICY'], 'traj1')

            # Explicit --initial-weights warm-start must validate against policy_libero_spatial_traj1.
            ws_dir = root / 'warmstart'
            ws_dir.mkdir()
            ws_file = ws_dir / 'latest_weights.pt'
            ws_file.write_bytes(b'fake-spatial-traj1-weights')
            (ws_dir / 'manifest.json').write_text(json.dumps({
                'format': 'accerl_parallel_weights_v1',
                'weights_only': True,
                'weights_bytes': ws_file.stat().st_size,
                'steps': {'policy': 50},
                'tensor_counts': {'policy': 891},
                'metadata': {
                    'run_id': 'weaverintegrated_sp_traj1_c50',
                    'args': {
                        'benchmark': 'libero_spatial',
                        'pretrained_checkpoint': expected_ckpt,
                    },
                },
            }), encoding='utf-8')
            ws_out = root / 'ws_run'
            ws_out.mkdir()
            with patch.object(site, 'PARENT', root), patch.object(site, 'revision', return_value='e' * 40), \
                    patch.object(site, 'PROFILES', {'restore': {'mps_receipt': site.digest(b'{}')}}):
                ws_record = site.make_spec(
                    'restore', 'sp10-traj1-ws', ws_out, ws_out,
                    checkout=WEAVER_RUN.parent,
                    initial_weights=str(ws_file),
                    **options,
                )
            self.assertTrue(ws_record['initial_policy']['warm_start'])
            self.assertEqual(ws_record['initial_policy']['pretrained_checkpoint'], expected_ckpt)
            tji.verify_initial_weights(ws_out, benchmark='libero_spatial', pretrained_checkpoint=expected_ckpt)

            # Runner formal_environment must propagate traj1 and omit legacy reference P0.
            from test_manual_controller_cpu import env as formal_env, load as load_ast_fn
            r_env = formal_env(state={
                'run_id': 'weaverintegrated_sp_traj1',
                'started_ns': 1,
                'experiment_root': str(root),
                'benchmark': 'libero_spatial',
                'pretrained_policy': 'traj1',
                'trajectory_jit': True,
                'model_free': True,
                'real_workers': 12,
                'no_micro_cache_trim': True,
            })
            self.assertEqual(r_env['ACCERL_PRETRAINED_POLICY'], 'traj1')
            self.assertNotIn('ACCERL_BENCHMARK', r_env)
            self.assertNotIn('ACCERL_TRAJECTORY_JIT_INITIAL_CHECKPOINT', r_env)

            # Runner README must describe traj1 as single-image and legacy default as dual-image.
            report_fn = load_ast_fn('runner.py', 'report', {
                'json': json,
                'stamp': lambda: '2026-12-03 15:00:00 CST',
                'collect': lambda data, state: {'service_plan': {'backend': 'ctrl'}},
                'safe': types.SimpleNamespace(
                    MASTER=root,
                    atomic_json=lambda p, v: Path(p).write_text(json.dumps(v), encoding='utf-8'),
                ),
            })
            for variant, expected_desc in (('traj1', '单图像'), ('default', '双图像')):
                sub = root / f'summary_{variant}'
                sub.mkdir()
                (sub / 'training').mkdir()
                state = {
                    'state': 'finished',
                    'run_id': f'weaverintegrated_{variant}',
                    'started': '2026-12-03 15:00:00 CST',
                    'model_free': True,
                    'benchmark': 'libero_spatial',
                    'pretrained_policy': variant,
                    'real_workers': 12,
                    'trajectory_jit': True,
                    'no_micro_cache_trim': True,
                    'pipeline_config': {'real_env_step_budget': 1_000_000},
                }
                with patch.dict(sys.modules, {
                    'candidate_paths': types.SimpleNamespace(validate_candidate_state=lambda *a, **k: None)
                }):
                    report_fn(sub, state)
                readme = (sub / 'README.md').read_text(encoding='utf-8')
                self.assertIn(expected_desc, readme)

    def test_frozen_eval_accepts_single_image_spatial_traj1_checkpoint(self):
        names = ['vla.lora_A.weight', 'vla.lm_head.weight', 'attn_pool.0.weight', 'value_head.0.weight']
        payload = {
            'format': CHECKPOINT_FORMAT,
            'manifest': {
                'format': CHECKPOINT_FORMAT,
                'weights_only': True,
                'steps': {'policy': 0},
                'tensor_counts': {'policy': len(names)},
                'metadata': {
                    'run_id': 'sp_traj1_run',
                    'args': {
                        'pretrained_checkpoint': str(SITE_LIBERO_SPATIAL_TRAJ1_POLICY),
                        'checkpoint2': None,
                        'benchmark': 'libero_spatial',
                        'num_images_in_input': 1,
                        'use_proprio': False,
                        'use_bf16': True,
                    },
                },
            },
            'models': {'policy': {'state_dict': dict.fromkeys(names, 'p'),
                                  'trainable_names': names, 'full_state': False}},
        }
        meta = validate_checkpoint_payload(payload)
        ckpts = [{'name': n, 'path': f'/{n}.pt', 'sha256': c * 64, 'metadata': copy.deepcopy(meta)}
                 for n, c in (('baseline', 'a'), ('final', 'b'))]
        plan = make_plan(ckpts, modes=('greedy', 'stochastic'), all_spatial_tasks=True, benchmark='libero_spatial')
        self.assertEqual(plan['task_suite'], 'libero_spatial')
        self.assertEqual(plan['horizon_action_steps'], 220)
        self.assertEqual(plan['expected_episode_records'], 2000)
        plan_contract.check_plan(plan)
        shards = plan_contract.make_shards(plan, workers_per_gpu=4)
        plan_contract.validate_shards(plan, shards)


if __name__ == '__main__':
    unittest.main()
