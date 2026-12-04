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
