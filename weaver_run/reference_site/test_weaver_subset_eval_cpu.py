from pathlib import Path
import json
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parents[1]))
sys.path.insert(0, str(SITE.parent / 'engine'))
from weaver_run.reference_site import weaver_spatial_p0_eval as eval_worker
from weaver_run.reference_site import weaver_spatial_campaign_eval as campaign
from weaver_run.reference_site.rlinf_spatial_eval import reference_cases, subset_shard_cases


class SubsetPanelTests(unittest.TestCase):
    def test_native_shards_match_rlinf_ids_and_seeds_in_both_modes(self):
        modes = ['greedy', 'stochastic']
        cases = reference_cases(modes, all_spatial_tasks=True)
        refs = [dict(c, initial_state_hash='state'+str(c['initial_state_id'])) for c in cases]
        tasks = (5,7,8)
        for wanted in ([modes[0]], modes):
            seen = []
            for i in range(4):
                local, hashes = eval_worker.paired_subset_cases(cases, refs, tasks, i, 4, wanted)
                expected = subset_shard_cases([c for c in cases if c['mode'] in wanted], tasks, i, 4)
                self.assertEqual(local, expected)
                self.assertEqual(set(hashes), {c['pair_id'] for c in local})
                seen.extend(hashes)
            self.assertEqual(len(set(seen)), 150 * len(wanted))

    def test_shared_p0_cache_reuses_verified_panel_across_runs_on_data_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            model = site/'library'/'model'
            model.mkdir(parents=True)
            (model/'weights').write_bytes(b'demo')
            (model.parent/'spatial_traj1_download.done.json').write_text(json.dumps(dict(ok=True,
                repo_id='Haozhan72/Openvla-oft-SFT-libero-spatial-traj1', files={'weights': {'bytes': 4}})))
            stage = site/'stage1c'
            stage.mkdir()
            for i in range(4):
                (stage/f'public_p0_weaver_shard{i}.json').write_text(str(i))
            panel = dict(complete=True, total_episodes=300, by_mode={}, per_task={str(t):
                         {m: {'episodes':50} for m in ('greedy','stochastic')} for t in (5,7,8)})
            def simulate(directory, *, task_ids, suite337, deadline_unix):
                self.assertEqual(task_ids, (5,7,8))
                self.assertTrue(suite337)
                (directory/'public_p0_weaver_full.json').write_text(json.dumps(panel))
            with patch.object(campaign, 'PUBLIC_MODEL', model), patch.object(campaign, 'STAGE1C_ROOT', stage), \
                 patch.dict(sys.modules, {'fcntl': Mock()}), \
                 patch.object(campaign, '_run_weaver_public_p0_host', side_effect=simulate) as generate:
                for i in range(3):
                    root = site/'experiments'/f'job{i}'
                    root.mkdir(parents=True)
                    (root/'experiment.json').write_text(json.dumps(dict(git_commit='a'*40, train_task_ids=[5,7,8])))
                    if i == 2:
                        full = Path(proof['full'])
                        full.write_bytes(full.read_bytes() + b' ')
                        with self.assertRaisesRegex(ValueError, 'verified episode'):
                            campaign.run_p0(root, time.time()+20)
                        continue
                    campaign.run_p0(root, time.time()+20)
                    proof = json.loads((root/'spatial_p0.json').read_bytes())
                    self.assertTrue(proof['complete'])
                    self.assertEqual(proof['reused'], bool(i))
                    self.assertTrue(Path(proof['full']).is_relative_to(site/'library'))
                generate.assert_called_once()

    def test_early_manual_stop_evaluates_reached_milestones_and_final_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = root / 'formal_v3' / 'training'
            ms1 = training / 'action_milestones' / '240000'
            ms1.mkdir(parents=True)
            (ms1 / 'latest_weights.pt').write_bytes(b'w1')
            (ms1 / 'measurement.json').write_text(json.dumps(dict(
                target_policy_actions=240000, policy_step=180, known_action_steps=240500, known_reset_steps=1000)))
            ckpt = training / 'checkpoints'
            ckpt.mkdir(parents=True)
            (ckpt / 'latest_weights.pt').write_bytes(b'wf')
            (ckpt / 'manifest.json').write_text(json.dumps(dict(
                steps=dict(policy=320), metadata=dict(budget_status=dict(known_action_steps=410000, known_reset_steps=1800)))))
            render_dir = root / 'rendering'
            render_dir.mkdir()
            (render_dir / 'real-0.json').write_text(json.dumps(dict(backend='egl', physics_engine=dict(version='3.3.7'))))
            (root / 'training_queue_receipt.json').write_text(json.dumps(dict(
                all_owned_exited=True, acceptance=dict(passed=True), real_workers=1,
                started_ns=1, runner_final_state='stopped_by_user')))
            (root / 'experiment.json').write_text(json.dumps(dict(
                train_task_ids=[5, 7, 8], policy_action_budget=960000,
                action_milestones=[240000, 480000, 720000, 960000])))
            calls = []
            def fake_eval(out, *, suite337, weights, policy_step, greedy_only, task_ids, deadline_unix):
                calls.append((out.name, Path(weights).name, policy_step, greedy_only, task_ids))
                modes = {'greedy': {'successes': 105, 'episodes': 150, 'success_rate': 0.7}}
                if not greedy_only:
                    modes['stochastic'] = {'successes': 110, 'episodes': 150, 'success_rate': 0.733333}
                return {'by_mode': modes}
            with patch.object(campaign, '_run_weaver_public_p0_host', side_effect=fake_eval):
                campaign.run(root, time.time() + 100)
            self.assertEqual(calls, [
                ('frozen_actions_240000', 'latest_weights.pt', 180, True, (5, 7, 8)),
                ('frozen_stopped_step_320', 'latest_weights.pt', 320, False, (5, 7, 8)),
            ])
            report = json.loads((root / 'spatial_comparison.json').read_bytes())
            self.assertTrue(report['complete'])
            self.assertTrue(report['stopped_early'])
            self.assertEqual(len(report['milestones']), 2)
            self.assertTrue(report['milestones'][1]['stopped_early'])
            self.assertIn('stochastic', report['milestones'][1]['scores'])


if __name__ == '__main__':
    unittest.main()
