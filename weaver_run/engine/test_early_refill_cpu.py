"""CPU contract for bounded, opt-in episode grants while the inventory gate stays closed."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from real_collection import RealCollectionCoordinator, configured_early_refill
from test_fresh_policy_replay_cpu import runtime_replay_class
from test_model_free_foundation_cpu import POOL, collection_config, completion


class EarlyRefill(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {'ACCERL_DATA_DIR': tmp.name})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('ACCERL_POLICY_ACTION_BUDGET', None)

    def owner(self, mode='limited', **kwargs):
        return RealCollectionCoordinator(collection_config(**kwargs), early_refill=mode)

    def record(self, c):
        return c.pipeline_status()['budget']['early_refill']

    def closed(self, c, version=8, stock=1100, revision=1):
        c.set_fresh_replay_versions(version)
        c.set_rollout_gate(revision, True, version, stock)

    def test_environment_and_default(self):
        config = collection_config(initial_state_count=500)
        self.assertEqual(configured_early_refill({}, config, 'libero_spatial'), 'off')
        env = {'ACCERL_ROLLOUT_INVENTORY_GATE': '1', 'ACCERL_EARLY_REFILL': 'shadow',
               'ACCERL_ALL_SPATIAL_TASKS': '1'}
        self.assertEqual(configured_early_refill(env, config, 'libero_spatial'), 'shadow')
        for change in ({'ACCERL_EARLY_REFILL': 'bad'}, {'ACCERL_TRAINER_YIELD_GATE': '1'},
                       {'ACCERL_TRAINER_YIELD_CONTROL': 'threshold'}, {'ACCERL_ALL_SPATIAL_TASKS': '0'},
                       {'ACCERL_ROLLOUT_INVENTORY_GATE': '0'}):
            with self.assertRaises(ValueError):
                configured_early_refill(dict(env, **change), config, 'libero_spatial')
        with self.assertRaises(ValueError):
            configured_early_refill(env, config, 'libero_10')
        with self.assertRaises(ValueError):
            self.owner('invalid')
        with self.assertRaises(ValueError):
            RealCollectionCoordinator(config, early_refill='limited', real_episodes_per_minute=10)
        c = RealCollectionCoordinator(collection_config())
        c.set_fresh_replay_versions(10)
        c.set_rollout_gate(1, True)
        self.assertIsNone(c.acquire_real('old', POOL))
        self.assertNotIn('early_refill', c.pipeline_status()['budget'])

    def test_shadow_counts_opportunities_not_polling_and_reserves_nothing(self):
        c = self.owner('shadow')
        self.closed(c)
        for i in range(12):
            self.assertIsNone(c.acquire_real(i, POOL))
        self.assertEqual(c.pipeline_status()['initial_states']['episodes_assigned'], 0)
        self.assertEqual(self.record(c)['candidate_versions'], 1)
        self.assertEqual(self.record(c)['grants'], 0)
        self.assertEqual(self.record(c)['last_candidate']['eligible_next'], 1100)
        self.closed(c, 9, revision=2)
        self.assertIsNone(c.acquire_real(0, POOL))
        self.assertEqual(self.record(c)['candidate_versions'], 2)
        c.set_rollout_gate(3, False, 9, 600)
        self.assertIsNotNone(c.acquire_real(0, POOL))
        self.assertEqual(self.record(c)['grants'], 0)

    def test_version_gate_stock_and_stale_notifications(self):
        c = self.owner()
        self.closed(c, 7)
        self.assertIsNone(c.acquire_real(0, POOL))
        c.set_fresh_replay_versions(8)
        self.assertIsNone(c.acquire_real(0, POOL))
        self.closed(c, 8, 1153, 3)
        c.set_rollout_gate(2, True, 8, 1152)
        self.assertIsNone(c.acquire_real(0, POOL))
        self.closed(c, 8, 1152, 4)
        a = c.acquire_real(0, POOL)
        self.assertIsNotNone(a)
        self.assertEqual(a, c.acquire_real(0, POOL))
        c.set_rollout_gate(5, True, 8, 1160)
        self.assertIsNone(c.acquire_real(1, POOL))
        c.set_rollout_gate(6, True, 8, 850)
        self.assertIsNotNone(c.acquire_real(1, POOL))
        self.assertTrue(c.pipeline_status()['budget']['rollout_gate_closed'])
        c.set_rollout_gate(7, False, 8, 700)
        self.closed(c, 8, 1152, 8)
        self.assertIsNone(c.acquire_real(2, POOL))
        self.closed(c, 9, 1152, 9)
        self.assertIsNotNone(c.acquire_real(2, POOL))
        self.assertIsNone(c.acquire_real(3, POOL))
        self.assertEqual(self.record(c)['grants'], 3)
        self.assertEqual(self.record(c)['version_grants'], 1)
        self.assertEqual(self.record(c)['last_grant']['active_real'], 2)

    def test_grants_survive_completion_and_budget_denial_does_not_spend(self):
        c = self.owner()
        self.closed(c)
        for i in range(2):
            lease = c.acquire_real(i, POOL)
            c.finish_real_episode(lease['token'], completion(lease, episode_id=str(i)))
        self.assertIsNone(c.acquire_real(2, POOL))
        self.assertEqual(self.record(c)['grants'], 2)
        self.closed(c, 9, revision=2)
        with patch.object(c.initial_state_scheduler, 'acquire', return_value=None):
            self.assertIsNone(c.acquire_real(3, POOL))
        self.assertEqual(self.record(c)['grants'], 2)
        self.assertIsNotNone(c.acquire_real(3, POOL))
        self.assertEqual(self.record(c)['grants'], 3)

    def test_pause_stop_inflight_and_budget(self):
        c = self.owner(real_env_step_budget=30, max_real_in_flight=1)
        self.closed(c)
        c.set_paused(True)
        self.assertIsNone(c.acquire_real(0, POOL))
        self.assertEqual(self.record(c)['candidate_versions'], 0)
        c.set_paused(False)
        a = c.acquire_real(0, POOL)
        self.assertIsNone(c.acquire_real(1, POOL))
        c.finish_real_episode(a['token'], completion(a))
        b = c.acquire_real(1, POOL)
        c.finish_real_episode(b['token'], completion(b, episode_id='b'))
        self.assertTrue(c.acquire_real(2, POOL)['budget_exhausted'])
        self.assertEqual(self.record(c)['grants'], 2)
        c.stop_pipeline()
        self.assertTrue(c.acquire_real(3, POOL)['stopped'])

    def test_policy_budget_blocks_grants(self):
        with patch.dict(os.environ, ACCERL_POLICY_ACTION_BUDGET='5'):
            c = self.owner()
            self.closed(c)
            a = c.acquire_real(0, POOL)
            c.finish_real_episode(a['token'], completion(a))
            self.closed(c, 9, revision=2)
            self.assertIsNone(c.acquire_real(1, POOL))
            self.assertEqual(self.record(c)['grants'], 1)
            self.assertEqual(self.record(c)['candidate_versions'], 1)

    def test_replay_notifies_while_closed_on_stock_change(self):
        c = self.owner()
        c.set_fresh_replay_versions(8)
        replay = runtime_replay_class()(64)
        stock = dict(eligible_now=1300, eligible_next=1153, next_two_versions_ready=True, policy_version=8)
        replay.fresh_store = SimpleNamespace(model_free_inventory=lambda batch: dict(stock))
        replay.telemetry = SimpleNamespace(event=lambda *a, **kw: None)
        collector = SimpleNamespace(set_rollout_gate=SimpleNamespace(remote=c.set_rollout_gate))
        replay.configure_rollout_inventory_gate(collector, 576, early_refill='limited')
        self.assertIsNone(c.acquire_real(0, POOL))
        stock['eligible_next'] = 1100
        replay._update_rollout_gate('reserved')
        self.assertIsNotNone(c.acquire_real(0, POOL))
        stock['eligible_next'] = 1170
        replay._update_rollout_gate('added')
        self.assertIsNone(c.acquire_real(1, POOL))
        stock['eligible_next'] = 720
        replay._update_rollout_gate('reserved')
        self.assertIsNotNone(c.acquire_real(1, POOL))
        self.assertEqual(self.record(c)['grants'], 1)
        self.assertFalse(c.pipeline_status()['budget']['rollout_gate_closed'])

    def test_decision_log_records_first_poll_without_flood_and_matches_allocation(self):
        from weaver_run.reference_site.refill_audit import summarize
        c = self.owner()
        self.closed(c, 8, stock=1170)
        for _ in range(100):
            self.assertIsNone(c.acquire_real(0, POOL))
        c.set_rollout_gate(2, True, 8, 900)
        lease = c.acquire_real(0, POOL)
        self.assertEqual(c.acquire_real(0, POOL), lease)
        self.assertNotIn('events', self.record(c))
        audit = c.pipeline_status(drain_refill_log=True)['budget']['early_refill']
        rows = audit['events']
        self.assertEqual([x['reason'] for x in rows], ['high_stock', 'candidate', 'granted'])
        self.assertEqual([x['seq'] for x in rows], [1, 2, 3])
        self.assertEqual(rows[2]['allocation_id'], lease['initial_state']['allocation_id'])
        self.assertLessEqual(rows[1]['ts_ns'], rows[2]['ts_ns'])
        self.assertEqual(rows[0]['eligible_next'], 1170)
        self.assertEqual(rows[1]['active_real'], 0)
        self.assertGreater(rows[1]['env_steps_left'], 0)
        self.assertEqual(c.pipeline_status(drain_refill_log=True)['budget']['early_refill']['events'], [])
        c.finish_real_episode(lease['token'], completion(lease))
        c.set_rollout_gate(3, False, 8, 650)
        completion_audit = c.pipeline_status(drain_refill_log=True)['budget']['early_refill']
        rows = completion_audit['events']
        self.assertEqual([x['reason'] for x in rows], ['completed'])
        self.assertEqual(rows[0]['allocation_id'], lease['initial_state']['allocation_id'])
        start = rows[0]['granted_ns']
        replay = {rows[0]['episode_id']: (start+50, start+90, rows[0]['action_steps'], 2)}
        result = summarize('limited', [(8, audit), (9, completion_audit)], replay)
        self.assertEqual(result['max_per_version'], 1)
        self.assertEqual(result['details'][0]['used_actions'], 2)
        self.assertEqual(result['outstanding_at_last_snapshot'], 0)
        with self.assertRaises(ValueError):
            summarize('limited', [(9, completion_audit)], replay)
        with self.assertRaises(ValueError):
            summarize('shadow', [(8, audit)], replay)

    def test_terminal_log_includes_grants_after_last_report_and_counts_closures(self):
        from weaver_run.reference_site.refill_audit import summarize
        c = self.owner(max_real_in_flight=4)
        self.closed(c, 9, stock=830)
        before = c.pipeline_status(drain_refill_log=True)['budget']['early_refill']
        a = c.acquire_real(0, POOL)
        c.acquire_real(1, POOL)
        self.closed(c, 10, stock=970, revision=2)
        c.acquire_real(2, POOL)
        c.set_paused(True)
        c.finish_real_episode(a['token'], completion(a))
        end = c.stop_pipeline()['budget']['early_refill']
        self.assertEqual(end['outstanding'], 0)
        self.assertFalse(before['events'])
        gates = {1: dict(closed=True, policy_version=9, eligible_next=830, reason='published'),
                 2: dict(closed=True, policy_version=10, eligible_next=970, reason='reserved')}
        result = summarize('limited', [(9, before), (10, end)], {}, final=True, gates=gates)
        self.assertEqual(result['grants'], 3)
        self.assertEqual(result['counts']['cancelled'], 2)
        self.assertEqual(result['versions_first_candidate_active'], 1)
        self.assertEqual(result['closures_first_candidate_original_active'], 0)
        self.assertEqual(len(result['first_candidate_by_closure']), 1)
        self.assertEqual(result['reserved_candidate_versions'], 1)
        self.assertEqual(result['candidate_events_by_source'], {'published': 2, 'reserved': 1})
        with self.assertRaisesRegex(ValueError, 'Gate receipt'):
            summarize('limited', [(10, end)], {}, final=True, gates={})

    def test_first_two_window_survives_revisions_and_logging_and_expires(self):
        from weaver_run.reference_site.refill_audit import summarize
        c = self.owner('first-two')
        self.closed(c, 8, stock=1290)
        self.assertIsNone(c.acquire_real(0, POOL))
        logs = []
        index = 0
        for version in (9, 10, 11, 12):
            self.closed(c,version,stock=910,revision=version)
            for _ in range(3):
                lease = c.acquire_real(0,POOL)
                if lease:
                    index += 1
                    c.finish_real_episode(lease['token'],completion(lease,episode_id=f'first-{index}'))
            logs.append((version,c.pipeline_status(drain_refill_log=True)['budget']['early_refill']))
        self.assertEqual(index,4)
        self.assertEqual(self.record(c)['candidate_versions'],2)
        self.assertEqual(logs[-1][1]['events'][0]['reason'],'window_expired')
        c.set_rollout_gate(13,False,12,600)
        self.closed(c,13,stock=1030,revision=14)
        self.assertIsNotNone(c.acquire_real(1,POOL))
        logs.append((13,c.stop_pipeline()['budget']['early_refill']))
        result = summarize('first-two',logs,{},final=True)
        self.assertEqual(result['grants'],5)
        self.assertEqual(result['max_per_closure'],4)
        self.assertEqual(result['max_per_version'],2)
        self.assertEqual(result['counts']['window_expired'],2)
        logs[-2][1]['events'][0]['first_eligible_version'] = 12
        with self.assertRaisesRegex(ValueError,'expired'):
            summarize('first-two',logs,{},final=True)

    def test_first_two_counts_consecutive_versions_not_only_low_inflight_versions(self):
        c = self.owner('first-two')
        self.closed(c,8)
        self.assertIsNotNone(c.acquire_real(0,POOL))
        self.closed(c,10,stock=942,revision=2)
        self.assertIsNone(c.acquire_real(1,POOL))
        self.assertEqual(self.record(c)['grants'],1)
        self.assertEqual(self.record(c)['candidate_versions'],1)
        c.stop_pipeline()

    def test_shadow_event_buffer_is_bounded_and_never_grants(self):
        c = self.owner('shadow')
        self.closed(c, 9)
        for revision in range(2, 302):
            c.set_rollout_gate(revision, True, 9, 900)
            self.assertIsNone(c.acquire_real(0, POOL))
        data = c.pipeline_status(drain_refill_log=True)['budget']['early_refill']
        self.assertEqual(data['grants'], 0)
        self.assertEqual(data['candidate_versions'], 1)
        self.assertEqual(len(data['events']), 128)
        self.assertEqual(data['dropped_events'], 172)
        self.assertEqual(data['events'][-1]['seq'], 300)
        self.assertEqual(data['events'][-1]['reason'], 'candidate')
        from weaver_run.reference_site.refill_audit import summarize
        with self.assertRaisesRegex(ValueError, 'Lost'):
            summarize('shadow', [(9, data)], {})
        off = self.owner('off')
        self.assertNotIn('early_refill', off.pipeline_status(drain_refill_log=True)['budget'])
