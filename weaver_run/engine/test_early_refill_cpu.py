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
