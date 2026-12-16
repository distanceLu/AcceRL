"""Supply-aware policy replay selection, measured before leases are applied."""
import random
import unittest
from collections import Counter
from dataclasses import replace

from fresh_config import FreshConfig
from fresh_policy_replay import SegmentReplay, FreshReplayNotReady
from real_episode_sampling import GLOBAL_CHUNKS as B
from test_fresh_policy_replay_cpu import segment
from test_real_episode_sampling_cpu import FixedOffset


def replay(*parts, rng=None):
    cfg = FreshConfig.from_world_config({'backend': 'model_free'})
    store = SegmentReplay(sum(n for _, n in parts), cfg, rng=rng or random.Random(17))
    store.set_versions(22, 0)
    for i, (age, n) in enumerate(parts):
        store.add(segment(str(i), 'real', policy=22-age, count=n, terminal=True))
    return store


def draw(store):
    token, ids = store.reserve(B, real_sampling='supply_blocks')
    return token, ids, store.reservation_sampling[token]


class SupplyBlocks(unittest.TestCase):
    def test_exact_reserve_and_accounting(self):
        store = replay((6, B), (9, B))
        for sid in list(store.samples)[:B]:
            store.samples[sid]['uses'] = 1
        token, ids, audit = draw(store)
        self.assertEqual(len(set(ids)), B)
        self.assertTrue(all(x.startswith('0:') for x in ids))
        self.assertEqual(audit['actual'], 'supply_blocks')
        self.assertIsNone(audit['fallback_reason'])
        self.assertEqual(audit['supply_selected_old'], 0)
        self.assertEqual(audit['selected_first_use_chunks'], 0)
        self.assertEqual(audit['supply_candidate_next'], B)
        self.assertEqual(audit['supply_candidate_second'], B)
        self.assertEqual(audit['supply_candidate_slots'], 2 * B)
        self.assertEqual(sum(s['reserved'] for s in store.samples.values()), B)
        store.commit(token, ids[:144])
        store.cancel(token)
        self.assertEqual(sum(s['reserved'] for s in store.samples.values()), 0)
        self.assertEqual(sum(s['uses'] for s in store.samples.values()), B + 144)

    def test_outstanding_claim_blocks_second_use(self):
        store = replay((1, B), (9, B), rng=FixedOffset(1))
        for sid in list(store.samples)[:B]:
            store.samples[sid]['uses'] = 1
        store.samples['0:chunk0']['reserved'] = 1
        store.rng.offset = 1
        token, ids, audit = draw(store)
        self.assertEqual(audit['supply_candidate_slots'], 2 * B - 1)
        self.assertEqual(audit['supply_candidate_second'], B)
        self.assertEqual(audit['actual'], 'uniform_blocks')
        self.assertEqual(audit['fallback_reason'], 'young_reserve_insufficient')
        self.assertEqual(audit['supply_selected_old'], 1)
        self.assertEqual(audit['selected_first_use_chunks'], 1)
        self.assertNotIn('0:chunk0', ids)
        store.cancel(token)
        self.assertEqual(store.samples['0:chunk0']['reserved'], 1)

    def test_two_slots_are_not_two_distinct_batches(self):
        store = replay((6, B - 1), (7, 2), (11, 2))
        _, _, audit = draw(store)
        self.assertEqual(audit['supply_candidate_next'], B + 1)
        self.assertEqual(audit['supply_candidate_second'], B - 1)
        self.assertEqual(audit['supply_candidate_slots'], 2 * B)
        self.assertEqual(audit['fallback_reason'], 'young_reserve_insufficient')

    def test_lag_eight_is_young_but_not_reusable_on_next_version(self):
        store = replay((8, B), (9, 2))
        _, _, audit = draw(store)
        self.assertEqual(audit['supply_young_eligible'], B)
        self.assertEqual(audit['supply_candidate_slots'], 0)
        self.assertEqual(audit['fallback_reason'], 'young_reserve_insufficient')

    def test_fallback_draw_matches_uniform_when_no_candidate(self):
        for parts, reason in [([(0, B + 5)], 'all_young'), ([(0, B - 1), (9, 3)], 'young_batch_unavailable')]:
            store = replay(*parts)
            _, ids, audit = draw(store)
            other = replay(*parts)
            _, expected = other.reserve(B, real_sampling='uniform_blocks')
            self.assertEqual(ids, expected)
            self.assertEqual(store.rng.getstate(), other.rng.getstate())
            self.assertEqual(audit['actual'], 'uniform_blocks')
            self.assertEqual(audit['fallback_reason'], reason)
            self.assertIsNone(audit['supply_candidate_next'])

    def test_same_policy_age_holes_are_hard_constraints(self):
        store = replay((0, B), (16, 2), (17, 3), (-1, 1))
        store.samples['0:chunk0']['uses'] = 4
        store.samples['0:chunk1']['reserved'] = 4
        _, ids, audit = draw(store)
        self.assertEqual(audit['eligible_chunks'], B)
        self.assertEqual(audit['supply_selected_old'], 2)
        self.assertEqual(audit['supply_young_eligible'], B - 2)
        self.assertEqual(set(ids), {f'0:chunk{x}' for x in range(2, B)} | {'1:chunk0', '1:chunk1'})

    def test_uniform_inside_young_ring(self):
        store = replay((0, 301), (8, 1), (6, 300), (11, 10), rng=FixedOffset(4))
        hits = Counter()
        for pos in range(602):
            store.rng.offset = pos
            token, ids, audit = draw(store)
            self.assertEqual(audit['actual'], 'supply_blocks')
            self.assertEqual(len(set(ids)), B)
            hits.update(ids)
            store.cancel(token)
        young = {sid for sid in store.samples if not sid.startswith('3:')}
        self.assertEqual(hits, dict.fromkeys(young, B))

    def test_insufficient_and_unsupported_leave_no_lease(self):
        store = replay((4, B - 1))
        with self.assertRaises(FreshReplayNotReady):
            draw(store)
        self.assertFalse(store.reservations)
        store = replay((4, B))
        store.config = replace(store.config, replay_age_limits=False)
        with self.assertRaises(ValueError):
            draw(store)
        self.assertFalse(store.reservations)
