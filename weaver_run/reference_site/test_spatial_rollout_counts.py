import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from weaver_run.reference_site.rlinf_counters.counts import valid_actions_before_reset, summarize_receipts
from weaver_run.reference_site.rlinf_counters import counts


class RolloutCountTests(unittest.TestCase):
    def test_checkpoint_attributes_updates_by_rank_and_generation_by_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events = [
                dict(event="env", time_ns=10, valid_actions=5, simulator_actions=8),
                dict(event="env", time_ns=30, valid_actions=3, simulator_actions=8),
                dict(event="trained", time_ns=12, rank=0, rank_update=1, chunks=[[5, 5]]),
                dict(event="trained", time_ns=18, rank=0, rank_update=2, chunks=[[5, 5]]),
            ]
            (root/"worker-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
            self.assertTrue(hasattr(counts, "counts_at_checkpoints"))
            records = counts.counts_at_checkpoints(root, [(1,20),(2,35)], world_size=1)
            self.assertEqual([r["generated_valid_actions"] for r in records], [5, 8])
            self.assertEqual([r["consumed_valid_actions_with_reuse"] for r in records], [5, 10])
            self.assertEqual([r["unique_consumed_valid_actions"] for r in records], [5, 5])
            with self.assertRaises(ValueError):
                counts.counts_at_checkpoints(root, [(3,40)], world_size=1)

    def test_done_slot_stays_dead_until_next_full_window(self):
        alive = np.array([True, True])
        mask = np.array([[True, False, False], [True, True, True]])
        first = valid_actions_before_reset(mask, np.array([True, False]), alive, False)
        second = valid_actions_before_reset(~np.zeros_like(mask), np.array([False, False]), alive, False)
        self.assertEqual(first.tolist(), [1, 3])
        self.assertEqual(second.tolist(), [0, 3])

    def test_auto_reset_keeps_new_episode_after_partial_chunk(self):
        alive = np.array([True])
        self.assertEqual(valid_actions_before_reset(np.array([[True, False]]), np.array([True]), alive, True).tolist(), [1])
        self.assertEqual(valid_actions_before_reset(np.array([[True, True]]), np.array([False]), alive, True).tolist(), [2])

    def test_global_unique_counts_exclude_reuse_and_padding(self):
        events = [
            {"event": "env", "simulator_actions": 16, "valid_actions": 7},
            {"event": "trained", "chunks": [[5, 3], [6, 4]]},
            {"event": "trained", "chunks": [[6, 4], [7, 0]]},
        ]
        report = summarize_receipts(events)
        self.assertEqual(report["unique_consumed_valid_actions"], 7)
        self.assertEqual(report["consumed_valid_actions_with_reuse"], 11)
        self.assertEqual(report["unique_consumed_nonpadding_chunks"], 2)
        self.assertEqual(report["simulator_actions"], 16)


if __name__ == "__main__":
    unittest.main()
