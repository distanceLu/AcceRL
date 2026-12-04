import unittest

import numpy as np

from weaver_run.reference_site.rlinf_counters.counts import valid_actions_before_reset, summarize_receipts


class RolloutCountTests(unittest.TestCase):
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
