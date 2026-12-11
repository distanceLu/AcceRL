import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from weaver_run.reference_site.rlinf_counters.paper_task_subset import grouped_rollout_states


class GroupedRolloutTests(unittest.TestCase):
    def test_epoch_and_rank_groups_keep_one_task_and_trial(self):
        # Two rollout epochs, two chunks per epoch, two independent groups per rank.
        keys = np.array([[[5, 2], [7, 2]], [[8, 21], [5, 7]]], dtype=np.int64)
        trace = np.repeat(np.repeat(keys, 8, axis=1), 2, axis=0)
        result = grouped_rollout_states(trace, rollout_epoch=2, group_size=8)
        np.testing.assert_array_equal(result, keys.reshape(-1, 2))

    def test_mixed_task_trial_or_incomplete_group_is_rejected(self):
        trace = np.tile([[[5, 1]]], (4, 8, 1))
        broken = trace.copy()
        broken[:, 7, 1] = 2
        with self.assertRaises(ValueError):
            grouped_rollout_states(broken, rollout_epoch=1, group_size=8)
        broken = trace.copy()
        broken[-1, :, 0] = 7
        with self.assertRaises(ValueError):
            grouped_rollout_states(broken, rollout_epoch=1, group_size=8)
        with self.assertRaises(ValueError):
            grouped_rollout_states(trace[:, :-1], rollout_epoch=1, group_size=8)

    def test_actor_checks_observed_groups_and_keeps_action_receipts(self):
        import os
        import torch
        from weaver_run.reference_site.rlinf_counters import counts

        class Actor:
            _rank = 1

            def _process_received_rollout_batch(self, batch, spec):
                return batch, {}

        counts.observe_batch(Actor)
        actor = Actor()
        spec = SimpleNamespace(cfg=SimpleNamespace(group_size=8, rollout_epoch=1))
        trace = torch.zeros(2, 16, 4, dtype=torch.int64)
        trace[..., 0] = torch.arange(32).reshape(2, 16)
        trace[..., 1] = 3
        trace[:, :8, 2:] = torch.tensor([5, 9])
        trace[:, 8:, 2:] = torch.tensor([7, 43])
        loss_mask = torch.zeros(2, 16, 8, dtype=torch.bool)
        loss_mask[0, 8:, 0] = True
        batch = {"trajectory_infos": {counts.TRACE: trace}, "loss_mask": loss_mask}
        with patch.dict(os.environ, ACCERL_TRAIN_TASK_IDS="5,7,8"), patch.object(counts, "emit") as emit:
            processed, _ = actor._process_received_rollout_batch(batch, spec)
        self.assertNotIn("trajectory_infos", processed)
        self.assertEqual(actor._accerl_batch, [[i, 3] for i in range(32)])
        self.assertEqual(emit.call_args.kwargs["task_trial_ids"], [[5, 9], [7, 43]])
        self.assertEqual(emit.call_args.kwargs["kept_groups"], 1)

    def test_four_epoch_group_receipt_preserves_the_retained_initial_states(self):
        import os
        import torch
        from weaver_run.reference_site.rlinf_counters import counts

        class Actor:
            _rank = 2
            def _process_received_rollout_batch(self, batch, spec):
                # Upstream moves epoch from the time axis into its batch axis.
                mask = torch.zeros((2, 32, 8), dtype=torch.bool)
                mask[0, 8:16, 0] = True
                mask[0, 24:, 0] = True
                return {"loss_mask": mask}, {}

        counts.observe_batch(Actor)
        trace = torch.zeros((8, 8, 4), dtype=torch.int64)
        states = [[5, 1], [7, 2], [8, 3], [5, 4]]
        for epoch, key in enumerate(states):
            trace[2*epoch:2*epoch+2, :, 2:] = torch.tensor(key)
        spec = SimpleNamespace(cfg=SimpleNamespace(group_size=8, rollout_epoch=4))
        with patch.dict(os.environ, ACCERL_TRAIN_TASK_IDS="5,7,8"), patch.object(counts, "emit") as emit:
            Actor()._process_received_rollout_batch({"trajectory_infos": {counts.TRACE: trace}}, spec)
        receipt = emit.call_args.kwargs
        self.assertEqual(receipt["task_trial_ids"], states)
        self.assertEqual(receipt["kept_task_trial_ids"], [[7, 2], [5, 4]])
        self.assertEqual(receipt["rank_update"], 1)
        self.assertEqual(receipt["kept_groups"], 2)
