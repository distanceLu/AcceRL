import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from weaver_run.reference_site.rlinf_counters.paper_task_subset import (
    parse_task_ids, chunk_task_histogram, read_training_task_histogram,
)


class PaperTaskSubsetTests(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(parse_task_ids(None))
        self.assertEqual(parse_task_ids("8,0,4"), (0, 4, 8))
        for invalid in ("0,4,4", "0,4,10", "0,4", [False, 4, 8], "0,,4"):
            with self.assertRaises(ValueError):
                parse_task_ids(invalid)

    def test_histogram_only_counts_valid_pre_reset_actions(self):
        task_ids = (0, 4, 8)
        self.assertEqual(chunk_task_histogram([0,4,8,4], [3,8,0,2], task_ids), {0:3,4:10,8:0})
        with self.assertRaises(ValueError):
            chunk_task_histogram([1,4,8], [0,0,0], task_ids)
        with tempfile.TemporaryDirectory() as tmp:
            records = [{"event":"env", "time_ns":15, "valid_actions":19, "task_valid_actions":{0:3,4:8,8:8}},
                       {"event":"env", "time_ns":17, "valid_actions":8, "task_valid_actions":{4:8}}]
            f = Path(tmp)/"worker-012.jsonl"
            f.write_text("".join(json.dumps(row)+"\n" for row in records))
            audit = read_training_task_histogram(tmp, task_ids, cutoff_ns=15)
            self.assertEqual(audit["generated_valid_actions"], 19)
            self.assertEqual(audit["by_task"], {"0":3, "4":8, "8":8})
            records[0]["task_valid_actions"] = {0:3,1:8,8:8}
            f.write_text(json.dumps(records[0])+"\n")
            with self.assertRaises(ValueError):
                read_training_task_histogram(tmp, task_ids, cutoff_ns=15)

    def test_shards_follow_official_seed_and_reset_identity(self):
        from weaver_run.reference_site.rlinf_spatial_eval import subset_shard_cases, match_subset_reference, group_case_batches
        cases = [
            dict(task_id=t, initial_state_id=s, mode=m, pair_id=f"{t}:{s}:{m}", env_seed=1000*t+s,
                 action_seed=100*t+s) for t in range(10) for s in range(50) for m in ("greedy", "stochastic")]
        task_ids = (0,4,8)
        good = [dict(c, initial_state_hash=c["pair_id"]) for c in cases]
        all_rows = []
        for i in range(4):
            rows = subset_shard_cases(cases, task_ids, i, 4)
            ref = match_subset_reference(rows, good)
            self.assertEqual(len(ref), len(rows))
            for mode in ("greedy","stochastic"):
                count = sum(r["mode"] == mode for r in rows)
                self.assertIn(count, (37,38))
            self.assertTrue(any(len(b) == 8 for b in group_case_batches(rows, 8, single_stochastic=True)))
            all_rows.extend(rows)
        self.assertEqual(len(all_rows), 300)
        self.assertEqual(len({x["pair_id"] for x in all_rows}), 300)
        good[-1]["action_seed"] = -1
        with self.assertRaises(ValueError):
            match_subset_reference([cases[-1]], good)

    def test_observer_uses_chunk_owner_before_native_autoreset_changes_task(self):
        import numpy as np
        import torch
        from weaver_run.reference_site.rlinf_counters import counts

        class AutoResetEnv:
            is_eval = False
            auto_reset = True
            num_envs = 3
            task_id_filter = [0, 4, 8]

            def reset(self, env_idx=None):
                self.task_ids = np.array([0, 4, 8])

            def chunk_step(self):
                self.task_ids[0] = 8
                valid = torch.tensor([[1,0], [1,1], [1,1]], dtype=torch.bool)
                dones = torch.zeros_like(valid)
                dones[0, -1] = True
                return [], valid.float(), dones, torch.zeros_like(valid), [{"valid_action_mask": valid}]

        with patch.dict(os.environ, ACCERL_TRAIN_TASK_IDS="0,4,8"), patch.object(counts, "emit") as emit:
            counts.observe_environment(AutoResetEnv)
            env = AutoResetEnv()
            env.reset()
            env.chunk_step()
            self.assertEqual(emit.call_args.kwargs["task_valid_actions"], {0:1, 4:2, 8:2})

    def test_batched_subset_keeps_each_stochastic_case_rng(self):
        from weaver_run.reference_site.rlinf_spatial_eval import group_case_batches
        cases = [dict(task_id=4, mode=m, action_seed=s) for m in ("greedy", "stochastic") for s in range(7)]
        batches = group_case_batches(cases, 4, single_stochastic=True)
        self.assertEqual([len(b) for b in batches], [4, 3] + [1] * 7)
        self.assertEqual([b[0]["action_seed"] for b in batches[2:]], list(range(7)))
        self.assertEqual([r for b in batches for r in b], cases)
