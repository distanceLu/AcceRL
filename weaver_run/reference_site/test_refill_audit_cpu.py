import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from weaver_run.reference_site.refill_audit import audit, summarize


class RefillAudit(unittest.TestCase):
    def test_count_only_without_any_midrun_closures(self):
        state = dict(mode="shadow", dropped_events=0, grants=0, candidate_versions=0,
                     outstanding=0, events=[])
        result = summarize("shadow", [(1, state)], {})
        self.assertEqual(result["candidate_versions"], 0)
        self.assertEqual(result["grants"], 0)
        bad = dict(state, events=[dict(seq=1, reason="cancelled", policy_version=8, allocation_id=3)])
        with self.assertRaises(ValueError):
            summarize("shadow", [(1, bad)], {})

    def test_replay_join_and_incomplete_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training_queue_receipt.json").write_text(json.dumps({"run_id": "a"}))
            (root / "experiment.json").write_text(json.dumps({"git_commit": "e" * 40, "early_refill": "limited"}))
            train = root / "formal_v3/training"
            train.mkdir(parents=True)
            data = dict(policy_version=10, gate_policy_version=10, eligible_next=960, pending_episode_count=0,
                        closed=True, revision=7)
            first = [dict(**data, seq=1, reason="candidate", active_real=0),
                     dict(**data, seq=2, reason="granted", active_real=1,
                          allocation_id=8, granted_version=10, granted_ns=100)]
            second = [dict(seq=3, reason="completed", policy_version=11, allocation_id=8, action_steps=12,
                           episode_id="ep", granted_ns=100, ts_ns=200)]
            db = sqlite3.connect(train / "collection.sqlite")
            db.execute("create table events (id,run_id,workload,kind,ts_ns,details_json)")
            db.execute("create table replay_samples (run_id,replay,episode_id,added_ns,first_used_ns,policy_uses,versions_json)")
            def append(step, events, outstanding, kind='data_pipeline_status'):
                ref = dict(mode="limited", events=events, outstanding=outstanding, dropped_events=0,
                           grants=1, candidate_versions=1)
                db.execute("insert into events values(?, 'a', null, ?, ?, ?)",
                           (step,kind,step,json.dumps(dict(policy_step=step,budget=dict(early_refill=ref)))))
                db.commit()
            try:
                append(10, first, 1)
                self.assertEqual(audit(root)["details"][0]["outcome"], "pending_at_last_snapshot")
                self.assertFalse(audit(root)["final_snapshot"])
                db.execute("insert into events values(9, 'a', null, 'rollout_inventory_gate_decision', 9, ?)",
                           (json.dumps(dict(data, reason='reserved')),))
                db.executemany("insert into replay_samples values('a','policy','ep',?, ?, ?, ?)",
                               [(150,250,1,'{"executed_actions":8}'), (150,None,0,'{"executed_actions":4}')])
                append(11, second, 0, 'early_refill_final')
                result = audit(root)
                self.assertTrue(result["final_snapshot"])
                self.assertEqual(result["reserved_candidate_versions"], 1)
                self.assertEqual(result["candidate_versions"], 1)
                self.assertEqual(result["details"][0]["used_actions"], 8)
                self.assertAlmostEqual(result["details"][0]["first_use_s"], 150e-9, places=12)
                for sample in [(150,90,12,8), (210,250,12,8), (150,None,12,8),
                               (150,250,12,0), (150,250,12,13)]:
                    state = dict(mode="limited", events=first+second, outstanding=0,
                                 dropped_events=0, grants=1, candidate_versions=1)
                    with self.assertRaisesRegex(ValueError, 'Replay mismatch'):
                        summarize('limited', [(11, state)], {'ep': sample})
                append(12, [], 0)
                with self.assertRaisesRegex(ValueError, 'after shutdown'):
                    audit(root)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
