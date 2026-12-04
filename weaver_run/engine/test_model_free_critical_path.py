import unittest
import tempfile
import sqlite3
import json
from pathlib import Path

from model_free_critical_path import analyze, update_path, what_if


class CriticalPathTest(unittest.TestCase):
    def test_incomplete_gate_rank_and_request_evidence(self):
        s = 10**9
        with tempfile.TemporaryDirectory() as directory:
            dbfile = Path(directory) / "capture.sqlite"
            db = sqlite3.connect(dbfile)
            db.execute("create table events (id integer primary key, run_id,ts_ns,actor,actor_id,pid,kind,details_json,"
                       "model_version,start_ns,end_ns,workload,request_id,actual_batch,submitted_ns)")
            def add(ts, kind, data, *, rank=0, role="driver", pid=10, run="r", version=None,
                    start=None, end=None, workload=None, req=None, batch=None):
                values = [run,int(ts*s),role,str(rank),pid,kind,json.dumps(data),version,
                          None if start is None else int(start*s),None if end is None else int(end*s),
                          workload,req,batch,None]
                db.execute("insert into events values (null," + ",".join("?" for _ in values) + ")", values)
            add(1,"weight_publication_committed",dict(kind="policy",started_ns=0,ack_completed_ns=s),version=0)
            add(3,"model_free_update_admitted",dict(policy_step=1,shortage_wait_seconds=0.6,not_ready_polls=2))
            add(11,"weight_publication_committed",dict(kind="policy",started_ns=10*s,ack_completed_ns=11*s),version=1)
            add(2,"rollout_inventory_gate_decision",dict(revision=1,closed=False),role="policy_replay")
            add(5,"rollout_inventory_gate_decision",dict(revision=3,closed=True),role="policy_replay")
            for r in range(4):
                for t, tag in ((4,"begin"),(9 if r==0 else 8,"end")):
                    add(t,"split_serial_phase_"+tag,dict(policy_step=1,model="policy",rank=r),rank=r,
                        role="policy_trainer",pid=20+r)
            for kind, start, end, key in (("data_fetch",4,7,{}),("data_prepare",6,8,{"serial_phase_key":[1,"policy"]})):
                add(end,kind,dict(replay="policy",**key),start=start,end=end,role="policy_trainer",pid=20)
            add(6,"data_fetch",dict(replay="policy"),start=4,end=6,rank=1,role="policy_trainer",pid=999)
            add(6,"data_fetch",dict(replay="policy"),start=None,end=6,role="policy_trainer",pid=20)
            add(7,"data_fetch",dict(replay="policy"),start=4,end=7,role="policy_trainer",pid=20,run="other")
            add(10,"batch_dispatch",dict(request_ids=["req"]),role="policy_infer",start=10,workload="policy_infer",batch=1)
            add(9,"request_enqueue",{},role="policy_infer",start=9,workload="policy_infer",req="req")
            add(8,"request_submit",{},role="rollout",workload="policy_infer",req="req",run="other")
            add(12,"model_free_update_admitted",dict(policy_step=2))
            db.commit()
            db.close()
            report = analyze(dbfile, "r")
            row = report["steps"][0]["evidence"]
            self.assertEqual(row["gate_step_s"], {"open":0, "closed":6, "unknown":4})
            self.assertEqual(row["gate_before_admission_s"], {"open":0, "closed":0, "unknown":2})
            self.assertEqual(row["shortage"]["status"], "observed")
            self.assertAlmostEqual(row["shortage"]["other_before_admission_s"],1.4)
            gap = row["longest_dispatch_gap"]
            self.assertEqual((gap["seconds"],gap["before_admission_s"]), (9,2))
            self.assertEqual(gap["shortage_overlap_bounds_s"], [0.6,0.6])
            self.assertEqual(gap["gate_s"], {"closed":5,"open":0,"unknown":4})
            self.assertEqual(row["rank_data"][0]["union_s"],4)
            self.assertEqual(row["rank_data"][0]["fetch_prepare_overlap_s"],1)
            self.assertIsNone(row["rank_data"][1]["fetch_s"])
            self.assertEqual(row["any_rank_data_wall_s"],4)
            self.assertEqual(report["inference_request_sample"]["matched_ordered"],0)
            self.assertEqual(report["inference_request_sample"]["missing_submit"],1)
            self.assertIn(2, report["incomplete_steps"])
            self.assertEqual(report["evidence_missing"]["data_invalid_bounds"],1)
    def test_parallel_ranks_and_overlapping_waits(self):
        second = 10**9
        def step(late):
            return update_path(2, 0, second, 0.5, {r: (2*second, (late if r == 2 else 5)*second)
                                                   for r in range(4)}, (late+1)*second, (late+2)*second)
        slow, regular = step(8), step(5)
        self.assertEqual(slow['last_rank'], 2)
        self.assertEqual(sum(slow['serial_s'].values()), 10)
        self.assertEqual(slow['shortage_wait_s'], 0.5)
        self.assertEqual(what_if([regular, regular, slow])['replace_last_rank_duration_with_own_p50_s'], 3)
        with self.assertRaises(ValueError):
            update_path(2, 0, second, 0, {0: (second, 2*second)}, 2*second, 3*second)
