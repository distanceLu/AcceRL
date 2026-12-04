from contextlib import closing
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from spatial_startup_probe import STARTUP_LIMIT, comparison_limit, compile_evidence, stop_due, validate_recipe


class StartupProbeTest(unittest.TestCase):
    def test_fixed_cap_and_no_other_short_run_changes(self):
        self.assertEqual(comparison_limit(True, True), 660)
        self.assertEqual(comparison_limit(True, False), 1680)
        self.assertEqual(comparison_limit(False, False), 86400)
        with self.assertRaises(ValueError):
            comparison_limit(False, True)
        from spatial_startup_probe import RECIPE
        validate_recipe(dict(RECIPE))
        for field in ("model_free_opt","real_workers","trainer_mps_percent","real_sampling","compile_action_inference"):
            with self.assertRaises(ValueError, msg=field):
                validate_recipe({**RECIPE,field:None})

    def test_p2_ack_and_all_four_rank_first_update_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with closing(sqlite3.connect(path/"collection.sqlite")) as db:
                db.execute("create table events(actor,actor_id,run_id,kind,model_version,workload,ts_ns,details_json)")
                def add(actor,rank,kind,ver,details):
                    db.execute("insert into events values(?,?,?,?,?,NULL,?,?)",(actor,str(rank),"r",kind,ver,100+ver,json.dumps(details)))
                for step in range(2):
                    add("driver",0,"weight_publication_committed",step,dict(kind="policy",ack_completed_ns=100+step))
                db.commit()
                self.assertFalse(stop_due(path,"r"))
                add("driver",0,"weight_publication_committed",2,dict(kind="policy",ack_completed_ns=102))
                db.commit()
                self.assertTrue(stop_due(path,"r"))
                with self.assertRaises(ValueError):
                    compile_evidence(path,"r")
                for rank in range(4):
                    add("policy_trainer",rank,"policy_trainer_compiled",0,dict(rank=rank,compiled=True,shared=True,
                        inductor_cache_dir="shared/inductor",triton_cache_dir="shared/triton"))
                    add("policy_trainer",rank,"policy_trainer_compile_first_update",1,dict(rank=rank,registered=True,
                        optimizer_step=1,train_wall_s=8,counters_delta=dict(fxgraph_cache_hit=0,fxgraph_cache_miss=3,fxgraph_cache_bypass=0)))
                db.commit()
                out=compile_evidence(path,"r")
                self.assertEqual(out["ranks"]["0"]["counters"]["fxgraph_cache_hit"],0)
                self.assertEqual(len(out["ranks"]),4)
                add("policy_trainer",0,"policy_trainer_compile_first_update",1,dict(rank=0))
                db.commit()
                with self.assertRaises(ValueError):
                    compile_evidence(path,"r")


if __name__ == "__main__":
    unittest.main()
