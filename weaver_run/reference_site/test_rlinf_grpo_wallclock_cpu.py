import json
import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from weaver_run.reference_site import rlinf_spatial10_run as run
from weaver_run.reference_site.rlinf_counters import matched


class WallclockGrpoTests(unittest.TestCase):
    def test_geometry_keeps_four_optimizer_steps(self):
        base = run.training_arm(run.GRPO_MODE, "tuned", 41, "sync")
        wide = run.training_arm(run.GRPO_MODE, "tuned", 41, "sync", grpo_wallclock_g16=True)
        for arm, epochs in ((base, 1), (wide, 4)):
            schedule = run.compute_training_schedule(arm, save_interval=1, match_generated_actions=True)
            self.assertEqual(schedule["slots_per_step"], 32 * 512 * epochs)
            self.assertEqual(schedule["slots_per_step"] // 8 // arm["global_batch_size"], 4)
        self.assertIn("env.train.rollout_epoch=4", run.arm_hydra_overrides(
            wide, max_steps=61, save_interval=1, critic_warmup_steps=0))
        self.assertEqual(schedule["wallclock_minutes"], [30, 60, 90, 120])
        self.assertNotIn("generated_action_target", schedule)

    def test_anchor_uses_the_exact_active_reservation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "db"
            with sqlite3.connect(path) as db:
                db.execute("create table jobs (submission_id text, state text, started_ns integer)")
                db.execute("insert into jobs values ('weaver-rlinf-sp10-current','running',1000)")
            db.close()
            self.assertEqual(run.dispatcher_start_ns("current", path), 1000)
            with self.assertRaises(ValueError):
                run.dispatcher_start_ns("other", path)

    def test_clock_crossings_ignore_action_target_and_save_before_graceful_stop(self):
        class Runner:
            max_steps = 9
            def _save_checkpoint(self):
                self.saves.append(self.global_step)
            def _log_step_metrics(self):
                pass
            def _finish_run(self):
                self.finished = True
            def run(self):
                self.saves = []
                for self.global_step in range(1, self.max_steps + 1):
                    self._save_checkpoint()
                    self._log_step_metrics()
                self._finish_run()

        ticks = [25, 32, 106, 123]
        minute_ns = 60_000_000_000
        start_ns = 1000
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            schedule = {"max_steps": 9, "wallclock_minutes": [30, 60, 90, 120],
                        "dispatcher_started_ns": start_ns}
            def reader(counter, step):
                counter.last_cutoff = start_ns + ticks[step-1] * minute_ns
                counter.generated = 5000 * step
                return counter.last_cutoff, counter.generated
            with patch.object(matched.UpdateCounts, "read_update", reader), patch.dict(
                    os.environ, ACCERL_GRPO_DISPATCHER_STARTED_NS=str(start_ns)):
                matched.install_runner(SimpleNamespace(EmbodiedRunner=Runner), run.GRPO_MODE, 100, output)
                r = Runner()
                # Nonfinal checkpoint handling resolves the real logger path.
                r.cfg = SimpleNamespace(runner=SimpleNamespace(logger=SimpleNamespace(
                    log_path=str(output), experiment_name="clock_test")))
                r.run()
            self.assertTrue(r.finished)
            rows = matched.read_boundaries(output, schedule, run.GRPO_MODE)
            self.assertEqual(r.saves, [2, 3, 4])
            self.assertEqual([x.get("pruned_nonfinal_dcp") for x in rows], [False, False, None])
            self.assertTrue(rows[-1]["retained_final_optimizer_state"])
            self.assertEqual([row["crossed_wall_minutes"] for row in rows], [[30], [60, 90], [120]])
            self.assertTrue(all(row["checkpoint_completed_ns"] >= row["update_completed_ns"] for row in rows))

    def test_coverage_validates_all_rank_epoch_receipts(self):
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import read_grpo_group_coverage
        with TemporaryDirectory() as tmp:
            records = []
            for rank in range(4):
                keys = [[5, rank], [7, rank], [5, rank], [8, rank]]
                records.append(dict(event="grpo_groups", rank_update=1, rank=rank, group_size=8, groups=4,
                                    kept_groups=2, task_trial_ids=keys, kept_task_trial_ids=keys[1::2]))
            path = Path(tmp) / "worker-1.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            summary = read_grpo_group_coverage(tmp, (5, 7, 8), steps=1, epochs=4)
            self.assertEqual((summary["raw_groups"], summary["raw_unique_states"]), (16, 12))
            self.assertEqual(summary["kept_by_task_and_update"][1], {5: 0, 7: 4, 8: 4})
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_grpo_group_coverage(tmp, (5, 7, 8), steps=2, epochs=4)
