import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from weaver_run.reference_site import rlinf_spatial10_queue as queue, spatial_fair as fair
from weaver_run.reference_site.spatial_fair import (
    BATCH_SECONDS, CHECKPOINT_EVAL_SECONDS, WEAVER_SECONDS, candidates, winners, checked_weights
)


class FairCampaignTest(unittest.TestCase):
    def test_reservations_fit_four_gpu_hours(self):
        self.assertLessEqual(2 * WEAVER_SECONDS + CHECKPOINT_EVAL_SECONDS + BATCH_SECONDS, 4 * 3600)
        cases = candidates()
        self.assertLessEqual(sum(c.seconds for c in cases), BATCH_SECONDS)
        self.assertEqual(len(set(c.name for c in cases)), len(cases))
        self.assertEqual({c.micro for c in cases if c.mode == "async224full" and c.pipeline == 1 and c.mps == "off"}, {28, 56})
        self.assertTrue(any(c.pipeline == 2 for c in cases))
        mps = next(c for c in cases if c.mps == "on")
        self.assertTrue(any(c.mps == "off" and (c.mode,c.micro,c.pipeline) == (mps.mode,mps.micro,mps.pipeline) for c in cases))
        for mode in ("async224carry", "sync224full"):
            self.assertGreaterEqual(len({c.micro for c in cases if c.mode == mode}), 2)

    def test_partial_or_failed_results_cannot_win(self):
        rows = [
            dict(name="good",mode="sync224full",valid=True,unique_actions_s=40),
            dict(name="bad",mode="sync224full",valid=False,unique_actions_s=99),
            dict(name="other",mode="async224carry",valid=True,unique_actions_s=44),
        ]
        self.assertEqual(winners(rows), {"sync224full":"good","async224carry":"other"})

    def test_failed_training_receipt_cannot_certify_accuracy(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "training_queue_receipt.json").write_text(json.dumps(
                dict(all_owned_exited=True, acceptance=dict(passed=False), run_id="r")))
            with self.assertRaisesRegex(ValueError, "training acceptance"):
                checked_weights(root)

    def test_single_mps_retry_requires_failed_source_and_respects_remaining_budget(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path) / "261204_sp10_fair_mps_retry_s1"
            root.mkdir()
            source = root.parent / "261204_sp10_fair_native_s2"
            case = next(c for c in candidates() if c.name == "full_m28_mps100")
            arm = source / case.name
            (arm / "rollout_counters").mkdir(parents=True)
            report = arm / "short_result.json"
            receipt = dict(label=source.name, mode="fair-short-batch", position=160,
                           output=str(source), job_id="original-job")
            (source / "submission.json").write_text(json.dumps(receipt))
            spec = dict(mode=case.mode, micro=28, pipeline=1, mps="on", steps=16)
            row = dict(**spec, name=case.name, seconds=1050, valid=False, exit_status=1,
                       unique_actions_s=None, report=str(report))
            (source / "fair_short_summary.json").write_text(json.dumps(dict(candidates=[row])))
            report.write_text(json.dumps(dict(**spec, ok=False, error="MPS control failed")))
            self.assertEqual(queue.TIMEOUT_BY_MODE.get("fair-mps-retry"), 1200)
            with (patch.object(fair.subprocess, "check_output", return_value=fair.RLINF_COMMIT),
                  patch.object(fair.subprocess, "run") as admit):
                fair.check(root, "fair-mps-retry")
                admit.assert_called_once_with([*fair.candidate_argv(root, case), "--check-only"],
                                              check=True, timeout=140)
            with (patch.object(fair, "campaign_deadline", return_value=1150),
                  patch.object(fair.time, "time", return_value=1000),
                  patch.object(fair, "wait_cards_released"),
                  patch.object(fair, "run_candidate", return_value=dict(
                      name=case.name, mode=case.mode, valid=True, unique_actions_s=50)) as run):
                fair.run_mps_retry(root)
                args = run.call_args.args
                self.assertEqual(args[:2], (root, case))
                self.assertLess(args[2], 150)
                self.assertGreater(args[2], 0)
                run.assert_called_once()
            result = json.loads((root / "fair_short_summary.json").read_bytes())
            self.assertEqual([r["name"] for r in result["candidates"]], [case.name])
            with patch.object(fair, "campaign_deadline", return_value=0), patch.object(fair, "run_candidate") as run:
                with self.assertRaises(TimeoutError):
                    fair.run_mps_retry(root)
                run.assert_not_called()
            # Even an outer error must not repeat a measured or fully trained arm.
            report.write_text(json.dumps(dict(**spec, ok=False, error="late error",
                                             steady_unique_consumed_valid_actions_per_sec=50)))
            with self.assertRaises(ValueError):
                fair.failed_mps_candidate(root)
            report.write_text(json.dumps(dict(**spec, ok=False, error="late error")))
            counters = arm / "rollout_counters/worker-5.jsonl"
            counters.write_text("".join(json.dumps(dict(event="trained", rank=i, rank_update=16))+"\n"
                                        for i in range(4)))
            with self.assertRaises(ValueError):
                fair.failed_mps_candidate(root)

if __name__ == "__main__":
    unittest.main()
