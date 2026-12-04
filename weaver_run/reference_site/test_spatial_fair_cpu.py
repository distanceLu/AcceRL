import json
import tempfile
import unittest
from pathlib import Path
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

if __name__ == "__main__":
    unittest.main()
