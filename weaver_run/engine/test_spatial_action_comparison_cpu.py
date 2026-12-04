import json
import tempfile
import unittest
from pathlib import Path

from initial_state_scheduler import InitialStateScheduler
from spatial_action_comparison import preserve_milestone


class ComparisonTests(unittest.TestCase):
    def test_action_cap_reserves_concurrent_leases_and_refunds_unused_actions(self):
        scheduler = InitialStateScheduler(state_count=5, max_env_steps=110, policy_action_budget=10)
        a = scheduler.acquire("a", max_action_steps=6, reset_steps=10)
        b = scheduler.acquire("b", max_action_steps=6, reset_steps=10)
        self.assertEqual((a["max_action_steps"], b["max_action_steps"]), (6, 4))
        self.assertIsNone(scheduler.acquire("c"))
        scheduler.finish(a["token"], action_steps=2, reset_steps=10, success=True)
        c = scheduler.acquire("c", max_action_steps=8, reset_steps=10)
        self.assertEqual(c["max_action_steps"], 4)
        for lease in (b, c):
            scheduler.finish(lease["token"], action_steps=4, reset_steps=10, success=True)
        self.assertIsNone(scheduler.acquire("d"))
        restored = InitialStateScheduler.from_snapshot(scheduler.snapshot())
        self.assertEqual(restored.status()["known_action_steps"], 10)
        self.assertEqual(restored.status()["known_reset_steps"], 30)
        self.assertIsNone(restored.acquire("e"))

    def test_immutable_threshold_snapshot_records_actual_actions(self):
        with tempfile.TemporaryDirectory() as dump:
            folder = Path(dump) / "checkpoints"
            folder.mkdir()
            (folder / "latest_weights.pt").write_bytes(b"first")
            (folder / "manifest.json").write_text(json.dumps({"steps": {"policy": 32}, "metadata":
                {"budget_status": {"policy_action_budget": 1000000, "known_action_steps": 250037,
                                  "known_reset_steps": 17000}}}))
            path = preserve_milestone(folder, 250000)
            replacement = folder / "next"
            replacement.write_bytes(b"second")
            replacement.replace(folder / "latest_weights.pt")
            self.assertEqual((path / "latest_weights.pt").read_bytes(), b"first")
            self.assertEqual(json.loads((path / "measurement.json").read_text())["known_action_steps"], 250037)
