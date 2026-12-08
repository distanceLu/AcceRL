import json
import tempfile
import unittest
from pathlib import Path

from initial_state_scheduler import InitialStateScheduler
from spatial_action_comparison import action_milestones, preserve_milestone


class ComparisonTests(unittest.TestCase):
    def test_completion_requires_all_generated_actions_in_the_selected_tasks(self):
        from model_free_completion import validate_automatic_completion
        ids = [5, 7, 8]
        visits = {str(50 * task + offset): 1 for task in ids for offset in range(50)}
        scope = dict(task_ids=ids, registered_states=500, pool_sha256="a" * 64,
                     assigned_state_counts=visits, completed_state_counts=visits, assigned_episodes=150,
                     completed_episodes=150, action_steps=240000, settling_steps=1500,
                     policy_actions_by_task={"5": 80000, "7": 70000, "8": 90000})
        budget = dict(initialized=True, reset_steps=10, policy_action_budget=240000, known_action_steps=240000,
                      known_reset_steps=1500, max_env_steps=2640000, consumed_env_steps=241500,
                      available_env_steps=2398500, active_real=0, episodes_inflight=0, reserved_env_steps=0,
                      conservative_unknown_env_steps=0, episodes_cancelled=0, train_task_subset_scope=scope)
        details = dict(model_free=True, stop_reason="policy_action_budget_exhausted", budget_status=budget)
        state = dict(model_free=True, spatial_comparison=True, all_spatial_tasks=True, train_task_ids=ids,
                     policy_action_budget=240000, pipeline_config=dict(train_task_ids=ids,
                     real_env_step_budget=2640000, real_training_action_horizons_by_task=[220] * 10))
        self.assertEqual(validate_automatic_completion(details, state)["train_task_subset_scope"], scope)
        scope["policy_actions_by_task"]["7"] -= 1
        with self.assertRaisesRegex(RuntimeError, "executed policy actions"):
            validate_automatic_completion(details, state)

    def test_reduced_budget_preserves_exact_quarters_and_rejects_other_runs(self):
        self.assertEqual(action_milestones(240000), (60000, 120000, 180000, 240000))
        with tempfile.TemporaryDirectory() as dump:
            folder = Path(dump) / "checkpoints"
            folder.mkdir()
            (folder / "latest_weights.pt").write_bytes(b"weights")
            (folder / "manifest.json").write_text(json.dumps({"steps": {"policy": 73}, "metadata":
                {"budget_status": {"policy_action_budget": 240000, "known_action_steps": 60017,
                                  "known_reset_steps": 3400}}}))
            with self.assertRaises(ValueError):
                preserve_milestone(folder, 60000)
            self.assertTrue((preserve_milestone(folder, 60000, 240000) / "measurement.json").is_file())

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

    def test_consumption_counts_distinct_actions_on_first_use_only(self):
        import numpy as np
        from types import SimpleNamespace
        from spatial_action_comparison import consumed_sample_counts
        masks = np.zeros((2, 8, 7), dtype=bool)
        masks[0, :2, :] = True
        masks[1, 0, 3] = True
        store = SimpleNamespace(versions=(8,), segments={"episode": SimpleNamespace(action_mask=masks)},
            samples={"a": {"segment_id": "episode", "index": 0, "uses": 1},
                     "b": {"segment_id": "episode", "index": 1, "uses": 3}})
        records = {"a": {"generation_policy_version": 5}, "b": {"generation_policy_version": 7}}
        counts = consumed_sample_counts(store, records, ("a", "b"))
        self.assertEqual((counts["consumed_valid_actions"], counts["unique_valid_actions"],
                          counts["valid_action_tokens"]), (3, 2, 15))
        self.assertEqual(counts["policy_lag_histogram"], {3: 1, 1: 1})
        self.assertEqual(counts["successful_use_histogram"], {1: 1, 3: 1})
