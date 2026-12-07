import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weaver_run.reference_site import rlinf_saved_final as saved
from weaver_run.reference_site import rlinf_spatial10_run as run
from weaver_run.reference_site.rlinf_spatial_modes import select_action_milestones


class SavedFinalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name).resolve() / "training"
        self.dst = self.src.parent / "evaluation"
        self.dst.mkdir()
        self.mode = "async224carry"
        self.weights = self.src / run.PUBLIC_CONFIG_NAME / "checkpoints/global_step_1/actor/model_state_dict/full_weights.pt"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"weights")
        self.write("experiment.json", dict(profile="rlinf_spatial10", mode=self.mode, label=self.src.name,
                   output=str(self.src), git_commit="a" * 40, rlinf_git_commit=run.RLINF_COMMIT,
                   settings=dict(match_generated_actions=True, target_env_steps=20, temperature_train=1.6)))
        self.write("training_complete.json", dict(global_step=1, full_weights=str(self.weights)))
        self.budget = dict(target=20, reached=True, boundaries=[
            dict(mode=self.mode, saved=True, global_step=1, generated_valid_actions=21, update_completed_ns=15)],
            milestones=select_action_milestones({1: {"generated_valid_actions": 21}}, 20))
        self.write("action_budget.json", self.budget)
        counters = self.src / "rollout_counters"
        counters.mkdir()
        events = [dict(event="env", time_ns=12, simulator_actions=24, valid_actions=21)]
        events += [dict(event="trained", rank=i, rank_update=1, chunks=[[i, 2]]) for i in range(4)]
        (counters / "worker-0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    def write(self, filename, data):
        (self.src / filename).write_text(json.dumps(data))

    def test_rejects_wrong_weights_and_unreached_budget(self):
        self.write("training_complete.json", dict(global_step=1, full_weights=str(self.src / "other.pt")))
        with self.assertRaises(ValueError):
            saved.load_saved_final(self.src, mode=self.mode)
        self.write("training_complete.json", dict(global_step=1, full_weights=str(self.weights)))
        self.write("action_budget.json", {**self.budget, "reached": False})
        with self.assertRaises(ValueError):
            saved.load_saved_final(self.src, mode=self.mode)

    def test_verifies_counts_against_train_receipts(self):
        self.budget["milestones"][-1]["generated_valid_actions"] = 23
        self.write("action_budget.json", self.budget)
        with self.assertRaises(ValueError):
            saved.load_saved_final(self.src, mode=self.mode)

    def test_reuses_terminal_weights_in_new_directory(self):
        before = set(self.src.rglob("*"))
        modes = ["greedy", "stochastic"]
        def run_eval(root, phase, extra, **kwargs):
            self.assertEqual((root, phase), (self.dst, "eval-final-rlinf"))
            self.assertEqual(extra, ["--weights", str(self.weights), "--policy-step", "1", "--mode", self.mode])
            rows = [dict(task_id=t, initial_state_id=i, mode=m) for t in range(10) for i in range(50) for m in modes]
            summary = dict(complete=True, total_episodes=1000, by_mode={m: {"episodes": 500} for m in modes})
            run.base_run.write_result(root / "frozen_final_rlinf_summary.json", summary)
            run.base_run.write_result(root / "frozen_final_rlinf_full.json", {**summary, "rows": rows})
            for i in range(4):
                identity = dict(weights_path=str(self.weights), weights_sha256="a" * 64, policy_step=1,
                                preprocess="weaver", modes=modes, shard_index=i)
                run.base_run.write_result(root / f"frozen_final_rlinf_shard{i}.json",
                                          dict(complete=True, identity=identity, load_audit=dict(strict=True, loaded_weights=True)))
        with patch.object(run, "_invoke_inside", side_effect=run_eval):
            summary = saved.evaluate(self.dst, self.src, self.mode)
        self.assertEqual(1000, summary["total_episodes"])
        self.assertEqual(before, set(self.src.rglob("*")))
        record = json.loads((self.dst / "source_training.json").read_bytes())
        self.assertEqual(record["actual_action_counts"]["generated_valid_actions"], 21)
        self.assertEqual(record["settings"]["temperature_train"], 1.6)


if __name__ == "__main__":
    unittest.main()
