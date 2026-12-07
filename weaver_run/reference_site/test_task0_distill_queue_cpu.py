import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock


class DistillQueueTests(unittest.TestCase):
    def test_vision_ablation_cli_roundtrip_preserves_baseline_identity(self):
        import argparse
        from weaver_run.reference_site.task0_distill_queue import options, parameter_args, parse

        parser = argparse.ArgumentParser()
        parse(parser)
        baseline = options("p0.pt", "p245.pt")
        self.assertNotIn("freeze_student_vision", baseline)
        for frozen in (False, True):
            parameters = options("p0.pt", "p245.pt", freeze_student_vision=frozen)
            argv = parameter_args(parameters)
            self.assertEqual(argv.count("--freeze-student-vision"), int(frozen))
            parsed = vars(parser.parse_args(argv))
            parsed.pop("check_only")
            self.assertEqual(options(**parsed), parameters)

    def test_queued_job_is_pinned_bounded_and_idempotent(self):
        from weaver_run.reference_site.task0_distill_queue import submit, options
        import re

        with TemporaryDirectory() as tmp:
            cli = Mock()
            cli.HOME = Path(tmp).resolve()
            cli.EXPERIMENTS = cli.HOME / "experiments"
            cli.EXPERIMENTS.mkdir()
            cli.LABEL = re.compile(r"[a-z0-9-]+")
            cli.CHECKOUT = cli.HOME / "checkout"
            cli.PYTHON = "python"
            cli.lookup.return_value = None
            cli.published.return_value = "a" * 40
            cli.cpu.return_value = json.dumps({"valid": True, "cuda_initialized": False,
                                              "inputs": {"student": {"sha256": "b" * 64},
                                                         "teacher": {"sha256": "c" * 64}}})
            cli.create.side_effect = lambda job, queue: dict(job, id="q", position=175, state="queued")
            cli.json_write.side_effect = lambda p, v: p.write_text(json.dumps(v))
            paths = options(cli.HOME / "p0.pt", cli.HOME / "p245.pt")
            checked = submit(cli, "trial", paths, check_only=True)
            self.assertEqual(checked["state"], "checked")
            self.assertFalse((cli.EXPERIMENTS / "trial").exists())
            receipt = submit(cli, "trial", paths)
            self.assertEqual(receipt["job_id"], "q")
            identity = json.loads((cli.EXPERIMENTS / "trial/experiment.json").read_text())
            job = identity["job"]
            self.assertEqual(job["timeout_seconds"], 7200)
            self.assertIn(identity["git_commit"], job["cwd"])
            row = dict(job, argv_json=json.dumps(job["argv"]), id="q", position=175, state="running")
            cli.lookup.return_value = row
            self.assertEqual(submit(cli, "trial", paths)["state"], "running")
            with self.assertRaises(ValueError):
                submit(cli, "trial", dict(paths, updates=99))
            cli.create.assert_called_once()

    def test_unmatched_evaluations_cannot_claim_a_gain(self):
        from weaver_run.reference_site.task0_distill_run import paired_result

        def panel(start):
            return {"complete": True, "weights_sha256": "a" * 64, "rows": [
                dict(initial_state_id=i, initial_state_hash=str(i), env_seed=11+i, action_seed=57+i, success=i >= start)
                for i in range(50)]}
        result = paired_result(panel(17), panel(0), panel(2))
        self.assertEqual(result["student_final_successes"], 48)
        self.assertEqual(result["gained"], 15)
        broken = panel(2)
        broken["rows"][0]["initial_state_hash"] = "mismatch"
        with self.assertRaises(ValueError):
            paired_result(panel(17), panel(0), broken)
