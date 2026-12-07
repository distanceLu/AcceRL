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
        self.assertNotIn("reuse_student_vision", baseline)
        self.assertNotIn("reuse_teacher_vision", baseline)
        with self.assertRaisesRegex(ValueError, "freeze-student-vision"):
            options("p0.pt", "p245.pt", reuse_student_vision=True)
        with self.assertRaisesRegex(ValueError, "reuse-student-vision"):
            options("p0.pt", "p245.pt", freeze_student_vision=True, reuse_teacher_vision=True)
        for frozen, reuse, teacher in ((False, False, False), (True, False, False), (True, True, False),
                                       (True, True, True)):
            parameters = options("p0.pt", "p245.pt", freeze_student_vision=frozen, reuse_student_vision=reuse,
                                 reuse_teacher_vision=teacher)
            argv = parameter_args(parameters)
            self.assertEqual(argv.count("--freeze-student-vision"), int(frozen))
            self.assertEqual(argv.count("--reuse-student-vision"), int(reuse))
            self.assertEqual(argv.count("--reuse-teacher-vision"), int(teacher))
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
            with self.assertRaisesRegex(ValueError, "commit"):
                submit(cli, "trial", paths, source_commit="d" * 40)
            self.assertEqual(submit(cli, "trial", paths, source_commit=identity["git_commit"])["job_id"], "q")
            cli.create.assert_called_once()

    def test_pinned_runner_admits_old_code_while_branch_is_newer(self):
        from weaver_run.reference_site.task0_distill_queue import submit, options
        import re

        with TemporaryDirectory() as tmp:
            cli = Mock()
            cli.HOME = Path(tmp).resolve()
            cli.EXPERIMENTS = cli.HOME / "experiments"
            cli.LABEL = re.compile(r"trial")
            cli.lookup.return_value = None
            head, old = "a" * 40, "d" * 40
            cli.published.return_value = head
            cli.source_revision.return_value = old
            cli.cpu.return_value = json.dumps({"valid": True, "cuda_initialized": False,
                                              "inputs": {"student": {"sha256": "1"}, "teacher": {"sha256": "2"}}})
            result = submit(cli, "trial", options("p0.pt", "p245.pt"), check_only=True, source_commit=old)
            self.assertEqual(result["git_commit"], old)
            cli.source_revision.assert_called_once_with(cli.CHECKOUT, head, old)
            self.assertEqual(cli.cpu.call_args.kwargs["cwd"].name, old)
            self.assertEqual(cli.cpu.call_args.args[0][-1], "--check-only")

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

    def test_cached_training_receipt_uses_every_rank_and_every_optimizer_chunk(self):
        from weaver_run.reference_site.task0_distill_run import verify_vision_reuse

        params = {"chunks_per_rank": 8, "updates": 160}
        receipt = dict(reuse_student_vision=True, student_vision_reused_training_chunks=5120,
                       student_vision_cache_bytes_per_chunk=2048, world_size=4,
                       vision_replay_audit=[{"rank": i, "max_abs_logit_diff": 0.0} for i in range(4)])
        verify_vision_reuse(receipt, params)
        for changes in ({"student_vision_reused_training_chunks": 5119},
                        {"student_vision_cache_bytes_per_chunk": 0}, {"world_size": 1},
                        {"vision_replay_audit": receipt["vision_replay_audit"][:3]},
                        {"vision_replay_audit": [receipt["vision_replay_audit"][0]] * 4},
                        {"vision_replay_audit": [{"rank": i, "max_abs_logit_diff": 1e-4} for i in range(4)]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_vision_reuse(dict(receipt, **changes), params)
        params["reuse_teacher_vision"] = True
        with self.assertRaises(ValueError):
            verify_vision_reuse(receipt, params)
        shared = dict(receipt, reuse_teacher_vision=True, teacher_vision_reused_training_chunks=5120,
                      vision_replay_audit=[{"rank": i, "max_abs_logit_diff": 0., "teacher_max_abs_logit_diff": 0.}
                                           for i in range(4)])
        verify_vision_reuse(shared, params)
        with self.assertRaises(ValueError):
            verify_vision_reuse(dict(shared, teacher_vision_reused_training_chunks=0), params)
