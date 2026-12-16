"""Offline contract tests for the official Spatial evaluator. Never creates a real job."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weaver_run.reference_site import rlinf_spatial10_queue as queue
from weaver_run.reference_site.rlinf_task0_run import RLINF_COMMIT
from weaver_run.reference_site.test_rlinf_spatial10_cpu import FakeCli


GRPO = "official-spatial-grpo"
SFT = "official-spatial-sft"


class OfficialQueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cli = FakeCli(Path(tmp.name).resolve(), commit="a" * 40, active_ids=["ahead"])

    def admit(self, mode, label="official", **options):
        return queue.submit(self.cli, label, mode=mode, rlinf_commit=RLINF_COMMIT, **options)

    @staticmethod
    def response(mode, **changes):
        answer = dict(valid=True, cuda_initialized=False, mode=mode, rlinf_git_commit=RLINF_COMMIT)
        return "CPU diagnostics\n" + json.dumps({**answer, **changes})

    def test_fixed_presets_pin_and_queue_exact_checked_argv(self):
        for mode in (GRPO, SFT, "official-spatial-train1"):
            with self.subTest(mode=mode), patch.object(self.cli, "cpu", return_value=self.response(mode)) as cpu:
                result = self.admit(mode, mode)
                job = self.cli.created[-1]
                runtime = self.cli.HOME / "library" / "rlinf-spatial10-code" / ("a" * 40)
                is_train = mode == "official-spatial-train1"
                script = "rlinf_official_train.py" if is_train else "rlinf_official_eval.py"
                evaluator = runtime / "weaver_run/reference_site" / script
                root = self.cli.EXPERIMENTS / mode
                expected = [self.cli.PYTHON, "-I", "-B", str(evaluator), "--mode", mode, "--output", str(root)]
                cpu.assert_called_once_with([*expected, "--check-only"], cwd=runtime, timeout=1200)
                self.assertEqual(job["argv"], expected)
                self.assertEqual(job["cwd"], str(runtime))
                self.assertEqual(job["timeout_seconds"], 14400 if is_train else 10800)
                self.assertEqual(result["mode"], mode)
                self.assertEqual(result["git_commit"], "a" * 40)
                self.assertEqual(result["rlinf_git_commit"], RLINF_COMMIT)
                self.assertEqual(result["waiting_behind"], ["ahead"])
                self.assertEqual(json.loads((root / "experiment.json").read_bytes())["admission"]["mode"], mode)
                self.assertEqual(self.admit(mode, mode), result)
                self.assertEqual(cpu.call_count, 1)
        self.assertEqual(len(self.cli.created), 3)
        self.assertEqual(self.cli.pushed, [True, False] * 3)
        with self.assertRaises(ValueError):
            self.admit(SFT, GRPO)

    def test_cpu_only_does_not_publish_or_create_output(self):
        with patch.object(self.cli, "cpu", return_value=self.response(SFT)):
            answer = self.admit(SFT, check_only=True)
        self.assertEqual(answer["state"], "checked")
        self.assertEqual(self.cli.pushed, [False, False])
        self.assertFalse(self.cli.created)
        self.assertFalse(Path(answer["output"]).exists())

    def test_reject_wrong_checkpoint_preset_cuda_or_revision(self):
        for response in [self.response(SFT), self.response(GRPO, cuda_initialized=True),
                         self.response(GRPO, valid=False), self.response(GRPO, rlinf_git_commit="b" * 40)]:
            with self.subTest(response=response), patch.object(self.cli, "cpu", return_value=response):
                with self.assertRaises(ValueError):
                    self.admit(GRPO)
        self.assertFalse(self.cli.created)
        self.assertFalse((self.cli.EXPERIMENTS / "official").exists())

    def test_no_training_or_local_evaluation_overrides(self):
        for options in [dict(task_ids="5,7,8"), dict(system_arm="sync"), dict(temperature_train=1.6),
                        dict(total_num_envs=32), dict(lr=1e-4), dict(evaluate_from="other"),
                        dict(eval_batch_size=8), dict(training_seed=41), dict(grpo_p0=True),
                        dict(match_generated_actions=True), dict(save_interval=1), dict(final_eval_only=True)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.admit(GRPO, **options)
        self.assertFalse(self.cli.pushed)
        self.assertFalse(self.cli.created)
