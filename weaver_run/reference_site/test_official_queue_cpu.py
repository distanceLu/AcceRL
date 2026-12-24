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

    def test_renderer_eval_is_explicit(self):
        mode='official-spatial-checkpoint-render3'
        self.assertIn(mode,queue.OFFICIAL_JOBS)
        self.assertEqual(queue.TIMEOUT_BY_MODE[mode],10800)
        self.assertTrue(queue.accepts_checkpoint(mode,'spatial10-seed-delay4-live-balance-render3-export'))
        self.assertFalse(queue.accepts_checkpoint(mode,'spatial10-profile-terminal4-frame-align'))
        with self.assertRaises(ValueError):
            self.admit(mode,"no_source")
    def test_bounded_projection_probe(self):
        mode='spatial10-profile-projection-integrity'
        answer=self.response(mode,diagnostic_only=True,client_caps=[60,75,100],green=[24,48,56])
        with patch.object(self.cli,"cpu",return_value=answer):
            self.admit(mode,'projection')
            job=self.cli.created[-1]
            self.assertEqual(job['timeout_seconds'],900)
            self.assertEqual(Path(job['argv'][3]).name,'rlinf_projection_probe.py')
            self.assertNotIn('--source',job['argv'])
            with self.assertRaises(ValueError):
                self.admit(mode,'wrong_source',official_source='some',official_step=7)
            with self.assertRaises(ValueError):
                self.admit(mode,'seeded',training_seed=401)

    def test_render_probe_is_finite_unseeded_and_model_free(self):
        mode='spatial10-profile-egl-health'
        answer=self.response(mode,diagnostic_only=True,stages=[[5,1],[4,1],[4,4],[4,16]])
        with patch.object(self.cli,'cpu',return_value=answer):
            self.admit(mode,'egl_test')
            job=self.cli.created[-1]
            self.assertEqual(job['timeout_seconds'],480)
            self.assertEqual(Path(job['argv'][3]).name,'rlinf_egl_probe.py')
            self.assertNotIn('--source',job['argv'])
            for bad in [dict(official_source='other',official_step=7),dict(training_seed=401),
                        dict(lr=1.e-5),dict(eval_batch_size=2)]:
                with self.assertRaises(ValueError):self.admit(mode,'invalid',**bad)
        with patch.object(self.cli,'cpu',return_value=self.response(mode,diagnostic_only=True,stages=[[4,16]])):
            with self.assertRaises(ValueError):self.admit(mode,'no_control')

    def test_render_pair_requires_serial_references(self):
        mode='spatial10-profile-egl-pair'
        good=self.response(mode,diagnostic_only=True,stages=[[5,1],[4,1],[4,1],[5,1],[4,4],[4,16]])
        with patch.object(self.cli,'cpu',return_value=good):
            self.admit(mode,'paired_egl')
            job=self.cli.created[-1]
            self.assertEqual(job['timeout_seconds'],480)
            self.assertEqual(Path(job['argv'][3]).name,'rlinf_egl_probe.py')
        with patch.object(self.cli,'cpu',return_value=self.response(mode,diagnostic_only=True,stages=[[5,1],[4,1]])):
            with self.assertRaises(ValueError):self.admit(mode,'not_paired')

    def test_render_controls_repeat_each_active_renderer(self):
        mode='spatial10-profile-egl-controls'
        answer=self.response(mode,diagnostic_only=True,stages=[[5,1],[6,1],[7,1],[7,1],[6,1],[5,1]])
        with patch.object(self.cli,'cpu',return_value=answer):
            self.admit(mode,'render_controls')
            job=self.cli.created[-1]
            self.assertEqual(job['timeout_seconds'],480)
            self.assertNotIn('--source',job['argv'])
        with patch.object(self.cli,'cpu',return_value=self.response(mode,diagnostic_only=True,stages=[[5,1],[6,1],[7,1]])):
            with self.assertRaises(ValueError):self.admit(mode,'not_repeated')

    def test_wide_egl_is_bounded_and_cannot_skip_the_prerequisites(self):
        mode='spatial10-profile-egl-wide'
        self.assertIn(mode,queue.EGL_MODES)
        plan=[[5,1],[4,1],[4,1],[5,1],[4,25],[4,32],[4,25]]
        def admit(stages,cuda,**kw):
            answer=self.response(mode,diagnostic_only=True,stages=stages,cuda_stage=cuda)
            with patch.object(self.cli,'cpu',return_value=answer):
                return self.admit(mode,'wide_'+str(len(self.cli.created)),**kw)
        for bad in (plan[4:],plan[:-1],plan[::-1]):
            with self.assertRaises(ValueError):admit(bad,6)
        with self.assertRaises(ValueError):admit(plan,4)
        with self.assertRaises(ValueError):admit(plan,6,training_seed=401)
        admit(plan,6)
        job=self.cli.created[-1]
        self.assertEqual(job['timeout_seconds'],480)
        self.assertEqual(Path(job['argv'][3]).name,'rlinf_egl_probe.py')
        self.assertNotIn('--source',job['argv'])

    def test_fixed_presets_pin_and_queue_exact_checked_argv(self):
        for mode in (GRPO, SFT, "official-spatial-train1", "official-spatial-sft-sample"):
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
        self.assertEqual(len(self.cli.created), 4)
        self.assertEqual(self.cli.pushed, [True, False] * 4)
        with self.assertRaises(ValueError):
            self.admit(SFT, GRPO)

    def test_cpu_only_does_not_publish_or_create_output(self):
        with patch.object(self.cli, "cpu", return_value=self.response(SFT)):
            answer = self.admit(SFT, check_only=True)
        self.assertEqual(answer["state"], "checked")
        self.assertEqual(self.cli.pushed, [False, False])
        self.assertFalse(self.cli.created)
        self.assertFalse(Path(answer["output"]).exists())

    def test_official_chain_identity_and_timeout(self):
        p = self.cli.EXPERIMENTS / "source1"
        p.mkdir(parents=True)
        (p / "experiment.json").write_text(json.dumps(dict(label="source1", mode="official-spatial-train1",
                                                         rlinf_git_commit=RLINF_COMMIT)))
        for mode, src, n, limit in [("official-spatial-resume", "source1", 6, 16),
                                    ("official-spatial-resume", "public-sft", 5, 16),
                                    ("official-spatial-checkpoint", "source1", 1, 3)]:
            reply = self.response(mode, source_label=src, target_step=n)
            with patch.object(self.cli, "cpu", return_value=reply):
                self.admit(mode, "chain"+str(n), official_source=src, official_step=n)
                job = self.cli.created[-1]
                self.assertEqual(job["argv"][-4:], ["--source", src, "--step", str(n)])
                self.assertEqual(job["timeout_seconds"], limit * 3600)
                with self.assertRaises(ValueError):
                    self.admit(mode, "chain"+str(n), official_source=src, official_step=n+1)

    def test_official_chain_invalid_inputs(self):
        resume = "official-spatial-resume"
        for mode, source, step in [(GRPO,"public-sft",1),(resume,None,5),(resume,"../other",4),
                                  (resume,"public-sft",0),("official-spatial-checkpoint","public-sft",1)]:
            with self.assertRaises(ValueError):
                self.admit(mode, official_source=source, official_step=step)
        with patch.object(self.cli, "cpu", return_value=self.response(resume, source_label="public-sft", target_step=5)):
            with self.assertRaises(ValueError):
                self.admit(resume, official_source="public-sft", official_step=6)
        self.assertFalse(self.cli.created)

    def test_historical_arm_evaluation_only(self):
        src = "261210_tri_grpo_sync41_480k"
        p = self.cli.EXPERIMENTS / src
        p.mkdir(parents=True)
        (p / "experiment.json").write_text(json.dumps(dict(label=src, mode="sync512grpo",
            git_commit="a467df425f55ced354edbcdc1c5094f3bad28f42", rlinf_git_commit=RLINF_COMMIT)))
        mode = "official-spatial-checkpoint"
        with patch.object(self.cli, "cpu", return_value=self.response(mode, source_label=src, target_step=61)):
            self.admit(mode, "legacy", official_source=src, official_step=61)
        for m, n in [(mode, 60), ("official-spatial-resume", 61)]:
            with self.assertRaises(ValueError):
                self.admit(m, "wrong", official_source=src, official_step=n)
        self.assertEqual(len(self.cli.created), 1)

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
