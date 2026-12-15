"""Check admission and launcher identity with temporary workerless queues."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from weaver_run.reference_site import green_probe_queue as probe
from weaver_run.reference_site.dispatcher.store import QueueStore


def require(condition, why):
    if not condition:
        raise ValueError(why)


class GreenProbeQueueTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = Path(self.stack.enter_context(TemporaryDirectory())).resolve()
        self.head = "d" * 40
        self.label = "green_probe-41"
        self.home = base / "WEAVER"
        self.root = self.home / "experiments" / self.label
        self.root.parent.mkdir(parents=True)
        self.runtime = self.home / "library/weaver-spatial-code" / self.head
        self.runtime.mkdir(parents=True)
        self.store = QueueStore(base / "queue", allowed_cwd_root=base)
        self.stack.enter_context(patch.object(probe, "QueueStore",
            side_effect=lambda directory: QueueStore(directory, allowed_cwd_root=base)))
        cli = self.cli = Mock(CHECKOUT=self.home / "code", EXPERIMENTS=self.root.parent,
                              QUEUE=self.store.root, PYTHON=sys.executable,
                              BRANCH="codex/weaver-original95-runnable")
        cli.LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
        cli.require = require
        cli.lookup.side_effect = self.lookup
        cli.json_write.side_effect = lambda p, v: p.write_text(json.dumps(v), encoding="utf8")
        cli.create.side_effect = self.create
        cli.published.return_value = self.head
        cli.prepare_runtime.return_value = self.runtime
        self.admit = dict(git_commit=self.head, valid=True, cuda_initialized=False, gpu_ids=[4, 5, 6, 7])
        cli.cpu.side_effect = self.check

    def lookup(self, sid):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE submission_id=?", (sid,)).fetchone()
        return dict(row) if row else None

    def create(self, job, queue):
        self.assertEqual(queue, self.store.root)
        self.assertEqual(json.loads((self.root / "experiment.json").read_bytes())["job"], job)
        return self.store.create(**job)

    def check(self, cmd, *, cwd, timeout, env):
        self.assertEqual(cmd[:3], [sys.executable, "-I", "-B"])
        self.assertEqual(Path(cmd[3]), Path(cwd) / "weaver_run/reference_site/green_probe_run.py")
        self.assertEqual((cmd[-3], cmd[-1]), ("--output", "--check-only"))
        location = Path(cmd[-2])
        self.assertTrue(location.is_dir())
        self.assertEqual(location.parent, self.root.parent)
        self.assertNotEqual(location, self.root)
        self.assertEqual(env["TMPDIR"], str(location))
        return "compiler log\n" + json.dumps(self.admit) + "\n"

    def test_check_creates_no_experiment_and_no_production_queue_entry(self):
        res = probe.submit(self.cli, self.label, check_only=True)
        self.assertEqual(res["isolated_queue"], "passed")
        self.assertFalse(res["production_submission"])
        self.assertEqual(res["git_commit"], self.head)
        self.assertEqual(list(self.root.parent.iterdir()), [])
        self.assertEqual(self.store.list(), [])
        self.cli.prepare_runtime.assert_not_called()
        self.cli.create.assert_not_called()
        self.assertFalse(self.cli.published.call_args_list[0].kwargs["push"])

    def test_bounded_and_idempotent_submission(self):
        first = probe.submit(self.cli, self.label)
        self.assertEqual(first, probe.submit(self.cli, self.label))
        self.cli.create.assert_called_once()
        self.cli.ready.assert_called_once_with(allow_waiting=True)
        self.assertTrue(self.cli.published.call_args_list[0].kwargs["push"])
        self.assertEqual(json.loads((self.root / "submission.json").read_bytes()), first)
        job, = self.store.list()
        self.assertEqual(job["submission_id"], "weaver-green-probe-" + self.label)
        self.assertFalse(job["manual"])
        self.assertEqual(job["timeout_seconds"], 900)
        self.assertEqual(job["cwd"], str(self.runtime))
        self.assertEqual(job["argv"][-2:], ["--output", str(self.root)])
        self.assertNotIn("--contrast", job["argv"])
        self.assertFalse(first["contrast"])
        self.assertEqual(first["gpu_ids"], [4, 5, 6, 7])

    def test_contrast_preflight_and_queue_preserve_argument_order(self):
        self.admit["contrast"] = True
        dry = probe.submit(self.cli, self.label, contrast=True, check_only=True)
        self.assertTrue(dry["contrast"])
        self.assertFalse(self.root.exists())
        first = probe.submit(self.cli, self.label, contrast=True)
        self.assertTrue(first["contrast"])
        self.assertEqual(first, probe.submit(self.cli, self.label, contrast=True))
        self.assertEqual(len(self.cli.cpu.call_args_list), 2)
        for check in self.cli.cpu.call_args_list:
            self.assertEqual(check.args[0][4:6], ["--contrast", "--output"])
        self.assertEqual(self.store.list()[0]["argv"][4:], ["--contrast", "--output", str(self.root)])
        self.assertTrue(json.loads((self.root / "experiment.json").read_bytes())["contrast"])
        with self.assertRaisesRegex(ValueError, "Different experiment"):
            probe.submit(self.cli, self.label)
        self.cli.create.assert_called_once()

    def test_contrast_rejects_unmatched_or_missing_cpu_flag(self):
        for response in ({}, {"contrast": False}, {"contrast": 1}):
            with self.subTest(response=response), patch.dict(self.admit, response):
                with self.assertRaisesRegex(ValueError, "CPU admission"):
                    probe.submit(self.cli, self.label, contrast=True)
        self.admit["contrast"] = True
        with self.assertRaisesRegex(ValueError, "CPU admission"):
            probe.submit(self.cli, self.label)
        self.assertFalse(self.root.exists())
        self.cli.create.assert_not_called()

    def test_garbage_or_reused_output_blocked(self):
        for name in ("../escape", "", "q" * 41):
            with self.assertRaises(ValueError):
                probe.submit(self.cli, name)
        self.root.mkdir()
        (self.root / "data.bin").write_bytes(b"saved")
        with self.assertRaisesRegex(ValueError, "manifest"):
            probe.submit(self.cli, self.label)
        self.assertEqual((self.root / "data.bin").read_bytes(), b"saved")
        self.cli.create.assert_not_called()

    def test_cpu_receipt_binds_commit_gpu_list_and_no_cuda(self):
        for key, value in (("valid", False), ("cuda_initialized", True), ("gpu_ids", [0, 1, 2, 3]),
                           ("git_commit", "a" * 40)):
            with self.subTest(key=key), patch.dict(self.admit, {key: value}):
                with self.assertRaisesRegex(ValueError, "CPU admission"):
                    probe.submit(self.cli, self.label)
        self.assertFalse(self.root.exists())
        self.cli.create.assert_not_called()

    def test_branch_must_stay_fixed_and_telemetry_must_be_current(self):
        self.cli.published.side_effect = [self.head, "b" * 40]
        with self.assertRaisesRegex(ValueError, "branch changed"):
            probe.submit(self.cli, self.label)
        self.cli.published.side_effect = None
        self.cli.ready.side_effect = ValueError("telemetry")
        with self.assertRaisesRegex(ValueError, "telemetry"):
            probe.submit(self.cli, self.label)
        self.assertFalse(self.root.exists())
        self.cli.create.assert_not_called()

    def test_failed_admission_can_resume_only_before_execution(self):
        self.cli.create.side_effect = RuntimeError("agent unavailable")
        with self.assertRaises(RuntimeError):
            probe.submit(self.cli, self.label)
        self.cli.create.side_effect = self.create
        self.assertEqual(probe.submit(self.cli, self.label)["state"], "queued")
        with self.store.connect() as db:
            db.execute("UPDATE jobs SET timeout_seconds=60")
        with self.assertRaisesRegex(ValueError, "row differs"):
            probe.submit(self.cli, self.label)
        self.assertEqual(len(self.store.list()), 1)

    def lease(self, *, contrast=False):
        self.admit["contrast"] = contrast
        first = probe.submit(self.cli, self.label, contrast=contrast)
        env = dict(EXPERIMENT_QUEUE_JOB_ID=first["job_id"], EXPERIMENT_QUEUE_MANUAL="0",
                   EXPERIMENT_QUEUE_TIMEOUT_SECONDS="900", CUDA_VISIBLE_DEVICES=",".join(probe.GPU_UUIDS),
                   CUDA_MPS_PIPE_DIRECTORY=probe.MPS_PIPE)
        self.stack.enter_context(patch.dict(os.environ, env))
        self.stack.enter_context(patch.multiple(probe, HOME=self.home, REPO=self.runtime, DATABASE=self.store.path))
        self.stack.enter_context(patch.object(probe.os, "getuid", create=True, return_value=1004))
        self.stack.enter_context(patch.object(probe.socket, "gethostname", return_value="h20-xyff52ab-0001"))
        self.stack.enter_context(patch.object(probe.Path, "cwd", return_value=self.runtime))
        identity = dict(pid=os.getpid(), uid=1004, state="R", birth_ticks=764)
        self.live = self.stack.enter_context(patch.object(probe, "process_identity", return_value=identity))
        self.store.claim_next()
        self.store.record_started(first["job_id"], identity, self.root / "test.log", 10**12)
        return first

    def test_live_claim_requires_same_process_birth_and_exact_gpu_scope(self):
        first = self.lease()
        result = probe.verify_lease(self.root, self.head)
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            probe.verify_lease(self.root, self.head, contrast=True)
        self.assertEqual(result["job_id"], first["job_id"])
        self.assertEqual(result["state"], "running")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            with self.assertRaisesRegex(ValueError, "queue environment"):
                probe.verify_lease(self.root, self.head)
        self.live.return_value = dict(self.live.return_value, birth_ticks=765)
        with self.assertRaisesRegex(ValueError, "birth mismatch"):
            probe.verify_lease(self.root, self.head)

    def test_contrast_lease_cannot_be_used_for_the_original_probe(self):
        self.lease(contrast=True)
        self.assertTrue(probe.verify_lease(self.root, self.head, contrast=True)["contrast"])
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            probe.verify_lease(self.root, self.head)
        with self.store.connect() as db:
            cmd = json.loads(db.execute("SELECT argv_json FROM jobs").fetchone()[0])
            cmd.remove("--contrast")
            db.execute("UPDATE jobs SET argv_json=?", (json.dumps(cmd),))
        with self.assertRaisesRegex(ValueError, "running"):
            probe.verify_lease(self.root, self.head, contrast=True)

    def test_stale_claim_cannot_launch_cuda(self):
        first = self.lease()
        self.store.finish(first["job_id"], "succeeded", "complete", 0)
        with self.assertRaisesRegex(ValueError, "running"):
            probe.verify_lease(self.root, self.head)


if __name__ == "__main__":
    unittest.main()
