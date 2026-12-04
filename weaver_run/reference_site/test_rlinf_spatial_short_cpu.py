import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weaver_run.reference_site import rlinf_spatial_short as short


class SpatialShortTests(unittest.TestCase):
    def test_native_modes_and_store(self):
        for mode in short.sp.MODES:
            for micro in (16, 28, 56):
                spec = short.make_spec(mode, micro, 2, "off", 16)
                self.assertIn(f"actor.micro_batch_size={micro}", spec["overrides"])
                self.assertIn("runner.save_interval=-1", spec["overrides"])
                self.assertEqual(spec["entry"], short.sp.reference_arm(mode)["entry"])
                self.assertEqual("+algorithm.rollout_store_size_per_rank=2" in spec["overrides"],
                                 mode.startswith("async"))
        for micro, pipeline, steps in [(32, 1, 16), (16, 3, 16), (16, 2, 12)]:
            with self.assertRaises(ValueError):
                short.make_spec("async224full", micro, pipeline, "on", steps)

    def test_steady_counts_exclude_warmup_and_already_used_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path / "worker-11.jsonl").open("w") as file:
                for step in range(1, 14):
                    events = [dict(event="env", simulator_actions=80, valid_actions=60)]
                    for rank in range(4):
                        events.append(dict(event="trained", rank=rank, rank_update=step, version=step-1,
                                           chunks=[[f"unique-{step}-{rank}", 6], [f"shared-{rank}", 1]]))
                    for row in events:
                        row["time_ns"] = step * 10**9
                        file.write(json.dumps(row) + "\n")
            report = short.steady_counts(path, 13)
            self.assertEqual(report["steady_step_seconds"], 1)
            self.assertEqual(report["steady_generated_valid_actions_per_sec"], 60)
            self.assertEqual(report["steady_unique_consumed_valid_actions_per_sec"], 24)
            self.assertEqual(report["steady_nominal_env_steps_per_sec"], 3584)

    def test_mps_roles_need_both_workers_on_all_four_cards(self):
        actors, rollouts = set(range(10, 14)), set(range(20, 24))
        samples = {(100 + pid, pid, str(uuid)) for group in (actors, rollouts)
                   for pid, uuid in zip(sorted(group), short.sp.GPU_UUIDS)}
        self.assertTrue(short.role_coverage(samples, actors, rollouts)["complete"])
        self.assertFalse(short.role_coverage({s for s in samples if s[1] != 22}, actors, rollouts)["complete"])

    def test_off_keeps_private_shm_and_pid_for_every_candidate(self):
        def sandbox(*args, **kwargs):
            return ["bwrap", "--unshare-pid", "--unshare-net", "--tmpfs", "/dev/shm"]

        with patch.object(short.sp.base_run, "namespace_argv", sandbox):
            for ipc in ("private", "pipe-only", "shared-shm"):
                cmd, env = short.sandbox(Path("/unused"), gpu=True, ipc=ipc)
                self.assertIn("--unshare-pid", cmd)
                self.assertIn("--unshare-net", cmd)
                if ipc == "private":
                    self.assertNotIn("CUDA_MPS_PIPE_DIRECTORY", env)
                    self.assertNotIn(short.mps_agent.PIPE, cmd)
                else:
                    self.assertEqual(env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"], "100")
                self.assertEqual("--tmpfs" in cmd, ipc != "shared-shm")

    def test_worker_receipts_require_image_transform_and_four_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"policy_images_8.json").write_text('{')
            (root/"policy_images_9.json").write_text(json.dumps({
                "pid": 9, "transform": "weaver_resize_jpeg_crop_0.9", "tensorflow_device": "CPU"}))
            (root/"worker-1.jsonl").write_text('{"event":"env"}\n')
            (root/"worker-2.jsonl").write_text('{"event":"trained"}\n')
            self.assertEqual(short.worker_pids(root), ({2}, {9}))
