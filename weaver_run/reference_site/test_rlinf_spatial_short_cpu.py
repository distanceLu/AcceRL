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

    def test_server_device_table_disambiguates_peer_memory_mappings(self):
        header = "PID       ID        SERVER         DEVICE                    NAMESPACE      COMMAND"
        rows = [
            "1171995 2079 351921 GPU-8c9bc264-7f09-989e 4026531836 ray::InferenceActor",
            "1171976 2085 351921 GPU-c43d6671-0979-b38d 4026531836 ray::InferenceActor",
            "1171951 2082 351921 GPU-c43d6671-0979-b38d 4026531836 ray::TrainerActor.run_training_epoch",
            "1171956 2083 351921 GPU-07ae0bbc-8923-bd0c 4026531836 ray::TrainerActor.run_training_epoch",
            "1171983 2081 351921 GPU-fe0edfe4-b193-1af7 4026531836 ray::InferenceActor",
            "1171953 2080 351921 GPU-fe0edfe4-b193-1af7 4026531836 ray::TrainerActor.run_training_epoch",
            "1171954 2084 351921 GPU-8c9bc264-7f09-989e 4026531836 ray::TrainerActor.run_training_epoch",
            "1172008 2086 351921 GPU-07ae0bbc-8923-bd0c 4026531836 ray::InferenceActor",
        ]
        owned = {int(row.split()[0]): pid for pid, row in enumerate(rows, 10)}
        actors, rollout = {12, 13, 15, 16}, {10, 11, 14, 17}
        table = "\n".join([header, *rows, rows[0].replace("2079", "2099")])
        records = short.clients_by_device(table, 351921, owned, short.sp.GPU_UUIDS)
        self.assertEqual(len(records), 8)  # Multiple contexts on one assigned device.
        self.assertTrue(short.role_coverage(records, actors, rollout)["complete"])
        extra = (1171954, owned[1171954], short.sp.GPU_UUIDS[0])
        self.assertFalse(short.role_coverage(records | {extra}, actors, rollout)["complete"])
        foreign = rows[6].replace("GPU-8c9bc264-7f09-989e", "GPU-c43d6671-0979-b38d")
        multi = short.clients_by_device(table + "\n" + foreign, 351921, owned, short.sp.GPU_UUIDS)
        self.assertIn(extra, multi)  # Genuine enrollment on two devices must remain visible.
        self.assertFalse(short.role_coverage(multi, actors, rollout)["complete"])

    def test_rejects_ambiguous_device_prefix_and_unexpected_server(self):
        line = "109 2084 351921 GPU-aabbccdd 4026531836 ray::AnActor"
        owned = {109: 2}
        with self.assertRaisesRegex(ValueError, "ambiguous|unique"):
            short.clients_by_device(line, 351921, owned, ["GPU-aabbccdd-1", "GPU-aabbccdd-2"])
        with self.assertRaisesRegex(ValueError, "server"):
            short.clients_by_device(line, 351922, owned, ["GPU-aabbccdd-1"])
        with self.assertRaisesRegex(ValueError, "unique|outside"):
            short.clients_by_device(line, 351921, owned, ["GPU-bbccddee-1"])
        self.assertFalse(short.clients_by_device(line, 351921, {}, short.sp.GPU_UUIDS))

    def test_retry_only_transient_control_error_and_verify_daemon_birth(self):
        auth = {"server": {"pid": 351921}}
        transient = RuntimeError("Cannot send command to MPS control daemon process")
        with patch.object(short.mps_agent, "query", side_effect=[transient, "351921\n"]) as query, \
             patch.object(short.mps_agent, "mps_authorization", return_value=auth), \
             patch.object(short.time, "sleep"):
            retries = []
            self.assertEqual(short.control("get_server_list", auth, retries), "351921\n")
            self.assertEqual(query.call_count, 2)
            self.assertEqual(len(retries), 1)
        with patch.object(short.mps_agent, "query", side_effect=transient), \
             patch.object(short.mps_agent, "mps_authorization", return_value={}), \
             self.assertRaisesRegex(ValueError, "identity"):
            short.control("get_server_list", auth, [])
        with patch.object(short.mps_agent, "query", side_effect=RuntimeError("Permission denied")) as query, \
             self.assertRaisesRegex(RuntimeError, "Permission denied"):
            short.control("get_server_list", auth, [])
        self.assertEqual(query.call_count, 1)
        with patch.object(short.mps_agent, "query", side_effect=transient) as query, \
             patch.object(short.mps_agent, "mps_authorization", return_value=auth), \
             patch.object(short.time, "sleep"), self.assertRaisesRegex(RuntimeError, "Cannot send command"):
            retries = []
            short.control("get_server_list", auth, retries)
        self.assertEqual(len(retries), query.call_count)
        self.assertEqual(query.call_count, 4)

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

    def test_worker_limits_are_verified_and_other_environment_data_excluded(self):
        env = [b"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100",
               ("CUDA_MPS_PIPE_DIRECTORY=" + short.mps_agent.PIPE).encode(), b"OTHER=private"]
        self.assertEqual(short.worker_mps_settings(env), {"client_cap_pct": 100, "authorized_pipe_matches": True})
        for wrong in (env[1:], [env[0], b"CUDA_MPS_PIPE_DIRECTORY=/tmp/wrong"], [env[1], b"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=95"]):
            with self.assertRaisesRegex(ValueError, "MPS cap or pipe"):
                short.worker_mps_settings(wrong)

    def test_live_worker_receipt_written_before_processes_exit(self):
        actors, rollout = set(range(10, 14)), set(range(20, 24))
        records = {(pid+100, pid, uuid) for group in (actors, rollout)
                   for pid, uuid in zip(sorted(group), short.sp.GPU_UUIDS)}
        coverage = short.role_coverage(records, actors, rollout)
        env = ("UNRELATED=private\0CUDA_MPS_PIPE_DIRECTORY=" + short.mps_agent.PIPE +
               "\0CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100\0").encode()
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "read_bytes", return_value=env), \
                patch.object(short.os, "readlink", return_value="pid:[99]"):
            path = Path(tmp)
            short.record_workers(path, "mps_active_workers.json", coverage,
                                 {host: local for host, local, uuid in records}, "pipe-only", 123)
            text = (path / "mps_active_workers.json").read_text()
            self.assertEqual(len(json.loads(text)["workers"]), 8)
            self.assertNotIn("private", text)

    def test_probe_does_not_turn_transient_failure_into_an_empty_server(self):
        auth = {"server": {"pid": 9}}
        retries = []
        with patch.object(short.mps_agent, "query", side_effect=[
            RuntimeError("Cannot send command to MPS control daemon process"), ""]), \
             patch.object(short.mps_agent, "mps_authorization", return_value=auth), patch.object(short.time, "sleep"):
            self.assertEqual(short.candidate_clients(Path("/unused"), 9, probe=True, auth=auth, retries=retries),
                             ({}, set()))
            self.assertEqual(len(retries), 1)

    def test_worker_receipts_require_image_transform_and_four_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"policy_images_8.json").write_text('{')
            (root/"policy_images_9.json").write_text(json.dumps({
                "pid": 9, "transform": "weaver_resize_jpeg_crop_0.9", "tensorflow_device": "CPU"}))
            (root/"worker-1.jsonl").write_text('{"event":"env"}\n')
            (root/"worker-2.jsonl").write_text('{"event":"trained"}\n')
            self.assertEqual(short.worker_pids(root), ({2}, {9}))
