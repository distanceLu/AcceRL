"""CPU-only unit tests for RLinf Spatial-10 public traj1 probes, sweeps, and 1M admission."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.reference_site import rlinf_spatial10_queue as sp10_queue
from weaver_run.reference_site import rlinf_spatial10_run as sp10_run
from weaver_run.reference_site import rlinf_spatial_eval as sp_eval
from weaver_run.reference_site import weaver_spatial_p0_eval as weaver_p0


class FakeCli:
    LABEL = __import__("re").compile(r"[a-z0-9][a-z0-9_-]{0,39}\Z")
    PYTHON = "/fake/python"

    def __init__(self, root: Path, *, commit="abc1234", active_ids=()):
        self.HOME = root / "home"
        self.EXPERIMENTS = root / "experiments"
        self.EXPERIMENTS.mkdir(parents=True, exist_ok=True)
        self.CHECKOUT = root / "code"
        self.CHECKOUT.mkdir(parents=True, exist_ok=True)
        self.QUEUE = root / "queue"
        self._commit = commit
        self._active_ids = list(active_ids)
        self.jobs = {}
        self.created = []
        self.pushed = []
        self.cpu_calls = []

    def require(self, cond, msg):
        if not cond:
            raise ValueError(msg)

    def json_write(self, path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    def lookup(self, sid):
        return self.jobs.get(sid)

    def published(self, checkout, push=False):
        self.pushed.append(bool(push))
        return self._commit

    def revision(self, path, expected=None):
        if expected and expected != self._commit:
            raise ValueError("commit mismatch")
        return self._commit

    def pin_worktree(self, src, dst, commit):
        dst.mkdir(parents=True, exist_ok=True)

    def cpu(self, argv, *, cwd=None, timeout=180):
        self.cpu_calls.append(list(argv))
        return json.dumps({
            "valid": True,
            "cuda_initialized": False,
            "rlinf_git_commit": sp10_run.RLINF_COMMIT,
            "checked_arms": ["arm_c_gb320_m16_gc0"],
        })

    def queue_rows(self, sql, params=()):
        return [{"id": jid} for jid in self._active_ids]

    def create(self, job, queue):
        row = {
            "id": f"job-{len(self.created) + 1}",
            "state": "queued",
            "position": len(self.created) + 143,
            "name": job["name"],
            "cwd": job["cwd"],
            "manual": job["manual"],
            "timeout_seconds": job["timeout_seconds"],
            "argv_json": json.dumps(job["argv"]),
        }
        self.jobs[job["submission_id"]] = row
        self.created.append(job)
        return row


class RlinfSpatial10CpuTests(unittest.TestCase):
    def test_task5_replay_reads_only_greedy_cases_from_original_gpu(self):
        gpu = "GPU-test-4"
        identity = dict(shard_index=0, num_shards=4, pretrained_checkpoint="/test/actor", num_images_in_input=1,
                        action_horizon=220, reset_steps=10, all_spatial_tasks=True, modes=["greedy", "stochastic"])
        expected = dict(task_id=5, mode="greedy", deterministic=True, initial_state_id=41,
                        reset_env_steps=10, steps=220)
        record = dict(identity=identity, gpu=gpu, renderer={"requested":{"uuid":gpu},"backend":"egl"},
                      complete=True, rows=[dict(expected, task_id=4), expected,
                                           dict(expected, mode="stochastic", deterministic=False)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "previous.json"
            path.write_text(json.dumps(record))
            self.assertEqual(weaver_p0.read_stage1c_reference(path, gpu, 0, Path("/test/actor").as_posix()), [expected])
            self.assertEqual(weaver_p0.read_stage1c_reference(path, gpu, 0, "/test/actor", all_cases=True), record["rows"])
            with self.assertRaises(ValueError):
                weaver_p0.read_stage1c_reference(path, "GPU-other", 0, "/test/actor")
            record["rows"].append(expected)
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                weaver_p0.read_stage1c_reference(path, gpu, 0, "/test/actor")

    def test_shard_cases_partition_exact_and_disjoint(self):
        cases = [{"id": i} for i in range(1000)]
        shards = [sp_eval.shard_cases(cases, i, 4) for i in range(4)]
        self.assertEqual([len(s) for s in shards], [250, 250, 250, 250])
        merged_ids = sorted(c["id"] for s in shards for c in s)
        self.assertEqual(merged_ids, list(range(1000)))
        self.assertEqual(weaver_p0.shard_cases(cases, 2, 4), shards[2])

    def test_compute_training_schedule_exact_save_multiple(self):
        for arm in sp10_run.SPEED_SWEEP_ARMS:
            cands = [arm] + ([arm["fallback"]] if "fallback" in arm else [])
            for cand in cands:
                sched = sp10_run.compute_training_schedule(cand, target_env_steps=1_000_000, save_interval=50)
                self.assertEqual(sched["max_steps"] % sched["save_interval"], 0)
                self.assertGreaterEqual(sched["nominal_env_steps"], 990_000)
                rows_per_rank = cand["global_batch_size"] // 4
                self.assertEqual(cand["global_batch_size"] % 4, 0)
                self.assertEqual(rows_per_rank % cand["micro_batch_size"], 0)
                self.assertEqual(
                    cand["global_batch_size"],
                    cand["total_num_envs"] * (cand["max_steps_per_rollout_epoch"] // 8),
                )

    def test_arm_hydra_overrides(self):
        overrides = sp10_run.arm_hydra_overrides(
            sp10_run.DEFAULT_FALLBACK_ARM,
            max_steps=400,
            save_interval=50,
            critic_warmup_steps=10,
            lr=1e-4,
            value_lr=3e-3,
            staleness_threshold=2,
        )
        self.assertIn("runner.max_steps=400", overrides)
        self.assertIn("runner.save_interval=50", overrides)
        self.assertIn("env.train.total_num_envs=16", overrides)
        self.assertIn("env.train.max_steps_per_rollout_epoch=160", overrides)
        self.assertIn("actor.global_batch_size=320", overrides)
        self.assertIn("actor.micro_batch_size=16", overrides)
        self.assertIn("actor.fsdp_config.gradient_checkpointing=false", overrides)
        self.assertIn("actor.optim.critic_warmup_steps=10", overrides)
        self.assertIn("actor.optim.lr=0.0001", overrides)
        self.assertIn("actor.optim.value_lr=0.003", overrides)
        self.assertIn("algorithm.staleness_threshold=2", overrides)

    def test_select_best_arm_and_resolve_from_sweep(self):
        reports = [
            {"name": "arm_a", "ok": True, "steady_nominal_env_steps_per_sec": 30.0, "grad_norm_finite": True},
            {"name": "arm_b", "ok": True, "steady_nominal_env_steps_per_sec": 95.0, "grad_norm_finite": False},
            {"name": "arm_c", "ok": True, "steady_nominal_env_steps_per_sec": 75.5, "grad_norm_finite": True,
             "total_num_envs": 16, "max_steps_per_rollout_epoch": 160, "global_batch_size": 320,
             "micro_batch_size": 16, "gradient_checkpointing": False},
            {"name": "arm_d", "ok": False, "steady_nominal_env_steps_per_sec": 120.0},
        ]
        best = sp10_run.select_best_arm(reports)
        self.assertEqual(best["name"], "arm_c")

        with tempfile.TemporaryDirectory() as tmp:
            sweep_dir = Path(tmp)
            arm, src = sp10_run.resolve_arm_from_sweep(sweep_dir)
            self.assertEqual(src, "default_fallback")
            self.assertEqual(arm["name"], sp10_run.DEFAULT_FALLBACK_ARM["name"])

            (sweep_dir / "speed_sweep_summary.json").write_text(
                json.dumps({"winner": best}), encoding="utf-8"
            )
            arm2, src2 = sp10_run.resolve_arm_from_sweep(sweep_dir)
            self.assertTrue(src2.startswith("sweep:"))
            self.assertEqual(arm2["name"], "arm_c")

    def test_merge_eval_shards_and_paired_ab(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            s0 = p / "s0.json"
            s1 = p / "s1.json"
            s0.write_text(json.dumps({
                "complete": True,
                "rows": [
                    {"task_id": 0, "initial_state_id": 0, "mode": "greedy", "success": True},
                    {"task_id": 1, "initial_state_id": 0, "mode": "greedy", "success": False},
                ],
            }), encoding="utf-8")
            s1.write_text(json.dumps({
                "complete": True,
                "rows": [
                    {"task_id": 0, "initial_state_id": 1, "mode": "greedy", "success": False},
                    {"task_id": 1, "initial_state_id": 1, "mode": "greedy", "success": True},
                ],
            }), encoding="utf-8")
            merged = sp10_run.merge_eval_shards([s0, s1], ["greedy"])
            self.assertEqual(merged["total_episodes"], 4)
            self.assertEqual(merged["by_mode"]["greedy"]["successes"], 2)
            self.assertEqual(merged["per_task"]["0"]["greedy"]["successes"], 1)
            self.assertEqual(merged["per_task"]["1"]["greedy"]["successes"], 1)

            a_path = p / "a.json"
            b_path = p / "b.json"
            a_path.write_text(json.dumps({"rows": [
                {"task_id": 0, "initial_state_id": 0, "mode": "greedy", "success": False},
                {"task_id": 0, "initial_state_id": 1, "mode": "greedy", "success": True},
                {"task_id": 0, "initial_state_id": 2, "mode": "greedy", "success": True},
            ]}), encoding="utf-8")
            b_path.write_text(json.dumps({"rows": [
                {"task_id": 0, "initial_state_id": 0, "mode": "greedy", "success": True},
                {"task_id": 0, "initial_state_id": 1, "mode": "greedy", "success": True},
                {"task_id": 0, "initial_state_id": 2, "mode": "greedy", "success": False},
            ]}), encoding="utf-8")
            diff = sp10_run.summarize_paired_ab(a_path, b_path)
            self.assertEqual(diff["recovered_initial_states"], [0])
            self.assertEqual(diff["regressed_initial_states"], [2])
            self.assertEqual(diff["delta_b_minus_a"], 0)
            self.assertEqual(diff["both_success_count"], 1)

    def test_queue_check_only_and_idempotent_submit(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp), active_ids=["pos142"])
            res_chk = sp10_queue.submit(
                cli, "261203_sp10_probe", mode="probe-ab-p0",
                rlinf_commit=sp10_run.RLINF_COMMIT, check_only=True,
            )
            self.assertEqual(res_chk["state"], "checked")
            self.assertEqual(cli.pushed, [False, False])
            self.assertEqual(len(cli.created), 0)
            self.assertFalse((cli.EXPERIMENTS / "261203_sp10_probe").exists())

            res_sub = sp10_queue.submit(
                cli, "261203_sp10_probe", mode="probe-ab-p0",
                rlinf_commit=sp10_run.RLINF_COMMIT, check_only=False,
            )
            self.assertEqual(res_sub["state"], "queued")
            self.assertEqual(res_sub["waiting_behind"], ["pos142"])
            self.assertEqual(res_sub["submission_id"], "weaver-rlinf-sp10-261203_sp10_probe")
            self.assertEqual(len(cli.created), 1)
            self.assertEqual(cli.created[0]["timeout_seconds"], 3 * 60 * 60)

            # Re-submitting same label+mode is strictly idempotent.
            res_dup = sp10_queue.submit(
                cli, "261203_sp10_probe", mode="probe-ab-p0",
                rlinf_commit=sp10_run.RLINF_COMMIT, check_only=False,
            )
            self.assertEqual(res_dup["job_id"], res_sub["job_id"])
            self.assertEqual(len(cli.created), 1)

            # Reusing same label for another mode is rejected.
            with self.assertRaises(ValueError):
                sp10_queue.submit(
                    cli, "261203_sp10_probe", mode="speed-sweep",
                    rlinf_commit=sp10_run.RLINF_COMMIT, check_only=False,
                )

    def test_public_yaml_present(self):
        cfg = REPO / "weaver_run/reference_site/rlinf_config/spatial10_public_traj1_async_colocated.yaml"
        self.assertTrue(cfg.is_file())
        text = cfg.read_text(encoding="utf-8")
        self.assertIn("num_images_in_input: 1", text)
        self.assertIn("use_proprio: false", text)
        self.assertIn("lora_path: null", text)
        self.assertIn("max_episode_steps: 220", text)


if __name__ == "__main__":
    unittest.main()
