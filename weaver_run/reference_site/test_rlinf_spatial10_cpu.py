"""CPU-only unit tests for RLinf Spatial-10 public traj1 probes, sweeps, and 1M admission."""
import json
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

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
    def test_cross_eval_queues_the_same_pinned_runner_it_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            opts = dict(mode="grpo-cross-eval", rlinf_commit=sp10_run.RLINF_COMMIT)
            sp10_queue.submit(cli, "cross", **opts)
            argv = cli.created[0]["argv"]
            self.assertEqual(Path(argv[3]).name, "rlinf_grpo_cross_eval.py")
            self.assertEqual(argv[4:], ["--output", str(cli.EXPERIMENTS / "cross")])
            self.assertEqual(cli.cpu_calls[-1], [*argv, "--check-only"])
            with self.assertRaises(ValueError):
                sp10_queue.submit(cli, "invalid", lr=1e-3, **opts)

    def test_grpo_wallclock_arm_is_part_of_the_run_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            opts = dict(mode="sync512grpo", rlinf_commit=sp10_run.RLINF_COMMIT,
                        native_recipe="tuned", training_seed=41, system_arm="sync",
                        task_ids="5,7,8", match_generated_actions=True)
            answer = json.dumps(dict(valid=True, cuda_initialized=False,
                                    rlinf_git_commit=sp10_run.RLINF_COMMIT,
                                    task_ids=[5, 7, 8], system_arm="sync"))
            with patch.object(cli, "cpu", return_value=answer):
                sp10_queue.submit(cli, "g16", grpo_wallclock_g16=True, **opts)
                self.assertIn("--grpo-wallclock-g16", cli.created[0]["argv"])
                self.assertEqual(cli.created[0]["timeout_seconds"], 5 * 3600)
                with self.assertRaises(ValueError):
                    sp10_queue.submit(cli, "g16", **opts)
                with self.assertRaises(ValueError):
                    sp10_queue.submit(cli, "ambiguous", final_eval_only=True, grpo_wallclock_g16=True, **opts)

    def test_paper_subset_is_pinned_in_queue_and_actual_training_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            original = cli.cpu
            def admission(argv, **kwargs):
                data = json.loads(original(argv, **kwargs))
                data.update(task_ids=[5, 7, 8], system_arm="colocated")
                return json.dumps(data)
            opts = dict(mode="async224full", rlinf_commit=sp10_run.RLINF_COMMIT, native_recipe="tuned",
                        match_generated_actions=True, task_ids="8,5,7", system_arm="colocated")
            with patch.object(cli, "cpu", side_effect=admission):
                sp10_queue.submit(cli, "paper", **opts)
            argv = cli.created[0]["argv"]
            self.assertEqual(argv[argv.index("--task-ids") + 1], "5,7,8")
            self.assertEqual(argv[argv.index("--system-arm") + 1], "colocated")
            with self.assertRaises(ValueError):
                sp10_queue.submit(cli, "paper", **dict(opts, system_arm="separated"))
            arm = sp10_run.training_arm("async224carry", "tuned", 41, "partial")
            overrides = sp10_run.arm_hydra_overrides(arm, max_steps=10, save_interval=1, critic_warmup_steps=1,
                                                      task_ids=(5, 7, 8), system_arm="partial")
            self.assertIn("++env.train.task_id_filter=[5,7,8]", overrides)
            self.assertIn("actor.micro_batch_size=16", overrides)

    def test_sync_grpo_uses_complete_groups_and_its_own_frozen_model(self):
        mode = "sync512grpo"
        arm = sp10_run.training_arm(mode, "tuned", 41, "sync")
        self.assertEqual(arm["entry"], "train_embodied_agent.py")
        self.assertEqual(arm["total_num_envs"] // (4 * arm["pipeline_stage_num"]), 8)
        self.assertEqual(arm["loss_type"], "actor")
        self.assertEqual(arm["max_steps_per_rollout_epoch"], 512)
        self.assertEqual(sp10_run.training_config(mode), "spatial3_public_traj1_sync_grpo")
        self.assertEqual(sp10_run.training_config("sync224full"), sp10_run.PUBLIC_CONFIG_NAME)
        ovs = sp10_run.arm_hydra_overrides(arm, max_steps=24, save_interval=1,
                                           critic_warmup_steps=0, task_ids=(5, 7, 8), system_arm="sync")
        self.assertIn("++env.train.task_id_filter=[5,7,8]", ovs)
        self.assertIn("actor.optim.critic_warmup_steps=0", ovs)
        with self.assertRaises(ValueError):
            sp10_run.training_arm(mode, "tuned", 41, "sync", total_num_envs=16)
        with self.assertRaises(ValueError):
            sp10_run.verify_system_mode("partial", mode, [5, 7, 8], "tuned")

    def test_paper_eval_rejects_duplicate_then_checks_150_cases_per_mode(self):
        tasks, modes = (5, 7, 8), ["greedy", "stochastic"]
        rows = [dict(task_id=t, initial_state_id=i, mode=m, success=True)
                for t in tasks for i in range(50) for m in modes]
        def simulate(cmd, **kwargs):
            self.assertIn("--paired-stage1c-shard", cmd)
            self.assertEqual(cmd[cmd.index("--task-ids") + 1], "5,7,8")
            shard = int(cmd[cmd.index("--shard-index") + 1])
            Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps(dict(complete=True, rows=rows[shard::4])))
        with tempfile.TemporaryDirectory() as tmp, patch.object(sp10_run.subprocess, "run", side_effect=simulate):
            args = dict(config_name="test", all_spatial_tasks=True, preprocess="weaver", modes=modes, task_ids=tasks)
            result = sp10_run._run_sharded_rlinf_eval(Path(tmp), "frozen", **args)
            self.assertEqual(result["by_mode"]["stochastic"]["episodes"], 150)
            rows[-1] = rows[0]
            with self.assertRaisesRegex(ValueError, "exactly once"):
                sp10_run._run_sharded_rlinf_eval(Path(tmp), "frozen", **args)

    def test_native_queue_pins_requested_source_without_passing_commit_to_old_script(self):
        head, old = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp), commit=head)
            with (patch.object(cli, "source_revision", create=True, return_value=old) as choose,
                  patch.object(cli, "revision", return_value=old)):
                receipt = sp10_queue.submit(cli, "historical", mode="sync224full", source_commit=old,
                                            rlinf_commit=sp10_run.RLINF_COMMIT)
                choose.assert_called_once_with(cli.CHECKOUT, head, old)
                argv = cli.created[0]["argv"]
                self.assertEqual(receipt["git_commit"], old)
                self.assertEqual(Path(cli.created[0]["cwd"]).name, old)
                self.assertNotIn("--source-commit", argv)
                self.assertIn(argv + ["--check-only"], cli.cpu_calls)
                with self.assertRaisesRegex(ValueError, "commit"):
                    sp10_queue.submit(cli, "historical", mode="sync224full", source_commit=head,
                                      rlinf_commit=sp10_run.RLINF_COMMIT)

    def test_gpu_train_telemetry_accepts_optional_clock_and_records_measured_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = sp10_run.GpuTelemetryRecorder(Path(tmp) / "gpu_telemetry.jsonl")
            sample = "4, 71, 1200, 100, 1485\n5, 72, 1300, 100, [N/A]\n6, 73, 1400, 100\n7, 74, 1500, 100, 1335"
            no_power = sample.replace("1200, 100", "1200, [N/A]")
            with (patch.object(sp10_run.subprocess, "check_output", side_effect=[sample, sample, no_power, sample]) as query,
                  patch.object(sp10_run.time, "time", side_effect=[10., 12., 13., 15.]),
                  patch.object(recorder._stop, "is_set", side_effect=[False] * 4 + [True]),
                  patch.object(recorder._stop, "wait")):
                recorder._run()
            summary = recorder.stop()
            row = json.loads(recorder.path.read_text().splitlines()[0])
            self.assertIn("clocks.sm", query.call_args.args[0][1])
            self.assertEqual(row["gpus"]["4"]["sm_clock_mhz"], 1485)
            self.assertIsNone(row["gpus"]["5"]["sm_clock_mhz"])
            self.assertIsNone(row["gpus"]["6"]["sm_clock_mhz"])
            self.assertEqual(summary["samples"], 4)
            self.assertEqual(summary["measured_energy_j"], 800)
            self.assertEqual(summary["energy_coverage_s"], 2)

    def test_saved_final_admission_binds_source_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            args = dict(mode="async224carry", evaluate_from="training", rlinf_commit=sp10_run.RLINF_COMMIT)
            checked = sp10_queue.submit(cli, "evaluation", check_only=True, **args)
            self.assertEqual(checked["state"], "checked")
            self.assertEqual(cli.created, [])
            admitted = sp10_queue.submit(cli, "evaluation", **args)
            self.assertEqual(admitted["job_id"], sp10_queue.submit(cli, "evaluation", **args)["job_id"])
            self.assertEqual(len(cli.created), 1)
            command = cli.created[0]["argv"]
            self.assertEqual(command[command.index("--evaluate-from") + 1], str(cli.EXPERIMENTS / "training"))
            self.assertEqual(cli.cpu_calls[0], command + ["--check-only"])
            with self.assertRaisesRegex(ValueError, "Different rollout settings"):
                sp10_queue.submit(cli, "evaluation", **dict(args, evaluate_from="other"))
            with self.assertRaisesRegex(ValueError, "training settings from the source"):
                sp10_queue.submit(cli, "evaluation", **args, lr=1e-4)

    def test_saved_final_worker_checks_on_cpu_then_runs_only_frozen_evaluation(self):
        from weaver_run.reference_site import rlinf_saved_final

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source"
            argv = ["runner", "--output", str(root), "--mode", "async224carry", "--evaluate-from", str(source)]
            with (patch.object(sys, "argv", [*argv, "--check-only"]),
                  patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                  patch.object(rlinf_saved_final, "load_saved_final", return_value={"global_step": 69}) as validate,
                  patch.object(sp10_run, "_invoke_inside") as launch,
                  redirect_stdout(io.StringIO()) as out):
                sp10_run.main()
            validate.assert_called_once_with(source, mode="async224carry")
            launch.assert_not_called()
            self.assertFalse(json.loads(out.getvalue())["cuda_initialized"])
            with (patch.object(sys, "argv", argv),
                  patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(sp10_run.GPU_UUIDS)),
                  patch.object(rlinf_saved_final, "evaluate") as evaluate,
                  patch.object(sp10_run, "_invoke_inside") as launch):
                sp10_run.main()
            evaluate.assert_called_once_with(root, source, "async224carry")
            launch.assert_not_called()
            result = json.loads((root / "worker_result.json").read_bytes())
            self.assertEqual(result["state"], "completed")
            self.assertEqual(set(result["elapsed_seconds_by_phase"]), {"eval-final-rlinf"})

    def test_final_eval_only_admission_keeps_checkpoint_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            args = dict(mode="sync224full", rlinf_commit=sp10_run.RLINF_COMMIT,
                        match_generated_actions=True)
            sp10_queue.submit(cli, "final", **args, final_eval_only=True)
            argv = cli.created[0]["argv"]
            self.assertIn("--final-eval-only", argv)
            self.assertEqual(argv[argv.index("--save-interval") + 1], "1")
            with self.assertRaisesRegex(ValueError, "Different rollout settings"):
                sp10_queue.submit(cli, "final", **args)

    def test_final_eval_only_audits_all_saved_action_boundaries(self):
        from weaver_run.reference_site.rlinf_counters import counts, matched

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            boundaries = []
            for step in range(1, 5):
                ckpt = root / sp10_run.PUBLIC_CONFIG_NAME / "checkpoints" / f"global_step_{step}"
                weights = ckpt / "actor/model_state_dict/full_weights.pt"
                weights.parent.mkdir(parents=True)
                weights.write_bytes(b"weights")
                boundaries.append(dict(global_step=step, update_completed_ns=step, generated_valid_actions=step))
            (root / "frozen_final_rlinf_summary.json").write_text(json.dumps({"by_mode": {"greedy": {}, "stochastic": {}}}))
            argv = ["runner", "--output", str(root), "--mode", "sync224full", "--save-interval", "1",
                    "--match-generated-actions", "--target-env-steps", "4", "--final-eval-only"]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(sp10_run.GPU_UUIDS)),
                patch.object(sp10_run, "_link_tensorboard"),
                patch.object(sp10_run, "GpuTelemetryRecorder") as telemetry,
                patch.object(sp10_run, "_invoke_inside") as invoke,
                patch.object(matched, "read_boundaries", return_value=boundaries),
                patch.object(counts, "counts_at_checkpoints",
                             return_value=[{"generated_valid_actions": step} for step in range(1, 5)]) as count,
            ):
                telemetry.return_value.stop.return_value = {}
                sp10_run.main()
            self.assertEqual(count.call_args.args[1], [(step, step) for step in range(1, 5)])
            self.assertEqual([call.args[1] for call in invoke.call_args_list], ["train-rlinf", "eval-final-rlinf"])
            self.assertNotIn("--intermediate-eval", invoke.call_args.args[2])
            report = json.loads((root / "frozen_milestones.json").read_bytes())
            self.assertEqual([row["global_step"] for row in report["checkpoints"]], [4])
            self.assertEqual([row["global_step"] for row in report["action_targets"]], [1, 2, 3, 4])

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

    def test_rlinf_diagnostic_and_ppo_fix_overrides_and_queue_admission(self):
        # Step 3a: sync diagnostic with recompute_logprobs + bucket weight_syncer
        sync_arm = sp10_run.training_arm("sync224full", "tuned", 41, "sync")
        sync_ovs = sp10_run.arm_hydra_overrides(
            sync_arm, max_steps=20, save_interval=1, critic_warmup_steps=10,
            lr=2e-5, task_ids=(5, 7, 8), system_arm="sync",
            recompute_logprobs=True, weight_syncer="bucket",
        )
        self.assertIn("++algorithm.recompute_logprobs=true", sync_ovs)
        self.assertIn("weight_syncer.type=bucket", sync_ovs)
        self.assertIn("+weight_syncer.bucket.bucket_size=536870912", sync_ovs)

        # recompute_logprobs is rejected for async modes
        async_arm = sp10_run.training_arm("async224carry", "tuned", 41, "partial", total_num_envs=32)
        self.assertEqual(async_arm["total_num_envs"], 32)
        self.assertEqual(async_arm["global_batch_size"], 896)
        with self.assertRaisesRegex(ValueError, "sync224full"):
            sp10_run.arm_hydra_overrides(
                async_arm, max_steps=20, save_interval=1, critic_warmup_steps=5,
                recompute_logprobs=True,
            )

        # Step 3b: fixed PPO recipe overrides
        ppo_ovs = sp10_run.arm_hydra_overrides(
            async_arm, max_steps=120, save_interval=1, critic_warmup_steps=5,
            lr=2e-5, value_lr=3e-4, clip_grad=1.0, clip_ratio_high=0.2,
            use_fp32_master_params=True, lr_warmup_steps=15, task_ids=(5, 7, 8),
            system_arm="partial",
        )
        for expected in (
            "env.train.total_num_envs=32",
            "actor.global_batch_size=896",
            "actor.optim.lr=2e-05",
            "actor.optim.value_lr=0.0003",
            "actor.optim.clip_grad=1.0",
            "algorithm.clip_ratio_high=0.2",
            "++actor.optim.use_fp32_master_params=true",
            "actor.fsdp_config.strategy=fsdp",
            "actor.fsdp_config.sharding_strategy=no_shard",
            "++actor.optim.lr_scheduler=constant",
            "++actor.optim.lr_warmup_steps=15",
        ):
            self.assertIn(expected, ppo_ovs)

        # Queue submission pins new settings and forwards CLI flags
        with tempfile.TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            original = cli.cpu
            def admission(argv, **kwargs):
                data = json.loads(original(argv, **kwargs))
                data.update(task_ids=[5, 7, 8], system_arm="partial")
                return json.dumps(data)
            with patch.object(cli, "cpu", side_effect=admission):
                sp10_queue.submit(
                    cli, "ppo_fix", mode="async224carry", rlinf_commit=sp10_run.RLINF_COMMIT,
                    native_recipe="tuned", match_generated_actions=True, task_ids="5,7,8",
                    system_arm="partial", training_seed=41, target_env_steps=480_000,
                    lr=2e-5, value_lr=3e-4, critic_warmup_steps=5, clip_grad=1.0,
                    clip_ratio_high=0.2, use_fp32_master_params=True, lr_warmup_steps=15,
                    total_num_envs=32, fix_carry_chunk_reward=True,
                )
            argv = cli.created[0]["argv"]
            self.assertIn("--use-fp32-master-params", argv)
            self.assertEqual(argv[argv.index("--total-num-envs") + 1], "32")
            self.assertEqual(argv[argv.index("--clip-grad") + 1], "1.0")
            self.assertEqual(argv[argv.index("--clip-ratio-high") + 1], "0.2")
            self.assertEqual(argv[argv.index("--lr-warmup-steps") + 1], "15")
            with self.assertRaises(ValueError):
                sp10_queue.submit(
                    cli, "bad_recompute", mode="async224carry", rlinf_commit=sp10_run.RLINF_COMMIT,
                    native_recipe="tuned", match_generated_actions=True, task_ids="5,7,8",
                    system_arm="partial", recompute_logprobs=True,
                )


if __name__ == "__main__":
    unittest.main()
