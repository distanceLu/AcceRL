import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from weaver_run.reference_site import rlinf_spatial10_queue as queue
from weaver_run.reference_site import rlinf_spatial10_run as run
from weaver_run.reference_site.test_rlinf_spatial10_cpu import FakeCli


class SpatialModesTests(unittest.TestCase):
    def test_admission_preserves_mode_and_default_schedule(self):
        with TemporaryDirectory() as temp:
            cli = FakeCli(Path(temp))
            args = dict(mode="async224carry", rlinf_commit=run.RLINF_COMMIT)
            item = queue.submit(cli, "paired", **args)
            cmd = cli.created[-1]["argv"]
            self.assertEqual(cmd[cmd.index("--lr") + 1], "2e-05")
            self.assertEqual(cmd[cmd.index("--save-interval") + 1], "70")
            self.assertEqual(item["job_id"], queue.submit(cli, "paired", **args)["job_id"])
            with self.assertRaises(ValueError):
                queue.submit(cli, "paired", **args, lr=1e-4)

    def test_upstream_modes(self):
        for name, entry, loss, reset in (
            ("sync224full", "train_embodied_agent.py", "actor_critic", "false"),
            ("async224full", "train_async.py", "decoupled_actor_critic", "false"),
            ("async224carry", "train_async.py", "decoupled_actor_critic", "true"),
        ):
            with self.subTest(mode=name):
                arm = run.reference_arm(name)
                self.assertEqual(arm["entry"], entry)
                self.assertEqual(arm["global_batch_size"], 448)
                self.assertEqual(arm["total_num_envs"], 16)
                self.assertEqual(arm["max_steps_per_rollout_epoch"], 224)
                self.assertEqual(arm["micro_batch_size"], 16)
                overrides = run.arm_hydra_overrides(arm, max_steps=280, save_interval=70,
                                                   critic_warmup_steps=10)
                self.assertIn("env.train.auto_reset=" + reset, overrides)
                self.assertIn("algorithm.loss_type=" + loss, overrides)
                self.assertIn("env.train.ignore_terminations=false", overrides)
                self.assertEqual(queue.TIMEOUT_BY_MODE[name], 24 * 3600)
                plan = run.compute_training_schedule(arm, save_interval=70)
                self.assertEqual(plan["nominal_env_steps"], 1_003_520)
                self.assertEqual(run.reference_checkpoints(plan), [70, 140, 210, 280])

    def test_tuned_native_presets_and_seed_keep_legacy_defaults(self):
        for mode, micro, pipeline in (("async224full", 16, 2), ("async224carry", 28, 1),
                                      ("sync224full", 28, 1)):
            arm = run.reference_arm(mode, native_recipe="tuned", training_seed=37)
            opts = run.arm_hydra_overrides(arm, max_steps=560, save_interval=40, critic_warmup_steps=10)
            self.assertIn(f"actor.micro_batch_size={micro}", opts)
            self.assertIn(f"rollout.pipeline_stage_num={pipeline}", opts)
            self.assertIn("env.train.seed=37", opts)
            self.assertIn("actor.seed=37", opts)
            self.assertEqual([v for v in opts if "store_size" in v],
                             [f"+algorithm.rollout_store_size_per_rank={pipeline}"] if mode.startswith("async") else [])
        self.assertNotIn("training_seed", run.reference_arm("sync224full"))
        with self.assertRaises(ValueError):
            run.reference_arm("async224full", training_seed=-1)

    def test_select_first_saved_weight_per_generated_action_threshold(self):
        from weaver_run.reference_site.rlinf_spatial_modes import select_action_milestones
        counts = {4: {"generated_valid_actions": 21}, 8: {"generated_valid_actions": 52},
                  12: {"generated_valid_actions": 81}, 16: {"generated_valid_actions": 105},
                  20: {"generated_valid_actions": 125}}
        rows = select_action_milestones(counts, 100)
        self.assertEqual([r["global_step"] for r in rows], [8, 8, 12, 16])
        self.assertEqual([r["overshoot_actions"] for r in rows], [27, 2, 6, 5])
        self.assertEqual(rows[0]["previous_saved_actions"], 21)
        partial = select_action_milestones(dict(list(counts.items())[:3]), 100)
        self.assertIsNone(partial[-1]["global_step"])
        with self.assertRaises(ValueError):
            select_action_milestones({4: counts[8], 8: counts[4]}, 100)

    def test_queue_binds_expanded_budget_and_seed_to_identity(self):
        with TemporaryDirectory() as temp:
            cli = FakeCli(Path(temp))
            args = dict(mode="async224full", native_recipe="tuned", training_seed=11,
                        match_generated_actions=True, rlinf_commit=run.RLINF_COMMIT)
            queue.submit(cli, "matched", **args)
            cmd = cli.created[-1]["argv"]
            for flag, value in (("--native-recipe", "tuned"), ("--training-seed", "11"), ("--save-interval", "1")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn("--match-generated-actions", cmd)
            self.assertEqual(cli.created[-1]["timeout_seconds"], 43200)
            with self.assertRaises(ValueError):
                queue.submit(cli, "matched", **dict(args, training_seed=12))
        sched = run.compute_training_schedule(run.reference_arm("async224full"), save_interval=1,
                                              match_generated_actions=True)
        self.assertEqual(sched["max_steps"], 559)
        self.assertEqual(sched["nominal_env_steps"], 2003456)

    def test_checkpoint_gate_drains_native_runner_and_uses_four_rank_action_cutoff(self):
        from weaver_run.reference_site.rlinf_counters.matched import install_runner, read_boundaries

        for mode in run.MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                directory = Path(tmp)
                worker = directory / "worker-1.jsonl"
                class Native:
                    def __init__(self):
                        self.global_step = 0
                        self.max_steps = 8
                        self.saved = []
                        self.logged = []
                        self.finishes = 0

                    def _save_checkpoint(self):
                        self.saved.append(self.global_step)

                    def _finish_run(self):
                        self.finishes += 1

                    def _log_step_metrics(self):
                        self.logged.append(self.global_step)

                    def advance(self):
                        self.global_step += 1
                        step = self.global_step
                        events = []
                        if step == 1:
                            events = [dict(event="rollout_seed", rank=r, seed=r + 37) for r in range(4)]
                        events += [dict(event="env", time_ns=step*100-1, valid_actions=22),
                                   dict(event="env", time_ns=step*100+5, valid_actions=3)]
                        events += [dict(event="trained", time_ns=step*100+r, rank=r, rank_update=step)
                                   for r in range(4)]
                        with worker.open("a") as out:
                            for event in events:
                                out.write(json.dumps(event) + "\n")
                        self._save_checkpoint()
                        self._log_step_metrics()

                    def run(self):
                        if mode.startswith("async"):
                            while self.global_step < self.max_steps:
                                self.advance()
                        else:
                            for _ in range(self.max_steps):
                                self.advance()
                        self._finish_run()

                module = SimpleNamespace(EmbodiedRunner=Native, AsyncPPOEmbodiedRunner=Native)
                install_runner(module, mode, 100, directory)
                runner = Native()
                with patch.dict(os.environ, ACCERL_TRAINING_SEED="37"):
                    runner.run()
                self.assertEqual(runner.saved, [2, 3, 4, 5])
                self.assertEqual(runner.logged, [1, 2, 3, 4, 5])
                self.assertEqual(runner.finishes, 1)
                saved = read_boundaries(directory, {"max_steps": 8, "generated_action_target": 100}, mode)
                self.assertEqual([r["generated_valid_actions"] for r in saved], [47, 72, 97, 122])
                self.assertTrue(all(r["previous_update_actions"] < r["crossed_targets"][0] for r in saved))

    def test_gate_rejects_incomplete_rank_or_rng_receipts(self):
        from weaver_run.reference_site.rlinf_counters.matched import UpdateCounts
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rows = [dict(event="trained", time_ns=100, rank=i, rank_update=1) for i in range(3)]
            (directory / "worker-1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows))
            with self.assertRaisesRegex(ValueError, "four-rank"):
                UpdateCounts(directory).read_update(1)
            with patch.dict(os.environ, ACCERL_TRAINING_SEED="17"), self.assertRaisesRegex(ValueError, "rollout RNG"):
                UpdateCounts(directory).read_update(1)

    def test_queue_caps_small_matched_action_budgets_at_four_hours(self):
        with TemporaryDirectory() as tmp:
            cli = FakeCli(Path(tmp))
            for target, wall in ((249_999, 14400), (250_000, 14400), (250_001, 43200)):
                queue.submit(cli, f"matched-{target}", mode="async224full", rlinf_commit=run.RLINF_COMMIT,
                             native_recipe="tuned", match_generated_actions=True, target_env_steps=target)
                self.assertEqual(cli.created[-1]["timeout_seconds"], wall)

    @unittest.skipUnless(os.name == "posix", "RLinf emits worker receipts on Linux")
    def test_pending_env_write_is_counted_at_the_correct_update(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from weaver_run.reference_site.rlinf_counters import counts
        from weaver_run.reference_site.rlinf_counters.matched import UpdateCounts
        stamped, publish = Event(), Event()

        def pause_before_append():
            stamped.set()
            if not publish.wait(5):
                raise RuntimeError("Writer never released")
            return 100

        with TemporaryDirectory() as tmp, patch.dict(os.environ, ACCERL_ROLLOUT_COUNTER_DIR=tmp,
                                                     ACCERL_MATCH_MODE="async224carry"):
            ranks = [dict(event="trained", rank=r, rank_update=1, time_ns=110+r) for r in range(4)]
            (Path(tmp) / "worker-ranks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ranks))
            with ThreadPoolExecutor(2) as pool, patch.object(counts.time, "time_ns", side_effect=pause_before_append):
                writer = pool.submit(counts.emit, "env", valid_actions=11)
                try:
                    self.assertTrue(stamped.wait(5))
                    reader = pool.submit(UpdateCounts(tmp).read_update, 1)
                    with self.assertRaises(TimeoutError):
                        reader.result(timeout=.1)
                finally:
                    publish.set()
                writer.result(timeout=5)
                self.assertEqual(reader.result(timeout=5), (113, 11))

    def test_exact_checkpoint_lookup(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            expected = root / run.PUBLIC_CONFIG_NAME / "checkpoints/global_step_70/actor/model_state_dict/full_weights.pt"
            expected.parent.mkdir(parents=True)
            expected.write_bytes(b"ok")
            self.assertEqual(run.exact_checkpoint(root / run.PUBLIC_CONFIG_NAME, 70), expected)
            with self.assertRaises(FileNotFoundError):
                run.exact_checkpoint(root / run.PUBLIC_CONFIG_NAME, 140)
