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
                        logger = SimpleNamespace(log_path=tmp, experiment_name="test")
                        self.cfg = SimpleNamespace(runner=SimpleNamespace(logger=logger))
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

    def test_fix_carry_chunk_rewards_cancels_post_done_penalties_and_duplicates(self):
        import torch
        from weaver_run.reference_site.rlinf_counters.counts import fix_carry_chunk_rewards

        # Row 0: mid-chunk success (+1) then bump-out (-1) under use_rel_reward=True
        # Row 1: mid-chunk success (+1 repeated) under use_rel_reward=False
        # Row 2: ongoing episode (not done)
        # Row 3: truncated failure (done, reward 0)
        rewards = torch.tensor([
            [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        valid_mask = torch.tensor([
            [True, True, True, False, False, False, False, False],
            [True, True, False, False, False, False, False, False],
            [True, True, True, True, True, True, True, True],
            [True, True, True, True, False, False, False, False],
        ])
        past_dones = torch.tensor([True, True, False, True])
        fixed = fix_carry_chunk_rewards(rewards, valid_mask, past_dones)
        expected = torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        self.assertTrue(torch.equal(fixed, expected))
        # Original tensor must not be mutated in-place.
        self.assertEqual(float(rewards[0, 4]), -1.0)

    def test_tuning_overrides_and_carry_reward_fix_queue_admission(self):
        arm = run.reference_arm("async224carry", native_recipe="tuned", training_seed=41)
        opts = run.arm_hydra_overrides(
            arm, max_steps=140, save_interval=1, critic_warmup_steps=10,
            lr=1e-4, temperature_train=1.6, update_epoch=2,
        )
        self.assertIn("rollout.sampling_params.temperature_train=1.6", opts)
        self.assertIn("algorithm.update_epoch=2", opts)
        with self.assertRaises(ValueError):
            run.arm_hydra_overrides(arm, max_steps=10, save_interval=1, critic_warmup_steps=1, temperature_train=0.0)
        with self.assertRaises(ValueError):
            run.arm_hydra_overrides(arm, max_steps=10, save_interval=1, critic_warmup_steps=1, update_epoch=0)

        with TemporaryDirectory() as temp:
            cli = FakeCli(Path(temp))
            args = dict(
                mode="async224carry", native_recipe="tuned", training_seed=41,
                match_generated_actions=True, target_env_steps=250_000,
                lr=1e-4, temperature_train=1.6, update_epoch=2, fix_carry_chunk_reward=True,
                rlinf_commit=run.RLINF_COMMIT,
            )
            queue.submit(cli, "fixed-carry", **args)
            cmd = cli.created[-1]["argv"]
            self.assertEqual(cmd[cmd.index("--temperature-train") + 1], "1.6")
            self.assertEqual(cmd[cmd.index("--update-epoch") + 1], "2")
            self.assertIn("--fix-carry-chunk-reward", cmd)
            with self.assertRaises(ValueError):
                queue.submit(cli, "fixed-carry", **dict(args, temperature_train=1.0))
            with self.assertRaises(ValueError):
                queue.submit(cli, "bad-fix-sync", **dict(args, mode="sync224full"))

    def test_eval_batch_grouping_batched_loop_and_queue_admission(self):
        import numpy as np
        from weaver_run.reference_site import rlinf_spatial_eval as sp_eval

        cases = [
            {"task_id": 0, "initial_state_id": i, "mode": "greedy", "deterministic": True,
             "env_seed": 100 + i, "action_seed": 200 + i, "pair_id": f"r0:t0:s{i}:greedy"}
            for i in range(5)
        ] + [
            {"task_id": 1, "initial_state_id": i, "mode": "greedy", "deterministic": True,
             "env_seed": 300 + i, "action_seed": 400 + i, "pair_id": f"r0:t1:s{i}:greedy"}
            for i in range(3)
        ] + [
            {"task_id": 1, "initial_state_id": 0, "mode": "stochastic", "deterministic": False,
             "env_seed": 500, "action_seed": 600, "pair_id": "r0:t1:s0:stochastic"}
        ]
        batches = sp_eval.group_case_batches(cases, 3)
        self.assertEqual([len(b) for b in batches], [3, 2, 3, 1])
        self.assertEqual([c["pair_id"] for b in batches for c in b], [c["pair_id"] for c in cases])

        class FakePool:
            def __init__(self, target_chunks):
                self.target_chunks = target_chunks
                self.counts = {}

            def reset_batch(self, batch_cases, reference, deadline):
                self.counts = {i: 0 for i in range(len(batch_cases))}
                return [
                    ({"main_images": np.zeros((4, 4, 3), dtype=np.uint8)},
                     {"initial_state_hash": f"h{c['initial_state_id']}", "reset_env_steps": 10},
                     f"task {c['task_id']}",
                     {"backend": "egl"})
                    for c in batch_cases
                ]

            def step_batch(self, worker_indices, actions_batch, deadline):
                out = []
                for idx in worker_indices:
                    self.counts[idx] += 1
                    if self.counts[idx] >= self.target_chunks[idx]:
                        done = dict(
                            steps=self.counts[idx] * 8,
                            episode_return=float(idx % 2),
                            success=bool(idx % 2),
                            termination="success" if idx % 2 else "horizon",
                        )
                        out.append((None, done))
                    else:
                        out.append(({"main_images": np.ones((4, 4, 3), dtype=np.uint8)}, None))
                return out

        observed_batch_sizes = []

        def fake_action_batch(model, observations, descriptions, deterministic):
            bsz = len(observations)
            observed_batch_sizes.append(bsz)
            return np.zeros((bsz, 8, 7), dtype=np.float32), np.arange(bsz * 56).reshape(bsz, 8, 7)

        rows, renderer = sp_eval.run_cases_batched(
            FakePool([1, 3, 2]), None, batches[0], deadline=1e18, device="cpu",
            action_batch_fn=fake_action_batch,
        )
        # Active batch shrinks dynamically as shorter episodes finish: 3 -> 2 -> 1.
        self.assertEqual(observed_batch_sizes, [3, 2, 1])
        self.assertEqual(renderer, {"backend": "egl"})
        self.assertEqual([r["initial_state_id"] for r in rows], [0, 1, 2])
        self.assertEqual([r["action_chunks"] for r in rows], [1, 3, 2])
        self.assertEqual([r["success"] for r in rows], [False, True, False])

        with TemporaryDirectory() as temp:
            cli = FakeCli(Path(temp))
            args = dict(
                mode="async224carry", native_recipe="tuned", training_seed=41,
                match_generated_actions=True, target_env_steps=500_000,
                lr=5e-5, temperature_train=1.0, fix_carry_chunk_reward=True,
                final_eval_only=True, eval_batch_size=16,
                rlinf_commit=run.RLINF_COMMIT,
            )
            queue.submit(cli, "batched-eval", **args)
            cmd = cli.created[-1]["argv"]
            self.assertEqual(cmd[cmd.index("--eval-batch-size") + 1], "16")
            with self.assertRaises(ValueError):
                queue.submit(cli, "batched-eval", **dict(args, eval_batch_size=8))
            with self.assertRaises(ValueError):
                queue.submit(cli, "bad-bs", **dict(args, eval_batch_size=0))
