import unittest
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

    def test_reference_requires_exact_saved_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            expected = root / run.PUBLIC_CONFIG_NAME / "checkpoints/global_step_70/actor/model_state_dict/full_weights.pt"
            expected.parent.mkdir(parents=True)
            expected.write_bytes(b"ok")
            self.assertEqual(run.exact_checkpoint(root / run.PUBLIC_CONFIG_NAME, 70), expected)
            with self.assertRaises(FileNotFoundError):
                run.exact_checkpoint(root / run.PUBLIC_CONFIG_NAME, 140)
