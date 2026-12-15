"""CPU-only checks for the optional first-action audit."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from weaver_run.reference_site.first_action_trace import array_sha256, model_sha256, trace_first_action


class ActionTraceTests(unittest.TestCase):
    def test_trace_is_opt_in_and_reaches_submission(self):
        from weaver_run.reference_site import unified_spatial_eval as ev
        for enabled in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                cli = Mock(EXPERIMENTS=Path(tmp), PYTHON="python")
                cli.prepare_runtime.return_value = Path(tmp)
                cli.lookup.return_value = None
                cli.revision.return_value = "e" * 40
                with patch.object(ev, "parse_arms", return_value=[{"name": "rep"}]), \
                     patch.object(ev, "check_only", return_value={"p0_base_parity": {}}):
                    ev.submit(cli, "replay", **({"trace_first_action": True} if enabled else {}))
                argv = cli.create.call_args.args[0]["argv"]
                self.assertEqual("--trace-first-action" in argv, enabled)
                self.assertNotIn("--eval-profile", argv)
                self.assertNotIn("eval_profile", cli.json_write.call_args.args[1])
                self.assertIs(cli.json_write.call_args.args[1]["trace_first_action"], enabled)

    def test_profile_admission_is_explicit_and_rejects_existing_results(self):
        from weaver_run.reference_site import unified_spatial_eval as ev
        with tempfile.TemporaryDirectory() as tmp:
            cli = Mock(EXPERIMENTS=Path(tmp), PYTHON="python")
            cli.lookup.return_value = None
            cli.prepare_runtime.return_value = Path(tmp)
            cli.require.side_effect = lambda cond, msg: self.assertTrue(cond, msg)
            cli.published.return_value = cli.revision.return_value = "a" * 40
            opts = dict(trace_first_action=True, eval_profile="no_cudnn_sdp")
            with patch.object(ev, "parse_arms", return_value=[{"name": "arm"}]), patch.object(
                    ev, "check_only", return_value={"p0_base_parity": {}}):
                dry = ev.submit(cli, "frozen", check_only_mode=True, **opts)
                self.assertEqual(dry["eval_profile"], "no_cudnn_sdp")
                cli.create.assert_not_called()
                cli.published.assert_not_called()
                ev.submit(cli, "frozen", **opts)
                cli.published.assert_called_once_with(cli.CHECKOUT, push=True)
                argv = cli.create.call_args.args[0]["argv"]
                self.assertEqual(argv[-3:], ["--trace-first-action", "--eval-profile", "no_cudnn_sdp"])
                self.assertEqual(cli.json_write.call_args.args[1]["eval_profile"], "no_cudnn_sdp")
                with self.assertRaises(AssertionError):
                    ev.submit(cli, "frozen", eval_profile="native")
                with self.assertRaises(AssertionError):
                    ev.submit(cli, "frozen", check_only_mode=True, **opts)
                cli.create.assert_called_once()
            for alias in ("../arm", "submission.json", "gpu_binding.json", "unified_eval_summary.json"):
                with self.assertRaisesRegex(ValueError, "Invalid custom"):
                    ev.parse_arms(alias + "=accerl:old")
            with self.assertRaisesRegex(ValueError, "fresh"):
                ev.run_unified_eval(Path(tmp), [{"name": "frozen"}], eval_profile="native")

    def test_bytes_include_shape_and_dtype(self):
        x = torch.arange(12).to(torch.bfloat16).view(4, 3).T
        self.assertEqual(array_sha256(x), array_sha256(x.contiguous()))
        self.assertNotEqual(array_sha256(x), array_sha256(x.float()))
        self.assertNotEqual(array_sha256(x), array_sha256(x.flatten()))
        self.assertNotEqual(array_sha256(np.zeros(2, np.int32)), array_sha256(np.zeros(2, np.float32)))
        self.assertEqual(len(array_sha256(torch.tensor(1.0))), 64)

    def test_buffers_and_parameters(self):
        m = torch.nn.Linear(3, 3).to(torch.bfloat16)
        m.register_buffer("offset", torch.tensor(0.), persistent=False)
        a = model_sha256(m)
        self.assertEqual(a, model_sha256(m))
        m.offset.add_(1.)
        b = model_sha256(m)
        self.assertNotEqual(a, b)
        with torch.no_grad():
            m.weight[0, 1].add_(2.)
        self.assertNotEqual(b, model_sha256(m))

    def test_observe_without_modifying_policy_inputs_or_rng(self):
        sim = SimpleNamespace(data=SimpleNamespace(qpos=np.arange(7), qvel=np.zeros(7)))
        env = SimpleNamespace(env=SimpleNamespace(env=SimpleNamespace(sim=sim)), last_full_image=np.zeros((3, 2, 3))[::-1])
        obs = dict(full_image=np.ones((2, 2, 3)), state=np.zeros(8))
        inputs = dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]),
                      pixel_values=torch.ones(1, 6, 2, 2, dtype=torch.bfloat16))
        logits = torch.randn(3, 4, dtype=torch.bfloat16)
        tokens = torch.tensor([[1, 2]])
        actions = np.ones((4, 7), dtype=np.float32)
        rng = torch.get_rng_state()
        def capture():
            return trace_first_action("a" * 64, env, obs, inputs, logits, tokens, actions)
        first = capture()
        self.assertEqual(first, capture())
        self.assertEqual(set(first), {"model_sha256", "qpos", "qvel", "raw_rgb", "full_image", "state",
                                      "pixel_values", "input_ids", "attention_mask", "logits", "tokens", "actions"})
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.all(inputs["pixel_values"] == 1))
        sim.data.qpos[1] += 1
        second = capture()
        self.assertEqual([k for k in first if first[k] != second[k]], ["qpos"])


if __name__ == "__main__":
    unittest.main()
