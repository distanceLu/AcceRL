"""No GPUs or queue writes. Exercise probe isolation, ordering, and numerical checks."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import torch

from weaver_run.reference_site import replay_forward as fw
from weaver_run.reference_site import replay_probe as rp


class Batch(dict):
    unpadded_action_layout = False
    action_token_indices = torch.arange(3).view(1, -1)


class Trace:
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def summary(self):
        return {"stage": dict(sha256="a", order=0, samples=[1.], shape=[1], sample_indices=[0])}


class ProbeTests(TestCase):
    def test_capture_replay_and_changed_batch_rejection(self):
        import numpy as np
        class Prepared(dict):
            def __init__(self, *, unpadded_action_layout=True, action_token_indices=None):
                super().__init__()
                self.unpadded_action_layout = unpadded_action_layout
                self.action_token_indices = action_token_indices

        class Policy(torch.nn.Module):
            processor = None
            device = "cpu"

            def prepare_inputs_batch(self, inputs):
                b = Prepared()
                b.update({k: v.clone() for k, v in inputs[0].items() if v is not None})
                return b

            def forward(self, batch):
                return batch["pixel_values"].reshape(1, 3, 2), None

        def init(env, state, seed):
            return (dict(full_image=np.arange(6)),
                    dict(reset_env_steps=10, initial_state_hash=str(state)))

        def prepare(*_):
            return dict(proprio=None, pixel_values=torch.arange(6).to(torch.bfloat16))

        def save(p, data):
            p.write_text(json.dumps(data))

        cases = [dict(pair_id=f"{t}_{i}", mode="greedy", action_seed=3, env_seed=1,
                      initial_state_id=i, task_id=t, deterministic=True) for t in (5, 7, 8) for i in (0, 1)]
        refs = {c["pair_id"]: str(c["initial_state_id"]) for c in cases}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "rl.utils": SimpleNamespace(_PreparedBatch=Prepared),
                "initial_state_env": SimpleNamespace(reset_with_initial_state=init)}), \
                patch("weaver_run.reference_site.replay_layers.LayerTrace", Trace):
            root = Path(tmp).resolve()
            def run(name, index, capture):
                out = root/name/f"probe_shard{index}.json"
                out.parent.mkdir(exist_ok=True)
                args = SimpleNamespace(output=out, shard_index=index, probe_profile="native",
                                       probe_order="reverse" if capture else "forward", probe_capture=capture)
                doc = dict(identity=dict(protocol="source", shard_index=index, engine=dict(package=__file__)),
                           rows=[], gpu=rp.ev.site.GPU_UUIDS[index], load_audit={})
                wrapper = Mock(return_value=SimpleNamespace(max_episode_steps=220, task_description="task",
                                                             close=lambda: None))
                fw.run_probe_shard(args, Policy().eval(), None, None, cases, refs, doc, wrapper, prepare, dict, save)
                if capture:
                    wrapper.assert_not_called()
                self.assertNotIn("rows", doc)
            for i in range(4):
                run("capture", i, None)
                run("fixed", i, root/"capture")
            result = rp.compare_groups(root/"capture", root/"fixed")
            self.assertEqual(len(result["cases"]), 16)
            self.assertEqual(result["control_failures"] + result["unequal_logits"], 0)
            p = root/"capture/inputs_shard0/t7_s0.pt"
            data = torch.load(p, weights_only=True)
            data["batch"]["tensors"]["pixel_values"].zero_()
            torch.save(data, p)
            with self.assertRaisesRegex(ValueError, "Reconstructed batch"):
                run("invalid", 0, root/"capture")

    def test_select_only_original_greedy_shard_and_reverse_order(self):
        cases = [dict(mode=m, task_id=j, initial_state_id=i, deterministic=m == "greedy")
                 for j in [5, 7, 8] for m in ["greedy", "stochastic"] for i in (0, 2, 3, 17, 27, 43)]
        a = fw.selected_cases(cases, "forward")
        b = fw.selected_cases(cases, "reverse")
        self.assertEqual([x["initial_state_id"] for x in a], [3, 27, 43, 17])
        self.assertEqual(b, a[2:] + a[:2])
        with self.assertRaises(ValueError):
            fw.selected_cases(cases[:5], "reverse")

    def test_controls_and_observation(self):
        batch = Batch(input_ids=torch.ones(1, 88, dtype=torch.long), labels=torch.zeros(1, 88),
                      pixel_values=torch.ones(1, 6, 2, 2, dtype=torch.bfloat16))
        before = fw.batch_snapshot(batch)
        self.assertFalse(before["unpadded"])
        self.assertEqual(before["indices"]["shape"], [1, 3])
        self.assertIsNone(fw.freeze_batch({"proprio": None})["tensors"]["proprio"])
        def policy(b):
            return torch.randn(1, 4, 256).to(torch.bfloat16), None
        x, a = fw.probe_forwards(policy, batch, 3, Trace)
        self.assertTrue(x["within_process_exact"] and x["instrumented_exact"])
        self.assertEqual(fw.batch_snapshot(batch), before)
        x.update(pair_id="one", action_only=True, action_seed=1, env_seed=2, initial_state_hash="b",
                 image_sha256="c", processed=before)
        self.assertIsNone(rp.compare_cases(x, x, a, a)["first_observed"])
        y = json.loads(json.dumps(x))
        y["passes"][0]["sha256"] = "different"
        y["layers"]["stage"]["sha256"] = "b"
        self.assertEqual(rp.compare_cases(x, y, a, a + 1)["first_observed"], "stage")
        y["instrumented_exact"] = False
        self.assertEqual(rp.compare_cases(x, y, a, a + 1)["first_observed"], "logits_unlocalized")
        y["batch"]["indices"] = None
        self.assertEqual(rp.compare_cases(x, y, a, a)["first_observed"], "batch")
        y["env_seed"] = 5
        with self.assertRaises(ValueError):
            rp.compare_cases(x, y, a, a)
        with self.assertRaises(ValueError):
            fw.score_logits(torch.full((1, 56, 256), float("nan")))

    def test_batch_mutation_fails(self):
        batch = Batch(labels=torch.zeros(1, 4))
        def bad(b):
            b["labels"].add_(1)
            return torch.ones(1, 3, 2), None
        with self.assertRaisesRegex(RuntimeError, "modified"):
            fw.probe_forwards(bad, batch, 0, Trace)

    def test_admission_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cli = Mock(EXPERIMENTS=root)
            cli.revision.return_value = cli.published.return_value = "e" * 40
            cli.prepare_runtime.return_value = root
            cli.lookup.return_value = None
            cli.require.side_effect = lambda condition, why: self.assertTrue(condition, why)
            args = ["--id", "probe0", "--source", "source1", "--profiles", "native,workspace"]
            with patch.object(rp, "resolve", return_value=dict(expected_hash="f"*64)):
                a = rp.submit_probe(cli, [*args, "--check-only"])
                self.assertEqual(len(a["groups"]), 8)
                cli.create.assert_not_called()
                cli.published.assert_not_called()
                self.assertFalse((root / "probe0").exists())
                rp.submit_probe(cli, args)
                cli.published.assert_called_once_with(cli.CHECKOUT, push=True)
                argv = cli.create.call_args.args[0]["argv"]
                self.assertIn("weaver_run.reference_site.replay_probe", argv)
                self.assertIn("native,workspace", argv)
                self.assertIn("f"*64, argv)
                self.assertEqual(cli.json_write.call_args.args[1]["git_commit"], "e"*40)
                with self.assertRaises(AssertionError):
                    rp.submit_probe(cli, args)

    def test_input_contract(self):
        self.assertEqual(rp.parse_profiles("native,no_cudnn_sdp"), ["native", "no_cudnn_sdp"])
        args = rp.options(["--id", "a", "--source", "x"], worker=False)
        self.assertEqual([p for _, p in rp.schedule(args.profiles, args.launches)],
                         ["forward", "reverse", "reverse", "forward"])
        with patch("sys.stderr"):
            for tail in [["--profiles", "native,native"], ["--profiles", "oops"], ["--launches", "7"],
                         ["--source", "../x"]]:
                with self.assertRaises(SystemExit):
                    rp.options(["--id", "a", "--source", "x", *tail], worker=False)

    def test_source_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp).resolve()
            root = exp / "source"
            m = root / "formal_v3/training/action_milestones/480000"
            m.mkdir(parents=True)
            (m/"latest_weights.pt").write_bytes(b"x")
            (m/"measurement.json").write_text('{"policy_step":424}')
            (root/"experiment.json").write_text(json.dumps(dict(root=str(root),label="source",train_task_ids=[5,7,8])))
            orig = root/"frozen_actions_480000/public_p0_weaver_full.json"
            orig.parent.mkdir()
            meta = dict(policy_step=424, weights_sha256="b"*64)
            args = rp.options(["--source", "source", "--id", "diagnostic"], worker=False)
            with patch.object(rp.ev, "check_only"):
                orig.write_text(json.dumps(dict(complete=True, load_audits=[meta]*4)))
                self.assertEqual(rp.resolve(args, exp)["expected_hash"], "b"*64)
                orig.write_text(json.dumps(dict(complete=True, load_audits=[meta]*3)))
                with self.assertRaises(ValueError):
                    rp.resolve(args, exp)
