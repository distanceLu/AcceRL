"""CPU checks for the single-forward, optional Spatial layer trace."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from weaver_run.reference_site.first_action_trace import array_sha256
from weaver_run.reference_site.replay_layers import LayerTrace, compare_layers, AttentionTrace


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.featurizer = nn.Identity()
        self.fused_featurizer = nn.Identity()

    def forward(self, pixels):
        left, right = pixels.chunk(2, dim=-1)
        return torch.cat((self.featurizer(left), self.fused_featurizer(right)), dim=-1)


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.delta = 0

    def forward(self, hidden_states):
        hidden = hidden_states + self.delta
        return (hidden, None) if self.i % 2 == 0 else hidden


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block(i) for i in range(32))
        self.norm = nn.Identity()

    def forward(self, *, inputs_embeds):
        x = self.layers[0](hidden_states=inputs_embeds)[0]
        for layer in self.layers[1:]:
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
        return SimpleNamespace(last_hidden_state=self.norm(x))


class Wrapped(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def get_base_model(self):
        return self.base


class Policy(nn.Module):
    def __init__(self, wrapped=True, direct=False):
        super().__init__()
        vla = nn.Module()
        vla.vision_backbone = Towers()
        vla.projector = nn.Identity()
        vla.language_model = nn.Module()
        vla.language_model.model = Decoder()
        vla.language_model.lm_head = nn.Identity()
        self.vla = Wrapped(vla) if wrapped else vla
        self.direct = direct

    def forward(self, pixels):
        root = self.vla.get_base_model() if isinstance(self.vla, Wrapped) else self.vla
        patches = root.projector(root.vision_backbone(pixels))
        lm = root.language_model
        # ActorCritic can call lm.model directly, bypassing the outer causal LM.
        dec = lm.model.forward if self.direct else lm.model
        head = lm.lm_head.forward if self.direct else lm.lm_head
        hidden = dec(inputs_embeds=patches).last_hidden_state[:, -2:]
        logits = head(hidden).float()
        return logits, logits.mean()


def hook_count(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


class ReplayLayersTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(48, dtype=torch.bfloat16).view(1, 8, 6).transpose(1, 2)

    def test_trace_is_read_only_and_orders_observed_calls(self):
        model = Policy().eval()
        expected = model(self.x)
        before = self.x.clone()
        rng = torch.get_rng_state()
        with torch.inference_mode(), LayerTrace(model) as trace:
            actual = model(self.x)
        stages = trace.summary()
        self.assertEqual(hook_count(model), 0)
        self.assertEqual(list(stages), [
            "vision.featurizer", "vision.fused_featurizer", "vision_backbone", "projector",
            "decoder.input", "decoder.layers.0.input", "decoder.layers.0", "decoder.layers.7",
            "decoder.layers.15", "decoder.layers.23", "decoder.layers.31", "decoder.norm",
            "decoder.output", "lm_head.input", "lm_head", "policy.logits",
        ])
        self.assertEqual([s["order"] for s in stages.values()], list(range(len(stages))))
        self.assertEqual(stages["decoder.layers.0.input"]["sha256"], array_sha256(self.x))
        self.assertEqual(stages["decoder.output"]["dtype"], "torch.bfloat16")
        self.assertEqual(stages["policy.logits"]["sha256"], array_sha256(expected[0]))
        self.assertEqual(stages["lm_head"]["shape"], [1, 2, 8])
        self.assertEqual(stages["vision.featurizer"]["samples"][0], 0)
        self.assertEqual(stages["vision.featurizer"]["samples"][-1], 23)
        self.assertEqual(len(stages["vision.featurizer"]["samples"]), 16)
        json.dumps(stages, allow_nan=False)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(expected, actual)))
        self.assertTrue(torch.equal(self.x, before))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(any(m.training for m in model.modules()))

    def test_bypass_is_observable_without_substituting_another_call(self):
        model = Policy(wrapped=False, direct=True).eval()
        with LayerTrace(model) as trace:
            logits, _ = model(self.x)
        summary = trace.summary()
        self.assertNotIn("lm_head", summary)
        self.assertNotIn("decoder.output", summary)
        self.assertEqual(summary["decoder.layers.0.input"]["sha256"], array_sha256(self.x))
        self.assertEqual(summary["policy.logits"]["sha256"], array_sha256(logits))
        self.assertEqual(hook_count(model), 0)

    def test_comparison_uses_execution_order_after_sorted_json_roundtrip(self):
        model = Policy(wrapped=False).eval()
        with LayerTrace(model) as a:
            model(self.x)
        model.vla.language_model.model.layers[7].delta = 1
        with LayerTrace(model) as b:
            model(self.x)
        left = json.loads(json.dumps(a.summary(), sort_keys=True))
        right = json.loads(json.dumps(b.summary(), sort_keys=True))
        result = compare_layers(left, right)
        self.assertEqual(result["first_different"], "decoder.layers.7")
        self.assertEqual(result["sample_max_abs"]["policy.logits"], 1)
        self.assertTrue(result["same_order"])
        self.assertIsNone(compare_layers(left, left)["first_different"])
        del right["projector"]
        result = compare_layers(left, right)
        self.assertEqual(result["only_left"], ["projector"])
        self.assertFalse(result["same_order"])

    def test_scoped_cleanup_on_forward_or_registration_failure(self):
        model = Policy(wrapped=False).eval()
        preexisting = model.vla.projector.register_forward_hook(lambda *args: None)
        with self.assertRaisesRegex(ValueError, "stop"):
            with LayerTrace(model):
                model(self.x)
                raise ValueError("stop")
        self.assertEqual(hook_count(model), 1)
        with patch.object(model.vla.projector, "register_forward_hook", side_effect=RuntimeError("broken")):
            with self.assertRaisesRegex(RuntimeError, "broken"):
                with LayerTrace(model):
                    self.fail("installation should fail")
        self.assertEqual(hook_count(model), 1)
        preexisting.remove()

    def test_dispatch_observer_records_one_call_per_geometry_and_cleans_up(self):
        trace = LayerTrace(Policy())
        x = torch.randn(1, 2, 4, 8)
        fn = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
        reference = fn(x, x, x)[0]
        with AttentionTrace(trace):
            y = fn(x, x, x)[0]
            fn(x, x, x)
            fn(x[:, :, :2], x, x)
        self.assertTrue(torch.equal(reference, y))
        records = trace.summary()
        self.assertEqual(len(records), 8)
        self.assertEqual(records["sdpa.1.query"]["sha256"], array_sha256(x))
        self.assertEqual(records["sdpa.1.out"]["sha256"], array_sha256(y))
        self.assertEqual(records["sdpa.1.out"]["aten_op"], str(fn))
        json.dumps(records, allow_nan=False)
        fn(x[:, :, :1], x, x)
        self.assertEqual(len(trace.summary()), 8)

    def test_same_trace_can_be_used_in_separate_contexts(self):
        model = Policy().eval()
        trace = LayerTrace(model)
        with trace:
            model(self.x)
        initial = trace.summary()
        with trace:
            model(self.x + 1)
        self.assertNotEqual(initial["policy.logits"]["sha256"], trace.summary()["policy.logits"]["sha256"])
        self.assertEqual(list(initial), list(trace.summary()))


if __name__ == "__main__":
    unittest.main()
