"""Parity of the opt-in ModelFree training changes, including a real two-micro GAS."""
import copy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_jit_gae_cpu import ToyEngine, execute
from test_model_free_critic_pruning_cpu import TinyPolicy, real_segment
from fresh_config import FreshConfig
from fresh_policy_replay import SegmentReplay


class AdapterMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(4, 4).requires_grad_(False)
        self.lora_A = torch.nn.Linear(4, 2, bias=False)
        self.lora_B = torch.nn.Linear(2, 4, bias=False)
        self.dropout = torch.nn.Dropout(.25)

    def forward(self, x):
        return torch.nn.functional.silu(self.base(x) + self.lora_B(self.dropout(self.lora_A(x))))


class DecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = AdapterMLP()

    def forward(self, x):
        return x + self.mlp(x)


class MicroOptimizationTests(unittest.TestCase):
    def test_eval_backbone_recomputes_only_the_gradient_bearing_selection(self):
        from model_free_micro_optimization import install_mlp_recompute

        class CountMLP(AdapterMLP):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                return super().forward(x)

        model = DecoderLayer()
        model.mlp = CountMLP()
        model.eval()  # get_vla preserves eval semantics even while LoRA learns.
        control = copy.deepcopy(model)
        source = torch.randn(24, 4)
        def collect(layer):
            x = source.clone().requires_grad_()
            saved = []
            def pack(tensor):
                saved.append(tensor.numel() * tensor.element_size())
                return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                out = layer(x)
            out.square().mean().backward()
            return sum(saved), [out.detach(), x.grad] + [p.grad for p in layer.parameters() if p.requires_grad]

        install_mlp_recompute([model])
        control_bytes, expected = collect(control)
        opt_bytes, actual = collect(model)
        self.assertEqual((control.mlp.calls, model.mlp.calls), (1, 2))
        self.assertLess(opt_bytes, control_bytes)
        self.assertFalse(model.mlp.training)
        for a, b in zip(expected, actual):
            torch.testing.assert_close(a, b)
        with torch.no_grad():
            model(source)
        self.assertEqual(model.mlp.calls, 3)

    def test_decoder_mlp_recompute_preserves_lora_input_gradients_parameters_and_rng(self):
        from model_free_micro_optimization import install_mlp_recompute
        from torch._dynamo import is_dynamo_supported
        for compiled in (False, True):
            with self.subTest(compiled=compiled):
                if compiled and not is_dynamo_supported():
                    self.skipTest("TorchDynamo does not support this Python runtime")
                torch.manual_seed(63)
                baseline = DecoderLayer()
                optimized = copy.deepcopy(baseline)
                weights = {k: id(v) for k, v in optimized.named_parameters()}
                self.assertEqual(install_mlp_recompute([optimized]), [0])
                self.assertEqual(install_mlp_recompute([optimized]), [0])
                self.assertEqual(weights, {k: id(v) for k, v in optimized.named_parameters()})
                if compiled:
                    baseline.compile(backend="aot_eager", fullgraph=True)
                    optimized.compile(backend="aot_eager", fullgraph=True)
                x = torch.randn(3, 4)
                runs = []
                for model in (baseline, optimized):
                    torch.manual_seed(917)
                    sample = x.detach().requires_grad_()
                    output = model(sample)
                    output.square().sum().backward()
                    runs.append([output.detach(), sample.grad, model.mlp.lora_A.weight.grad,
                                 model.mlp.lora_B.weight.grad, torch.get_rng_state()])
                    self.assertIsNone(model.mlp.base.weight.grad)
                for a, b in zip(*runs):
                    torch.testing.assert_close(a, b)

    def test_compiled_eval_backbone_tags_only_the_selected_autograd_graph(self):
        from torch._dynamo import is_dynamo_supported
        from model_free_micro_optimization import install_mlp_recompute
        if not is_dynamo_supported():
            self.skipTest("TorchDynamo does not support this runtime")
        model = DecoderLayer().eval()
        install_mlp_recompute([model])
        graphs = []
        def capture(gm, inputs):
            graphs.append(any("tag_activation_checkpoint" in str(node.target) for node in gm.graph.nodes))
            return gm.forward
        run = torch.compile(model, backend=capture, fullgraph=True)
        x = torch.randn(4, 4, requires_grad=True)
        run(x).sum().backward()
        with torch.no_grad():
            run(x)
        self.assertEqual(graphs, [True, False])

    def test_double_flag_has_no_effect_without_master_opt(self):
        from model_free_micro_optimization import feature_enabled
        with patch.dict(os.environ, ACCERL_MODEL_FREE_OPT="0", ACCERL_MF_H2D_PREFETCH="1"):
            self.assertFalse(feature_enabled("ACCERL_MF_H2D_PREFETCH"))

    def test_two_micro_gas_keeps_order_receipts_and_update_with_lookahead(self):
        import model_free_micro_optimization as opt

        class Model(TinyPolicy):
            def prepare_inputs_batch(self, rows, *, device=None):
                return super().prepare_inputs_batch(rows)

        calls = []

        class CpuCopy:
            def __init__(self, device):
                self.receipt = {"selected_batches": 0, "lookahead_batches": 0}

            def stage(self, number, inputs, *, lookahead):
                self.batch = (number, inputs)
                calls.append(("stage", number, lookahead))

            def take(self, number):
                saved, batch = self.batch
                assert number == saved
                calls.append(("take", number))
                return batch

        torch.manual_seed(43)
        store = SegmentReplay(64, FreshConfig.from_world_config({"backend": "model_free"}))
        store.set_versions(5, 0)
        store.add(real_segment(0, 8))
        token, ids = store.reserve(4)
        batch, _ = store.materialize(ids, jit_denominators=dict.fromkeys(ids, 4))
        config = SimpleNamespace(jit_gae_mode='fused', advantage_norm='ema_zscore', jit_context_micro=2,
                                 advantage_ema_beta=.9, advantage_scale_floor=.001, policy_sampling='chunks')
        def owner(model):
            return SimpleNamespace(model=ToyEngine(model, 2), base_model=model, fresh_config=config,
                train_batch_size=2, super_batch_size=4, global_step=5, rank=0, cfg=SimpleNamespace(lora_dropout=0),
                capture_policy_metadata=dict(sample_ids=ids, fresh_versions=[5, 0], jit_pending=True),
                vf_coef=.5, ent_coef=.01, kl_coef=.1, clip_mode='gipo', clip_eps=.2, policy_train_start_step=0,
                _verify_optimizer_update=lambda *args: None, telemetry=SimpleNamespace(event=lambda *a, **k: None))

        owner_a = owner(Model())
        owner_b = owner(copy.deepcopy(owner_a.base_model))
        saved_grads = []
        step = ToyEngine.step

        def capture_step(engine):
            saved_grads.append([p.grad.detach().clone() for p in engine.parameters()])
            return step(engine)

        with patch.object(ToyEngine, "step", capture_step):
            with patch.dict(os.environ, ACCERL_MODEL_FREE_OPT="0"):
                run_a, order_a = execute(owner_a, batch)
            with (patch.dict(os.environ, ACCERL_MODEL_FREE_OPT="1", ACCERL_MF_H2D_PREFETCH="1"),
                  patch.object(opt, "SelectedMicroH2D", CpuCopy)):
                run_b, order_b = execute(owner_b, batch)
        self.assertEqual(calls, [("stage", 0, False), ("take", 0), ("stage", 1, True), ("take", 1)])
        self.assertEqual(order_a, order_b)
        self.assertEqual(owner_a._jit_receipts, owner_b._jit_receipts)
        for a, b in zip(saved_grads[:2], saved_grads[2:]):
            for ga, gb in zip(a, b):
                torch.testing.assert_close(ga, gb)
        for a, b in zip(owner_a.model.parameters(), owner_b.model.parameters()):
            torch.testing.assert_close(a, b)
        self.assertEqual(run_a["epoch_losses"], run_b["epoch_losses"])
        self.assertEqual((owner_a.global_step, owner_b.global_step), (6, 6))
        store.commit(token, ids)
        self.assertNotIn(token, store.reservations)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA streams and pinned host memory")
    def test_copy_stream_variable_shapes_and_source_reuse(self):
        from model_free_micro_optimization import SelectedMicroH2D

        class Batch(dict):
            layout = True

        device = torch.device("cuda", 0)
        copy_stream = SelectedMicroH2D(device)
        out = []
        for i, width in enumerate((5, 9, 5, 7)):
            src = torch.full((2, width), i, dtype=torch.bfloat16)
            copy_stream.stage(i, Batch(pixels=src), lookahead=i > 0)
            src.fill_(-1)
            batch = copy_stream.take(i)
            self.assertTrue(batch.layout)
            out.append(batch["pixels"] + 2)
        for i, t in enumerate(out):
            self.assertTrue(torch.all(t.cpu() == i + 2))
        self.assertEqual(copy_stream.receipt["selected_batches"], 4)
        self.assertGreater(copy_stream.receipt["pinned_bytes_peak"], 0)


if __name__ == "__main__":
    unittest.main()
