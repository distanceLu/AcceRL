"""CPU fixtures. Set RLINF_UPSTREAM_ROOT to also exercise pinned upstream bodies."""
from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import compact as c


def sample(n):
    g = torch.Generator().manual_seed(93)
    mask = torch.zeros(n, 8, dtype=torch.bool)
    return dict(loss_mask=mask, loss_mask_ratio=torch.ones(n, 8),
                prev_logprobs=torch.full((n, 56), -0.69),
                advantages=torch.randn(n, 8, generator=g),
                forward_inputs=dict(
                    input_ids=torch.tensor([1, 29871]).repeat(n, 1),
                    action_tokens=torch.full((n, 8, 7), 31999, dtype=torch.int64),
                    pixel_values=torch.randn(n, 8, 7, generator=g),
                    index=torch.arange(n)), optional=None)


def packed_for(batch, mode, counts, group):
    selected, _, _ = c.prepare(batch, mode, group)
    return c.pack(batch, selected, counts)


class CompactTest(unittest.TestCase):
    def test_partial_rows_padding_and_rank_skew(self):
        for rank, active in enumerate((0, 1, 21, 116)):
            b = sample(128)
            b["loss_mask"][2:2+active, :5] = True
            b["loss_mask_ratio"].fill_(0.5)
            group = torch.ones(128, dtype=torch.bool)
            out, ix = packed_for(b, "compact", [0, 1, 21, 116], group)
            self.assertEqual(len(ix), 128)
            self.assertTrue(torch.equal(ix[:active], torch.arange(2, 2 + active)))
            self.assertTrue((ix[active:] == -1).all())
            self.assertEqual(int(out["loss_mask"].sum()), 5 * active)
            self.assertFalse(out["loss_mask"][active:].any())
            self.assertTrue((out["loss_mask_ratio"][active:] == 1).all())
            self.assertTrue((out["forward_inputs"]["action_tokens"] == 31999).all())
            self.assertTrue(torch.equal(out["forward_inputs"]["index"][:active], ix[:active]))
            self.assertEqual(int(b["loss_mask"].sum()), 5 * active)
            self.assertTrue((b["loss_mask_ratio"] == 0.5).all())
            self.assertIsNone(out["optional"])
            if rank < 3:
                self.assertFalse(out["loss_mask"][-32:].any())

    def test_whole_update_empty_keeps_graph(self):
        b = sample(64)
        out, ix = packed_for(b, "compact", [0] * 4, torch.zeros(64, dtype=torch.bool))
        self.assertEqual(len(ix), 32)
        self.assertTrue((ix == -1).all())
        p = torch.tensor(0.5, requires_grad=True)
        v = p * out["advantages"]
        (v / out["loss_mask_ratio"] * out["loss_mask"]).mean().backward()
        self.assertIsNotNone(p.grad)
        self.assertEqual(float(p.grad), 0.)

    def test_keep_group_tail_only_for_group_mode(self):
        m = torch.zeros(64, 32, 8, 8, dtype=torch.bool)
        m[:5, 3, :, 0] = True
        group = c._group_rows(m.view(-1, 8))
        self.assertEqual(int(group.sum()), 64*8)
        self.assertTrue(group.view(64, 32, 8)[:, 3].all())
        b = sample(64)
        b["loss_mask"][:4, 0] = True
        kept = torch.arange(64) < 18
        for mode, expected in zip(("dense", "group", "compact", "align"), (64, 18, 4, 4)):
            ids, live, actions = c.prepare(b, mode, kept)
            self.assertEqual((len(ids), live, actions), (expected, 4, 4))
        m[0, 3, 0] = False
        with self.assertRaisesRegex(ValueError, "first-step"):
            c._group_rows(m.view(-1, 8))

    def test_fail_closed(self):
        keep = torch.ones(64, dtype=torch.bool)
        for key, val in (("loss_mask_ratio", 0), ("loss_mask_ratio", float("nan")),
                         ("advantages", float("inf")), ("prev_logprobs", float("nan"))):
            b = sample(64)
            b[key][1, 0] = val
            with self.assertRaises(ValueError):
                c.prepare(b, "compact", keep)
        b = sample(64)
        b["loss_mask"][3] = True
        with self.assertRaisesRegex(ValueError, "group dropped"):
            c.prepare(b, "group", ~keep)
        with self.assertRaisesRegex(ValueError, "effective action"):
            c.pack(b, torch.tensor([2]), [1]*4)
        with self.assertRaisesRegex(ValueError, "row order"):
            c.pack(b, torch.tensor([3, 3]), [2]*4)
        b["forward_inputs"]["pixel_values"][0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "padding donor"):
            packed_for(b, "compact", [1]*4, keep)

    def test_gather_uses_shard_group(self):
        actor = SimpleNamespace(_dp_group=object(), _rank=1, device="cpu")

        def gather(tensors, local, group):
            self.assertIs(group, actor._dp_group)
            self.assertEqual(int(local.item()), 5)
            for t, v in zip(tensors, [3, 5, 19, 88]):
                t.fill_(v)
        with (patch.object(torch.distributed, "get_world_size", return_value=4),
              patch.object(torch.distributed, "get_rank", return_value=1),
              patch.object(torch.distributed, "all_gather", side_effect=gather)):
            self.assertEqual(c._gather_counts(actor, 5), [3, 5, 19, 88])

    def test_reject_peer_or_local_error_before_backward(self):
        actor = object()
        with patch.object(c, "_gather_counts", return_value=[1, 1, -1, 1]) as gather:
            with self.assertRaisesRegex(ValueError, "peer failed"):
                with c._rank_gate(actor, "packing"):
                    pass
            gather.assert_called_once_with(actor, 1)
        with patch.object(c, "_gather_counts", return_value=[-1, 1, 1, 1]) as gather:
            with self.assertRaisesRegex(RuntimeError, "invalid"):
                with c._rank_gate(actor, "packing"):
                    raise RuntimeError("invalid")
            gather.assert_called_once_with(actor, -1)


class Config(SimpleNamespace):
    def get(self, name, default=None):
        return getattr(self, name, default)


@contextmanager
def modules_for_test(modules):
    # patch.dict(sys.modules) would roll back lazy torch imports while leaving
    # registered native operators alive, breaking the second AdamW invocation.
    previous = {k: sys.modules[k] for k in modules if k in sys.modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for k in modules:
            sys.modules.pop(k, None)
        sys.modules.update(previous)


def pinned_api(root):
    """Execute only hash-checked definitions. No Ray, simulator, model or process group."""
    c.preflight(root)
    names = {
        "utils/nested_dict_process": ("put_tensor_device", "select_nested_rows", "split_dict_to_chunk"),
        "utils/utils": ("_reduce_mean", "_reduce_sum", "masked_mean", "masked_mean_ratio"),
        "utils/metric_utils": ("append_to_dict",),
        "algorithms/utils": ("expand_to_target_dim", "preprocess_loss_inputs", "postprocess_loss_metric"),
        "algorithms/losses": ("compute_ppo_actor_loss", "compute_grpo_actor_loss_fn"),
        "algorithms/registry": ("policy_loss",),
        "workers/actor/embodied_fsdp_actor_worker": (
            "_order_training_batch", "_global_batches", "run_training", "train_micro_batch"),
    }
    platform = Config(current_device=lambda: "cpu", empty_cache=lambda: None)
    models = type("SupportedModel", (), {"__new__": lambda cls, x: x})
    for key in ("OPENVLA", "OPENVLA_OFT", "PI0_FAST", "GR00T", "GR00T_N1D6",
                "GR00T_N1D7", "ABOT_M0", "LINGBOTVLAV2"):
        setattr(models, key, key.lower())
    ns = dict(torch=torch, np=np, math=math, SupportedModel=models, Worker=Config(torch_platform=platform),
              get_policy_loss=lambda _: ns["compute_grpo_actor_loss_fn"],
              clear_memory=lambda: None, all_reduce_dict=lambda d, **_: d,
              pop_critic_explained_variance_stats=lambda m: None)
    for name, defs in names.items():
        path = root/"rlinf"/(name+".py")
        tree = ast.parse(path.read_bytes(), str(path))
        if name.startswith("workers/"):
            tree = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                        and n.name == "EmbodiedFSDPActor")
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in defs]
        if len(functions) != len(defs):
            raise ValueError(name)
        for n in functions:
            n.decorator_list = []
        exec(compile(ast.Module(functions, []), str(path), "exec"), ns)
    return ns, platform, defs


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.linspace(-0.31, 0.27, 7))

    def forward(self, *, forward_inputs, **kwargs):
        x = forward_inputs["pixel_values"]
        forward_inputs["action_tokens"] = forward_inputs["action_tokens"].flatten(1)
        return dict(logprobs=torch.nn.functional.logsigmoid(x * self.p).flatten(1))


@unittest.skipUnless(os.environ.get("RLINF_UPSTREAM_ROOT"), "requires pinned upstream checkout")
class UpstreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        ns, platform, names = pinned_api(Path(os.environ["RLINF_UPSTREAM_ROOT"]))
        cls.methods = {name: ns[name] for name in names}
        cls.platform = platform
        nested = ModuleType("rlinf.utils.nested_dict_process")
        nested.__dict__.update(ns)
        cls.modules = {nested.__name__: nested}

    def exercise(self, mode, empty=False):
        cls = type("EmbodiedFSDPActor", (), self.methods)
        actor = cls()
        actor._world_size, actor._rank, actor._training_round = 4, 0, 0
        actor.enable_sft_co_train = actor.is_weight_offloaded = actor.is_optimizer_offloaded = False
        actor.critic_warmup_steps = actor.optimizer_steps = 0
        actor.device, actor.amp_context, actor.torch_platform = "cpu", nullcontext(), self.platform
        actor.cfg = Config(
            runner=Config(task_type="embodied"), rollout=Config(sampling_params=Config(temperature_train=1.6, top_k=-1)),
            actor=Config(global_batch_size=16384, micro_batch_size=32, training_backend="fsdp", seed=1234,
                         model=Config(model_type="openvla_oft", action_dim=7, num_action_chunks=8, add_value_head=False)),
            algorithm=Config(adv_type="grpo", loss_type="actor", reward_type="action_level",
                             logprob_type="token_level", entropy_bonus=0, kl_beta=0, group_size=8,
                             clip_ratio_low=0.2, clip_ratio_high=0.28, filter_rewards=True))
        pool = sample(16384)
        if not empty:
            valid = pool["loss_mask"].view(64, 32, 8, 8)
            valid[:17, :13] = True
            valid[17, :13, :, :2] = True
            valid[:, :13, ::2] = True
            pool["loss_mask_ratio"] = torch.where(pool["forward_inputs"]["index"][:, None] % 2 == 0,
                                                  torch.ones_like(pool["loss_mask_ratio"], dtype=torch.float32),
                                                  torch.full((16384, 8), 138/512))
        actor.rollout_batches = [pool]
        actor.model = ToyModel()
        actor.optimizer = torch.optim.AdamW(actor.model.parameters(), lr=.001)
        actor.lr_scheduler = Config(step=lambda: None)
        actor.grad_scaler = Config(scale=lambda loss: loss)
        seen, grads, weights, syncs = [], [], [], []

        def step():
            grads.append(actor.model.p.grad.detach().clone())
            actor.optimizer.step()
            weights.append(actor.model.p.detach().clone())
            return grads[-1].norm().item(), [0.001]

        def before(model, is_last_micro_batch):
            syncs.append(is_last_micro_batch)
            return nullcontext()

        actor.optimizer_step, actor.before_micro_batch = step, before

        def gather(a, count):
            if count in (0, 1):
                return [count]*4
            return [count, min(c.ROWS, count + 64), count // 2, 0]

        with modules_for_test(self.modules), patch.object(c, "_gather_counts", side_effect=gather):
            if mode:
                c.install(cls, mode, seen.append)
                with self.assertRaisesRegex(ValueError, "already installed"):
                    c.install(cls, mode, seen.append)
            result = actor.run_training()
        self.assertTrue(all(math.isfinite(v) for v in result.values()))
        self.assertEqual(sum(syncs), 4)
        self.assertEqual(int(actor.optimizer.state[actor.model.p]["step"]), 4)
        if mode:
            self.assertEqual([r["index"] for r in seen], list(range(4)))
            self.assertEqual(sum(r["micro_batches"] for r in seen), len(syncs))
            self.assertEqual(sum(r["valid_actions"] for r in seen), int(pool["loss_mask"].sum()))
        return torch.stack(grads), torch.stack(weights), seen

    def test_upstream_gradients_and_adamw(self):
        ref_g, ref_p, _ = self.exercise(None)
        previous = None
        for mode in ("dense", "group", "compact"):
            g, p, events = self.exercise(mode)
            torch.testing.assert_close(g, ref_g, atol=2e-8, rtol=1e-5)
            torch.testing.assert_close(p, ref_p, atol=2e-7, rtol=1e-5)
            total = sum(x["physical_rows"] for x in events)
            if previous:
                self.assertLess(total, previous)
            previous = total

    def test_upstream_all_empty_still_steps(self):
        ref_g, ref_p, _ = self.exercise(None, True)
        g, p, events = self.exercise("compact", True)
        self.assertTrue(torch.equal(g, ref_g))
        self.assertTrue(torch.equal(p, ref_p))
        self.assertEqual([x["micro_batches"] for x in events], [1]*4)

    def test_probe_gets_unwrapped_method_and_ordered_rows_once(self):
        captures = []

        def probe(actor, dense, packed, emit, train, indices):
            self.assertIs(train.__self__, actor)
            self.assertIs(train.__func__, self.methods["train_micro_batch"])
            self.assertEqual(len(dense), 128)
            self.assertEqual(len(packed)*32, len(indices))
            original = torch.cat([m["forward_inputs"]["index"] for m in dense])
            live = torch.cat([m["loss_mask"] for m in dense]).any(dim=1)
            moved = torch.cat([m["forward_inputs"]["index"] for m in packed])
            self.assertTrue(torch.equal(indices[indices >= 0], live.nonzero().flatten()))
            self.assertTrue(torch.equal(moved[indices >= 0], original[live]))
            captures.append(actor.optimizer_steps)

        with modules_for_test({c.__package__+".align": Config(probe=probe)}):
            self.exercise("align")
        self.assertEqual(captures, [0])


if __name__ == "__main__":
    unittest.main()
