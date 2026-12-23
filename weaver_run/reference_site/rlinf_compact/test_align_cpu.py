"""CPU tests. Set WEAVER_ALIGN_TEST_FSDP=1 to include four local Gloo ranks."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
import json
import os
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from . import align


class ToyPolicy(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.head = torch.nn.Linear(5, 56, dtype=dtype)
        self.register_buffer("calls", torch.tensor(0))

    def forward(self, data):
        self.calls += 1
        random.random()
        np.random.rand()
        torch.rand(())
        data["tokens"] = data["tokens"].flatten(1)
        return {"logprobs": self.head(data["pixel_values"]).float()}


def _batches(dtype, rank=0):
    g = torch.Generator().manual_seed(171 + rank)
    mask = torch.zeros(16, 8, dtype=torch.bool)
    for i in (1, 3, 7, 11, 13)[:[5, 0, 1, 4][rank]]:
        mask[i, :i % 8 + 1] = True
    pool = dict(forward_inputs=dict(pixel_values=torch.randn(16, 5, generator=g).to(dtype),
                                    tokens=torch.arange(16 * 56).reshape(16, 8, 7)),
                prev_logprobs=torch.zeros(16, 8, 7),
                loss_mask=mask, loss_mask_ratio=torch.ones(16, 8),
                advantages=torch.rand(16, 8, generator=g))
    slots = torch.full((8,), -1, dtype=torch.long)
    live = mask.any(1).nonzero().flatten()
    slots[:live.numel()] = live

    def split(order):
        def select(tree, ids):
            if isinstance(tree, dict):
                return {k: select(v, ids) for k, v in tree.items()}
            return tree[ids.clamp_min(0)]
        result = [select(pool, s) for s in order.split(4)]
        return result
    return split(torch.arange(16)), split(slots), slots


class ToyActor:
    def __init__(self, dtype=torch.float32, distributed=False, strategy='FULL_SHARD'):
        self._world_size = dist.get_world_size() if distributed else 1
        self._rank = dist.get_rank() if distributed else 0
        self._strategy = SimpleNamespace(_dp_group=None, clip_grad_norm_=self.clip)
        self.grad_scaler = SimpleNamespace(is_enabled=lambda: False)
        self.critic_warmup_steps = 0
        self.fsdp = distributed
        torch.manual_seed(113)
        self.model = ToyPolicy(dtype)
        if distributed:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp import ShardingStrategy
            self.model = FSDP(self.model, device_id=torch.device("cpu"), use_orig_params=False,
                              sharding_strategy=ShardingStrategy[strategy])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.005, fused=False)
        # Seed nonempty optimizer state with an actual preceding step.
        for p in self.model.parameters():
            p.grad = torch.full_like(p, .1)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.traces = []

    def clip(self, model):
        if self.fsdp:
            return float(model.clip_grad_norm_(.01))
        return float(torch.nn.utils.clip_grad_norm_(model.parameters(), .01))

    def train(self, *, micro_batch, metrics, is_last, global_batch_rows):
        self.traces.append((global_batch_rows, is_last))
        outputs = self.model(micro_batch["forward_inputs"])
        lp = outputs["logprobs"].view(-1, 8, 7)
        item = lp.square() * micro_batch["advantages"][..., None]
        loss = (item * micro_batch["loss_mask"][..., None]).mean()
        scaled = loss * len(lp) / global_batch_rows
        ctx = self.model.no_sync() if self.fsdp and not is_last else nullcontext()
        with ctx:
            scaled.backward()
        for key, value in dict(total_loss=scaled.item(), policy_loss_abs=loss.item(),
                               approx_kl=.12, clip_fraction=.07).items():
            metrics.setdefault("actor/" + key, []).append(value)

    def real_step(self, packed, faulty=False):
        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(packed):
            self.train(micro_batch=align._containers(batch), metrics={},
                       is_last=i+1 == len(packed), global_batch_rows=16)
        self.clip(self.model)
        if faulty:
            for group in self.optimizer.param_groups:
                group["lr"] = 0.
        self.optimizer.step()


def _run(actor, dtype):
    dense, packed, ids = _batches(dtype, actor._rank)
    params = list(actor.model.parameters())
    state = [(p.detach().clone(), {k: v.clone() for k, v in actor.optimizer.state[p].items()}) for p in params]
    rng = torch.get_rng_state()
    events = []
    with patch.object(align, "_CHUNK", 37):
        align.probe(actor, dense, packed, events.append, actor.train, ids)
    assert torch.equal(torch.get_rng_state(), rng)
    assert int(actor.model.calls) == 0
    assert all(m["forward_inputs"]["tokens"].ndim == 3 for m in dense + packed)
    assert actor.traces == ([(16, False)] * 3 + [(16, True)]) * 2 + [(16, False), (16, True)]
    for p, (before, previous) in zip(params, state, strict=True):
        assert p.grad is None and torch.equal(p, before)
        assert all(torch.equal(actor.optimizer.state[p][k], v) for k, v in previous.items())
    report = events[-1]
    assert report["passed"] and report["event"] == "alignment"
    assert report["dense_sha256"] == report["packed_sha256"]
    assert report["ab"]["logprobs"]["differing"] == 0
    assert report["aa"]["gradient"]["differing"] == 0
    assert report["ab"]["update"]["nonzero"] > 0
    actor.real_step(packed)
    assert events[-1]["passed"] and events[-1]["event"] == "alignment_actual"
    assert events[-1]["packed_to_real"]["differing"] == 0
    actor.real_step(packed)
    assert sum(e["event"] == "alignment_actual" for e in events) == 1
    json.dumps(events, allow_nan=False)
    return report


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    store = dist.FileStore(rendezvous, 4)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=4, timeout=timeout)
    try:
        actor = ToyActor(torch.bfloat16, distributed=True)
        report = _run(actor, torch.bfloat16)
        assert report["world"] == 4
        assert report["ab"]["logprobs"]["count"] == report["dense"]["valid_actions"] * 7
        if rank == 0:
            print("four-rank CPU BF16 FSDP", json.dumps(report["ab"], allow_nan=False))
        # A one-rank input error must stop all workers before any backward.
        dense, packed, ids = _batches(torch.bfloat16, rank)
        if rank == 0:
            packed[0]["advantages"][0, 0] += 1
        events = []
        try:
            align.probe(actor, dense, packed, events.append, actor.train, ids)
        except RuntimeError as exc:
            assert "input" in str(exc)
            assert not events[-1]["passed"]
        else:
            raise AssertionError("single-rank input mismatch passed")
    finally:
        dist.destroy_process_group()


class AlignCPU(unittest.TestCase):
    def test_replay_and_real_update(self):
        _run(ToyActor(), torch.float32)

    def test_replay_native_bf16(self):
        _run(ToyActor(torch.bfloat16), torch.bfloat16)

    def test_order_and_padding(self):
        dense, packed, ids = _batches(torch.float32)
        ids[[0, 1]] = ids[[1, 0]]
        with self.assertRaisesRegex(ValueError, "ownership"):
            align._validate(dense, packed, ids)

    def test_tampered_active_inputs_fail_before_training(self):
        actor = ToyActor()
        events = []
        dense, packed, ids = _batches(torch.float32)
        packed[0]["forward_inputs"]["pixel_values"][0, 0] += 1
        with self.assertRaisesRegex(RuntimeError, "input"):
            align.probe(actor, dense, packed, events.append, actor.train, ids)
        self.assertFalse(events[-1]["passed"])
        self.assertFalse(actor.traces)

    def test_reject_bad_loss_and_restore(self):
        actor = ToyActor()
        events = []
        dense, packed, ids = _batches(torch.float32)
        def wrong(**kw):
            if len(actor.traces) >= 8:
                kw["global_batch_rows"] = 8
            actor.train(**kw)
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            align.probe(actor, dense, packed, events.append, wrong, ids)
        self.assertIn("ab/loss", events[-1]["failures"])
        self.assertIn("ab/gradient_rel_l2", events[-1]["failures"])
        self.assertTrue(all(p.grad is None for p in actor.model.parameters()))
        self.assertEqual(int(actor.model.calls), 0)

    def test_real_step_fault(self):
        actor = ToyActor()
        events = []
        dense, packed, ids = _batches(torch.float32)
        align.probe(actor, dense, packed, events.append, actor.train, ids)
        with self.assertRaisesRegex(RuntimeError, "real optimizer"):
            actor.real_step(packed, faulty=True)
        self.assertFalse(events[-1]["passed"])

    @unittest.skipUnless(os.environ.get("WEAVER_ALIGN_TEST_FSDP") == "1", "opt-in local Gloo process group")
    def test_cpu_fsdp_four_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = os.path.join(tmp, "fsdp-gloo")
            torch.multiprocessing.start_processes(
                _worker, args=(rendezvous,), nprocs=4,
                start_method="fork" if os.name == "posix" else "spawn")


if __name__ == "__main__":
    unittest.main()
