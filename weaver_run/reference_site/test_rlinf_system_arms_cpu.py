import asyncio
import contextlib
import json
import os
from pathlib import Path
import queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from weaver_run.reference_site import rlinf_system_arms as arms
from weaver_run.reference_site.rlinf_counters import matched
from weaver_run.reference_site.rlinf_counters import system_gate as gate


def _run_rlinf_bidir_gloo_rank(rank, store_uri, out_dir):
    dist.init_process_group(backend="gloo", init_method=store_uri, rank=rank, world_size=2)
    try:
        class FakeActor:
            def __init__(self):
                self._rank = rank
                self.version = 5
                self.staleness_threshold = 1
                self.gradient_accumulation = 4
                self.rollout_store_quotas = {"env0": 2}
                self._recv_queue = queue.Queue()
                # Rank 0 already has full quota in rollout_stores; Rank 1 has 0 (deficit=2).
                store_items = [((5.0, 5.0), 0, None), ((5.0, 5.0), 1, None)] if rank == 0 else []
                self.rollout_stores = {"env0": SimpleNamespace(sl=store_items)}
                self.micro_collectives = 0

            def before_micro_batch(self, model, is_last_micro_batch=False):
                return contextlib.nullcontext()

            def run_training(self):
                for idx in range(self.gradient_accumulation):
                    is_last = (idx + 1) == self.gradient_accumulation
                    with self.before_micro_batch(None, is_last_micro_batch=is_last):
                        t = torch.tensor([float(rank + 1)], dtype=torch.float32)
                        dist.all_reduce(t, op=dist.ReduceOp.SUM)
                        assert float(t.item()) == 3.0
                        self.micro_collectives += 1
                return {"ok": True}

        gate.install_actor_gate(FakeActor, enable_bidir_yield=True)
        worker = FakeActor()
        sleep_calls = []
        with patch.dict(os.environ, ACCERL_ROLLOUT_COUNTER_DIR=str(out_dir)), \
             patch.object(gate.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
            worker.run_training()
        assert worker.micro_collectives == 4
        assert len(sleep_calls) == 3, f"rank {rank} expected 3 interior yields, got {len(sleep_calls)}"
        assert all(abs(s - 0.08) < 1e-9 for s in sleep_calls), sleep_calls
        row = json.loads((Path(out_dir) / f"gate-actor-yield-{rank}.jsonl").read_text().strip())
        assert row["global_max_deficit"] == 2
        assert row["local_deficit"] == (0 if rank == 0 else 2)
        assert row["yield_events"] == 3
    finally:
        dist.destroy_process_group()


class ArmTests(unittest.TestCase):
    def test_split_layout_overwrites_original_colocation_and_validates_cuda_roles(self):
        self.assertEqual(arms.system_shape("separated"), dict(actor=2, rollout=2, env=2))
        self.assertEqual(len(arms.system_hydra_overrides("separated")), 2)
        ids = ["gpu-a", "gpu-b", "gpu-c", "gpu-d"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for role, offset in (("actor", 0), ("rollout", 2)):
                for rank in range(2):
                    gate.publish(path / f"system-{role}-{rank}.json", dict(
                        arm="separated", role=role, rank=rank, uuid=ids[rank+offset], sm_count=50, client_cap=None))
            self.assertEqual(len(arms.verify_role_receipts(path, "separated", ids)), 4)
            with self.assertRaises(ValueError):
                arms.verify_role_receipts(path, "separated", list(reversed(ids)))

    def test_gate_only_spends_measured_slack_and_respects_quota_and_age(self):
        busy = dict(busy=True, start=100., version=1, train_seconds=10., next_quota_ready=False)
        self.assertEqual(gate.hold_seconds(busy, 102., 1, 1, 9., 0.), 0)
        self.assertEqual(gate.hold_seconds(busy, 102., 1, 1, 3., 0.), 1.)
        self.assertEqual(gate.hold_seconds(busy, 102., 1, 1, 3., 7.9), 8.-7.9)
        self.assertEqual(gate.hold_seconds(dict(busy, next_quota_ready=True), 102., 1, 1, None, 0.), 1.)
        for state, now, version in [(None,102.,1), (busy,130.,1), (busy,102.,7), (dict(busy,busy=False),102.,1)]:
            self.assertEqual(gate.hold_seconds(state, now, version, 1, 3., 0.), 0.)

    def test_real_async_gate_waits_only_on_training_requests_and_unblocks_on_release(self):
        class Work:
            async def async_wait(self):
                return [SimpleNamespace(is_last=False)]
        class Rollout:
            _rank = 0
            version = staleness_threshold = 1
            def recv_from(self, *args, **kwargs):
                return Work()
            async def generate_one_step(self):
                self.received = await self.recv_from(tag="train_policy", async_op=True).async_wait()
        gate.install_rollout_gate(Rollout)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ACCERL_ROLLOUT_COUNTER_DIR=tmp):
            directory = Path(tmp)
            state = dict(busy=True, start=time.monotonic(), train_seconds=2., next_quota_ready=True, version=1)
            path = directory / "gate-actor-0.json"
            gate.publish(path, state)
            worker = Rollout()
            async def run():
                pending = asyncio.create_task(worker.generate_one_step())
                await asyncio.sleep(.01)
                self.assertFalse(pending.done())
                self.assertIsInstance(worker.recv_from(tag="weights", async_op=True), Work)
                gate.publish(path, dict(state,busy=False))
                await asyncio.wait_for(pending, 1.)
            asyncio.run(run())
            self.assertFalse(worker.received[0].is_last)
            event = json.loads((directory / "gate-rollout-0.jsonl").read_text())
            self.assertTrue(event["grant"])
            self.assertGreater(event["wait_seconds"], 0.)

    def test_asymmetric_mps_caps_and_role_init_verification(self):
        self.assertEqual(arms.expected_client_cap("bidir", "actor"), "90")
        self.assertEqual(arms.expected_client_cap("bidir", "rollout"), "100")
        self.assertEqual(arms.expected_client_cap("partial_mps", "actor"), "90")
        self.assertEqual(arms.expected_client_cap("partial_bidir", "rollout"), "100")
        ids = ["gpu-a", "gpu-b", "gpu-c", "gpu-d"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for role, cap in (("actor", "90"), ("rollout", "100")):
                for rank in range(4):
                    gate.publish(path / f"system-{role}-{rank}.json", dict(
                        arm="partial_bidir", role=role, rank=rank, uuid=ids[rank], sm_count=70 if role == "actor" else 78, client_cap=cap))
            self.assertEqual(len(arms.verify_role_receipts(path, "partial_bidir", ids)), 8)

        class DummyWorker:
            def __init__(self):
                self.seen_cap = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")

        gate.install_role_mps_init(DummyWorker, "actor")
        with patch.dict(os.environ, {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "100", "ACCERL_ACTOR_MPS_PERCENT": "90"}):
            w = DummyWorker()
            self.assertEqual(w.seen_cap, "90")

    def test_buffered_next_quota_includes_rollout_stores_and_yield_planner(self):
        q = queue.Queue()
        q.put(SimpleNamespace(env_name="env0", versions=torch.tensor([5, 5])))
        q.put(SimpleNamespace(env_name="env0", versions=torch.tensor([3, 5])))  # stale (< 5)
        worker = SimpleNamespace(
            version=5,
            staleness_threshold=1,
            rollout_store_quotas={"env0": 2},
            _recv_queue=q,
            rollout_stores={"env0": SimpleNamespace(sl=[((5.0, 5.0), 0, None), ((4.0, 4.0), 1, None)])},
        )
        ready, counts = gate.buffered_next_quota(worker)
        self.assertTrue(ready)
        self.assertEqual(counts, {"env0": 2})
        self.assertEqual(gate.quota_deficit(counts, worker.rollout_store_quotas), 0)
        self.assertEqual(gate.plan_actor_microstep_yield(0, 2, 14), 0.0)
        y_half = gate.plan_actor_microstep_yield(1, 2, 14)
        y_full = gate.plan_actor_microstep_yield(2, 2, 14)
        self.assertGreater(y_half, 0.0)
        self.assertGreater(y_full, y_half)
        self.assertLessEqual(y_full * 13, 1.600001)

    def test_prune_nonfinal_optimizer_state_preserves_full_weights(self):
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "global_step_25"
            dcp = ckpt / "actor" / "dcp_checkpoint"
            msd = ckpt / "actor" / "model_state_dict"
            dcp.mkdir(parents=True)
            msd.mkdir(parents=True)
            (dcp / "opt_shard.pt").write_bytes(b"0" * 1024)
            # Without full_weights.pt, refuses to prune.
            res_missing = matched.prune_nonfinal_optimizer_state(ckpt)
            self.assertFalse(res_missing["pruned_dcp"])
            self.assertTrue(dcp.is_dir())
            # With non-empty full_weights.pt, prunes ONLY dcp_checkpoint.
            (msd / "full_weights.pt").write_bytes(b"weights")
            res = matched.prune_nonfinal_optimizer_state(ckpt)
            self.assertTrue(res["pruned_dcp"])
            self.assertEqual(res["freed_bytes"], 1024)
            self.assertFalse(dcp.exists())
            self.assertTrue((msd / "full_weights.pt").is_file())

    @unittest.skipUnless(
        os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
        "POSIX CPU Gloo required",
    )
    def test_2rank_gloo_rlinf_bidir_lockstep_yield(self):
        with TemporaryDirectory() as tmp:
            store_uri = (Path(tmp) / "gloo_rlinf_bidir").as_uri()
            out_dir = Path(tmp) / "counters"
            out_dir.mkdir()
            mp.spawn(_run_rlinf_bidir_gloo_rank, args=(store_uri, str(out_dir)), nprocs=2, join=True)
