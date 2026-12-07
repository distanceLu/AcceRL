import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from weaver_run.reference_site import rlinf_system_arms as arms
from weaver_run.reference_site.rlinf_counters import system_gate as gate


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
