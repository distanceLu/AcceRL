"""CPU unit tests for DDP post-backward deferred forward vote and bidirectional trainer-yield gate."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if "fcntl" not in sys.modules:
    try:
        import fcntl  # noqa: F401
    except ImportError:
        _fake_fcntl = types.ModuleType("fcntl")
        _fake_fcntl.LOCK_EX = 2
        _fake_fcntl.flock = lambda *a, **k: None
        sys.modules["fcntl"] = _fake_fcntl

REPO = Path(__file__).resolve().parents[2]
for entry in (str(REPO / "weaver_run" / "engine"), str(REPO / "weaver_run"), str(REPO)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from advantage_ema import AdvantageEMA
from ddp_engine import PolicyDDPEngine
import jit_gae_runtime as jit_rt
import launch
from test_jit_gae_cpu import ToyModel
from test_jit_micro_and_deferred_vote_cpu import _make_cohort


class _DDPToyModel(ToyModel):
    def get_parameter_groups(self):
        return [
            {"name": "policy", "params": list(self.parameters())},
            {"name": "value", "params": []},
        ]


def _make_ddp_owner(ids, *, micro=24, super_batch_size=144, version=5, admission_inventory=None, fail_on_call=None):
    torch.manual_seed(0)
    mod = _DDPToyModel()
    gas = super_batch_size // micro
    eng = PolicyDDPEngine(
        mod, micro_batch=micro, accumulation_steps=gas, policy_lr=1e-4, value_lr=1e-3,
        bf16=False, world_size=1, use_fused=False,
    )
    ema = AdvantageEMA("cpu")
    ema.commit(torch.tensor([2.0, 0.0, 2.0]), expected_updates=0, optimizer_succeeded=True)
    events = []
    config = SimpleNamespace(
        jit_gae_mode="fused",
        advantage_norm="ema_zscore",
        jit_context_micro=2,
        advantage_ema_beta=0.9,
        advantage_scale_floor=0.001,
        policy_sampling="chunks",
    )

    def verify(engine, kind, before, skips):
        if engine.global_steps - before != 1 or engine.skipped_steps - skips != 0:
            raise RuntimeError("Failed optimizer window")

    owner = SimpleNamespace(
        model=eng,
        base_model=mod,
        fresh_config=config,
        advantage_ema=ema,
        cfg=SimpleNamespace(lora_dropout=0.0),
        rank=0,
        global_step=version,
        super_batch_size=super_batch_size,
        train_batch_size=micro,
        vf_coef=0.5,
        ent_coef=0.0,
        kl_coef=0.03,
        clip_mode="gipo",
        clip_eps=0.2,
        policy_train_start_step=0,
        capture_policy_metadata={
            "fresh_versions": [version, 1],
            "jit_pending": True,
            "sample_ids": list(ids),
            "real_sampling": "uniform_blocks",
            "admission_inventory": admission_inventory,
        },
        telemetry=SimpleNamespace(event=lambda kind, **kw: events.append((kind, kw))),
        _events=events,
        _verify_optimizer_update=verify,
        _calls=0,
    )

    orig_forward = eng.forward

    def tracked_forward(inputs):
        idx = owner._calls
        owner._calls += 1
        logits, value = orig_forward(inputs)
        if fail_on_call is not None and idx == fail_on_call:
            logits = logits.clone()
            logits[0, 0, 0, 0] = float("nan")
        return logits, value

    eng.forward = tracked_forward
    return owner, eng


class TrainerYieldPlanTests(unittest.TestCase):
    def test_healthy_inventory_zero_yield(self):
        trig, cnt, per = jit_rt.compute_trainer_yield_plan(
            {"batch_size": 576, "eligible_next": 600, "next_two_versions_ready": True},
            enabled=True,
            num_micros=6,
        )
        self.assertFalse(trig)
        self.assertEqual(cnt, 0)
        self.assertEqual(per, 0.0)

    def test_disabled_zero_yield(self):
        trig, cnt, per = jit_rt.compute_trainer_yield_plan(
            {"batch_size": 576, "eligible_next": 0, "next_two_versions_ready": False},
            enabled=False,
            num_micros=6,
        )
        self.assertFalse(trig)
        self.assertEqual(per, 0.0)

    def test_starvation_risk_scales_and_caps(self):
        trig, cnt, per = jit_rt.compute_trainer_yield_plan(
            {"batch_size": 576, "eligible_next": 288, "next_two_versions_ready": True},
            enabled=True,
            num_micros=6,
            max_per_micro_s=0.25,
            max_per_update_s=1.0,
        )
        self.assertTrue(trig)
        self.assertEqual(cnt, 5)
        self.assertAlmostEqual(per, 0.125, places=6)

        trig2, cnt2, per2 = jit_rt.compute_trainer_yield_plan(
            {"batch_size": 576, "eligible_next": 0, "next_two_versions_ready": False},
            enabled=True,
            num_micros=6,
            max_per_micro_s=0.25,
            max_per_update_s=1.0,
        )
        self.assertTrue(trig2)
        self.assertEqual(cnt2, 5)
        self.assertAlmostEqual(per2, 0.20, places=6)

    def test_not_two_versions_ready_floor(self):
        trig, cnt, per = jit_rt.compute_trainer_yield_plan(
            {"batch_size": 576, "eligible_next": 576, "next_two_versions_ready": False},
            enabled=True,
            num_micros=6,
            max_per_micro_s=0.25,
            max_per_update_s=1.25,
        )
        self.assertTrue(trig)
        self.assertEqual(cnt, 5)
        self.assertAlmostEqual(per, 0.25 * 0.35, places=6)


class DDPPostBackwardVoteAndYieldTests(unittest.TestCase):
    def test_ddp_post_backward_vote_and_yield_telemetry(self):
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids,
            micro=24,
            super_batch_size=144,
            version=5,
            admission_inventory={"batch_size": 576, "eligible_next": 288, "next_two_versions_ready": False},
        )
        sleep_calls = []
        env = {
            "ACCERL_FAST_JIT_BOUNDARIES": "1",
            "ACCERL_JIT_TRAIN_MICRO": "24",
            "ACCERL_TRAINER_YIELD_GATE": "1",
            "ACCERL_MF_H2D_PREFETCH": "0",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(jit_rt.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
            jit_rt.run_jit_policy_update(
                owner, obs, actions, old_logits,
                original_denominators=denoms,
                micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
            )
        self.assertEqual(eng.global_steps, 1)
        self.assertEqual(len(sleep_calls), 5)  # GAS=6 (144/24) -> 5 interior boundaries
        win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
        self.assertTrue(win["post_backward_deferred_forward_vote"])
        self.assertTrue(win["trainer_yield_gate_enabled"])
        self.assertTrue(win["trainer_yield_triggered"])
        self.assertEqual(win["trainer_yield_micro_count"], 5)
        self.assertEqual(win["admission_eligible_next"], 288)
        self.assertFalse(win["admission_next_two_versions_ready"])

    def test_ddp_healthy_inventory_triggers_zero_yields(self):
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids,
            micro=24,
            super_batch_size=144,
            version=5,
            admission_inventory={"batch_size": 576, "eligible_next": 900, "next_two_versions_ready": True},
        )
        sleep_calls = []
        env = {
            "ACCERL_FAST_JIT_BOUNDARIES": "1",
            "ACCERL_JIT_TRAIN_MICRO": "24",
            "ACCERL_TRAINER_YIELD_GATE": "1",
            "ACCERL_MF_H2D_PREFETCH": "0",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(jit_rt.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
            jit_rt.run_jit_policy_update(
                owner, obs, actions, old_logits,
                original_denominators=denoms,
                micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
            )
        self.assertEqual(eng.global_steps, 1)
        self.assertEqual(sleep_calls, [])
        win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
        self.assertFalse(win["trainer_yield_triggered"])
        self.assertEqual(win["trainer_yield_micro_count"], 0)

    def test_ddp_post_backward_vote_aborts_before_step_on_nan(self):
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids,
            micro=24,
            super_batch_size=144,
            version=5,
            admission_inventory={"batch_size": 576, "eligible_next": 1000, "next_two_versions_ready": True},
            fail_on_call=2,
        )
        with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1", "ACCERL_JIT_TRAIN_MICRO": "24", "ACCERL_MF_H2D_PREFETCH": "0"}, clear=False):
            with self.assertRaises(RuntimeError):
                jit_rt.run_jit_policy_update(
                    owner, obs, actions, old_logits,
                    original_denominators=denoms,
                    micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
                )
        self.assertGreaterEqual(owner._calls, 3)
        self.assertEqual(eng.global_steps, 0)
        self.assertFalse(eng.has_uncommitted_grads())

    def test_launch_validation_for_trainer_yield_gate(self):
        opts = launch.rollout_options(
            True, 12, True, True,
            trajectory_jit=True, real_sampling="uniform_blocks",
            policy_backend="ddp", flat_ipc_weights=True, trainer_yield_gate=True,
        )
        self.assertTrue(opts["trainer_yield_gate"])
        args = launch.rollout_arguments(**opts)
        self.assertIn("--trainer-yield-gate", args)
        with self.assertRaises(ValueError):
            launch.rollout_options(
                True, 12, True, True,
                trajectory_jit=True, real_sampling="uniform_blocks",
                policy_backend="zero2", trainer_yield_gate=True,
            )


if __name__ == "__main__":
    unittest.main()
