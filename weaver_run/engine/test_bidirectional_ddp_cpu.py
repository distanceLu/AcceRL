"""CPU unit tests for DDP post-backward deferred forward vote and bidirectional trainer-yield gate."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr
from datetime import timedelta
import io
import os
from pathlib import Path
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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
    def test_m24_controls_round_trip_through_queue(self):
        from weaver_run.reference_site.queue_wrapper import training_entry
        from training_topology import SPLIT_LAYOUT, ray_init_options
        parser = argparse.ArgumentParser()
        launch.add_rollout_arguments(parser)
        self.assertIsNone(parser.parse_args([]).trainer_yield_control)
        self.assertFalse(parser.parse_args([]).trainer_yield_gate)
        for mode in ("fixed", "threshold"):
            flag = "--trainer-yield-" + mode
            parsed = parser.parse_args([flag, "--rollout-inventory-gate", "--jit-train-micro", "24",
                                        "--real-workers", "12"])
            self.assertEqual(parsed.trainer_yield_control, mode)
            self.assertFalse(parsed.trainer_yield_gate)
            parsed.model_free = parsed.trajectory_jit = parsed.batch_autotune = True
            parsed.real_sampling = "uniform_blocks"
            parsed.num_eval_workers = 0
            parsed.source, parsed.root = REPO / "weaver_run/engine", REPO
            opts = training_entry.mode_kwargs(parsed)
            self.assertEqual(opts["trainer_yield_control"], mode)
            self.assertIn(flag, training_entry.runner_command(parsed))
            env = training_entry.launch_environment(parsed.root, parsed.source, {}, **opts)
            self.assertEqual(env["ACCERL_TRAINER_YIELD_CONTROL"], mode)
            self.assertNotIn("ACCERL_TRAINER_YIELD_GATE", env)
            with patch.dict(os.environ, env):
                ray = ray_init_options([], SPLIT_LAYOUT, active_kinds=("policy",))
            self.assertEqual(ray["runtime_env"]["env_vars"]["ACCERL_TRAINER_YIELD_CONTROL"], mode)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([flag, "--trainer-yield-gate"])
            for micro, band1 in ((16, True), (24, False)):
                with self.assertRaises(ValueError):
                    launch.rollout_options(True, 12, True, band1, trajectory_jit=True,
                                           real_sampling="uniform_blocks", jit_train_micro=micro,
                                           trainer_yield_control=mode)

    def test_threshold_control_rejects_missing_inventory_or_mixed_modes(self):
        for inventory, enabled in ((None, False), ({}, False), ({"eligible_next": 475}, True)):
            with self.assertRaises(ValueError):
                jit_rt.compute_trainer_yield_plan(inventory, enabled=enabled, num_micros=6, control="threshold")

    def test_m24_controls_keep_five_boundaries_and_record_actual_timings(self):
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        for mode, eligible, count in (("fixed", 900, 5), ("fixed", 0, 5),
                                      ("threshold", 479, 5), ("threshold", 480, 0)):
            owner, eng = _make_ddp_owner(ids, admission_inventory=dict(
                batch_size=576, eligible_next=eligible, next_two_versions_ready=eligible >= 576))
            env = {"ACCERL_FAST_JIT_BOUNDARIES": "1", "ACCERL_JIT_TRAIN_MICRO": "24",
                   "ACCERL_TRAINER_YIELD_GATE": "0", "ACCERL_TRAINER_YIELD_CONTROL": mode,
                   "ACCERL_MF_H2D_PREFETCH": "0"}
            sleeps = []
            with patch.dict(os.environ, env), patch.object(jit_rt.time, "sleep", side_effect=sleeps.append):
                jit_rt.run_jit_policy_update(
                    owner, obs, actions, old_logits, original_denominators=denoms,
                    micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
                )
            self.assertEqual(eng.global_steps, 1)
            self.assertEqual(sleeps, [0.0875] * count)
            win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
            self.assertEqual(win["trainer_yield_mode"], mode)
            self.assertEqual(win["trainer_yield_micro_count"], count)
            self.assertEqual(win["trainer_yield_triggered"], bool(count))
            self.assertAlmostEqual(win["trainer_yield_planned_s"], count * 0.0875)
            self.assertAlmostEqual(win["trainer_yield_total_s"],
                                   win["trainer_yield_drain_s"] + win["trainer_yield_sleep_s"])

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

    def test_missing_batch_size_falls_back_to_default_batch_size(self):
        # Regression for pos=209: FreshPolicyReplay.model_free_inventory() omits 'batch_size'.
        raw_inv = {
            "eligible_now": 452,
            "eligible_next": 452,
            "eligible_second": 452,
            "next_two_batch_slots": 844,
            "two_version_slots": 844,
            "policy_version": 30,
            "next_batch_ready": False,
            "next_two_batches_ready": False,
            "next_two_versions_ready": False,
        }
        trig, cnt, per = jit_rt.compute_trainer_yield_plan(
            raw_inv, enabled=True, num_micros=6, default_batch_size=576,
            max_per_micro_s=0.25, max_per_update_s=1.25,
        )
        self.assertTrue(trig)
        self.assertEqual(cnt, 5)
        self.assertAlmostEqual(per, 0.25 * 0.35, places=6)

        # Also verify the real SegmentReplay.model_free_inventory() dict (which omits batch_size)
        # triggers Band-3 via default_batch_size fallback both directly and inside run_jit_policy_update.
        from fresh_policy_replay import SegmentReplay
        replay = SegmentReplay(1000, SimpleNamespace(
            real_only=True, replay_age_limits=True, max_policy_age=5, max_sample_uses=4,
        ))
        inv = replay.model_free_inventory(576)
        self.assertNotIn("batch_size", inv)
        trig_empty, cnt_empty, per_empty = jit_rt.compute_trainer_yield_plan(
            inv, enabled=True, num_micros=6, default_batch_size=576,
        )
        self.assertTrue(trig_empty)
        self.assertEqual(cnt_empty, 5)
        self.assertAlmostEqual(per_empty, 0.25, places=6)

        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids, micro=24, super_batch_size=144, version=5,
            admission_inventory=raw_inv,
        )
        eng.backend = "deepspeed_zero2"
        eng.communicates_during_backward = True
        sleep_calls = []
        env = {
            "ACCERL_FAST_JIT_BOUNDARIES": "1",
            "ACCERL_JIT_TRAIN_MICRO": "24",
            "ACCERL_TRAINER_YIELD_GATE": "1",
            "ACCERL_MF_H2D_PREFETCH": "0",
        }
        # In single-rank test, default_batch_size=len(obs)=144; with next_two_versions_ready=False,
        # Band-3 floor (0.35 * 0.25) still triggers cleanly even without 'batch_size' in raw_inv.
        with patch.dict(os.environ, env, clear=False), \
             patch.object(jit_rt.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
            jit_rt.run_jit_policy_update(
                owner, obs, actions, old_logits,
                original_denominators=denoms,
                micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
            )
        self.assertEqual(len(sleep_calls), 5)
        win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
        self.assertEqual(win["admission_batch_size"], 144)
        self.assertTrue(win["trainer_yield_triggered"])
        self.assertEqual(win["trainer_yield_micro_count"], 5)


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

    def test_zero2_communicating_backend_supports_lockstep_trainer_yield(self):
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids,
            micro=24,
            super_batch_size=144,
            version=5,
            admission_inventory={"batch_size": 576, "eligible_next": 288, "next_two_versions_ready": False},
        )
        # Simulate ZeRO-2/ZeRO-3/FSDP backend that performs collectives during backward.
        eng.backend = "deepspeed_zero2"
        eng.communicates_during_backward = True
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
        self.assertEqual(len(sleep_calls), 5)
        win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
        self.assertEqual(win["policy_backend"], "deepspeed_zero2")
        self.assertTrue(win["engine_communicates_during_backward"])
        self.assertFalse(win["post_backward_deferred_forward_vote"])
        self.assertTrue(win["trainer_yield_gate_enabled"])
        self.assertTrue(win["trainer_yield_triggered"])
        self.assertEqual(win["trainer_yield_micro_count"], 5)
        self.assertEqual(win["admission_eligible_next"], 288)
        self.assertFalse(win["admission_next_two_versions_ready"])

    def test_launch_validation_for_trainer_yield_gate(self):
        for backend in ("ddp", "zero2"):
            opts = launch.rollout_options(
                True, 12, True, True,
                trajectory_jit=True, real_sampling="uniform_blocks",
                policy_backend=backend, flat_ipc_weights=True, trainer_yield_gate=True,
            )
            self.assertTrue(opts["trainer_yield_gate"])
            args = launch.rollout_arguments(**opts)
            self.assertIn("--trainer-yield-gate", args)
        with self.assertRaises(ValueError):
            launch.rollout_options(
                True, 12, True, True,
                trajectory_jit=False, real_sampling="uniform_blocks",
                policy_backend="zero2", trainer_yield_gate=True,
            )
        with self.assertRaises(ValueError):
            launch.rollout_options(
                False, 12, True, True,
                trajectory_jit=True, real_sampling="uniform_blocks",
                policy_backend="zero2", trainer_yield_gate=True,
            )


def _run_zero2_lockstep_yield_gloo_rank(rank, store_uri):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=store_uri, rank=rank, world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        ids, batch, denoms = _make_cohort(144, version=5)
        obs, actions, _, old_logits, _ = batch
        owner, eng = _make_ddp_owner(
            ids,
            micro=24,
            super_batch_size=144,
            version=5,
            admission_inventory={"batch_size": 576, "eligible_next": 288, "next_two_versions_ready": False},
        )
        owner.rank = rank
        eng.backend = "deepspeed_zero2"
        eng.communicates_during_backward = True
        orig_backward = eng.backward
        bwd_collectives = [0]

        def communicating_backward(loss):
            orig_backward(loss)
            # Simulate ZeRO-2 per-microstep ReduceScatter / ZeRO-3 AllGather+ReduceScatter.
            token = torch.tensor([float(rank + 1)], dtype=torch.float32)
            dist.all_reduce(token, op=dist.ReduceOp.SUM)
            assert float(token.item()) == 3.0
            bwd_collectives[0] += 1

        eng.backward = communicating_backward
        sleep_calls = []

        def jittered_sleep(duration):
            sleep_calls.append(duration)
            # Small asymmetric wakeup jitter across ranks to verify lockstep boundary safety.
            if rank == 0:
                jit_rt.time.monotonic()

        env = {
            "ACCERL_FAST_JIT_BOUNDARIES": "1",
            "ACCERL_JIT_TRAIN_MICRO": "24",
            "ACCERL_TRAINER_YIELD_GATE": "1",
            "ACCERL_MF_H2D_PREFETCH": "0",
        }
        with patch.dict(os.environ, env, clear=False), \
             patch.object(jit_rt.time, "sleep", side_effect=jittered_sleep):
            jit_rt.run_jit_policy_update(
                owner, obs, actions, old_logits,
                original_denominators=denoms,
                micro_begin=lambda *a, **k: {}, micro_end=lambda *a, **k: None, trim=lambda *a: None,
            )
        assert bwd_collectives[0] == 6, f"expected 6 per-microstep collectives, got {bwd_collectives[0]}"
        assert len(sleep_calls) == 5, f"expected 5 interior yields, got {len(sleep_calls)}"
        assert eng.global_steps == 1
        win = [ev[1]["details"] for ev in owner._events if ev[0] == "jit_gae_optimizer_window"][-1]
        assert win["policy_backend"] == "deepspeed_zero2"
        assert win["engine_communicates_during_backward"] is True
        assert win["post_backward_deferred_forward_vote"] is False
        assert win["trainer_yield_gate_enabled"] is True
        assert win["trainer_yield_triggered"] is True
        assert win["trainer_yield_micro_count"] == 5
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
    "POSIX CPU Gloo required",
)
class Zero2DistributedYieldGlooTests(unittest.TestCase):
    def test_2rank_gloo_zero2_per_microstep_collectives_and_lockstep_yield(self):
        with tempfile.TemporaryDirectory() as folder:
            store_uri = (Path(folder) / "gloo_zero2_yield_store").as_uri()
            mp.spawn(_run_zero2_lockstep_yield_gloo_rank, args=(store_uri,), nprocs=2, join=True)


class FreezeVitAndLmHeadEpsTests(unittest.TestCase):
    def test_ddp_engine_supports_separate_lm_head_adam_eps_group(self):
        class _TwoHeadPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora = torch.nn.Linear(4, 4, bias=False)
                self.lm_head = torch.nn.Linear(4, 4, bias=False)
                self.value_head = torch.nn.Linear(4, 1, bias=False)

            def get_parameter_groups(self, *, lm_head_eps=None):
                groups = [{"name": "policy", "params": list(self.lora.parameters())}]
                if lm_head_eps is not None:
                    groups.append({"name": "policy_lm_head", "params": list(self.lm_head.parameters()), "eps": float(lm_head_eps)})
                else:
                    groups[0]["params"].extend(list(self.lm_head.parameters()))
                groups.append({"name": "value", "params": list(self.value_head.parameters())})
                return groups

        from weaver_run.engine.ddp_engine import PolicyDDPEngine
        mod = _TwoHeadPolicy()
        eng = PolicyDDPEngine(
            mod, micro_batch=2, accumulation_steps=2, policy_lr=2.5e-5, value_lr=1e-4,
            bf16=False, use_fused=False, lm_head_eps=1e-5,
        )
        names_and_eps = [(pg["name"], pg["eps"], pg["lr"]) for pg in eng.optimizer.param_groups]
        self.assertEqual(names_and_eps, [
            ("policy", 1e-8, 2.5e-5),
            ("policy_lm_head", 1e-5, 2.5e-5),
            ("value", 1e-8, 1e-4),
        ])
        x = torch.randn(2, 4)
        for _ in range(2):
            loss = mod.lm_head(mod.lora(x)).sum() + mod.value_head(x).sum()
            eng.backward(loss)
            eng.step()
        self.assertEqual(eng.global_steps, 1)

    def test_rollout_options_validate_freeze_vit_and_lm_head_eps(self):
        from weaver_run import launch
        opts = launch.rollout_options(
            True, real_workers=12, no_micro_cache_trim=True, rollout_inventory_gate=True,
            trajectory_jit=True, real_sampling="uniform_blocks", freeze_vit=True, lm_head_adam_eps=1e-5,
        )
        self.assertTrue(opts["freeze_vit"])
        self.assertAlmostEqual(opts["lm_head_adam_eps"], 1e-5)
        argv = launch.rollout_arguments(**opts)
        self.assertIn("--freeze-vit", argv)
        self.assertEqual(argv[argv.index("--lm-head-adam-eps") + 1], "1e-05")
        with self.assertRaises(ValueError):
            launch.rollout_options(True, trajectory_jit=False, freeze_vit=True)
        with self.assertRaises(ValueError):
            launch.rollout_options(True, trajectory_jit=True, lm_head_adam_eps=0.0)


if __name__ == "__main__":
    unittest.main()
