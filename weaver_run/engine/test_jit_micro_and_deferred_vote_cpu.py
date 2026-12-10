"""CPU tests for larger trajectory-JIT micro-batches (24/36/48) and opt-in distributed deferred forward vote."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ENGINE_DIR = Path(__file__).resolve().parent
WEAVER_RUN_DIR = ENGINE_DIR.parent
REPO_ROOT = WEAVER_RUN_DIR.parent
for entry in (str(ENGINE_DIR), str(WEAVER_RUN_DIR), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from advantage_ema import AdvantageEMA
from batch_autotune import BatchAutotuneConfig, BatchAutotuner
from batch_autotune_runtime import BatchAutotuneRuntime, configure_training
from fresh_config import FreshConfig
from fresh_policy_replay import SegmentReplay
import jit_gae_runtime
from jit_gae_runtime import run_jit_policy_update
from policy_batch_receipts import validate_policy_batch_mode_receipts
from policy_joint_batch_mode import PolicyJointBatchMode
import spatial_startup_probe
import trainer_compile
from test_autobatch_mode_cpu import adaptive_rows
from test_fresh_policy_replay_cpu import segment
from test_jit_gae_cpu import ToyEngine, ToyModel
from test_policy_joint_batch_mode_cpu import CpuEngine, run_phase, trainer


def _make_cohort(num_samples=144, *, version=5):
    cfg = FreshConfig(refresh_gae=True, replay_age_limits=True)
    replay = SegmentReplay(max(256, num_samples * 2), cfg)
    ids = []
    seg_idx = 0
    while len(ids) < num_samples:
        seg = segment(f"seg{seg_idx}", source="real", count=8, terminal=(seg_idx % 2 == 0))
        if seg_idx % 3 == 1:
            mask = seg.action_mask.copy()
            mask[1:, 1] = False
            seg = replace(seg, action_mask=mask)
        replay.add(seg)
        for chunk_i in range(8):
            if len(ids) < num_samples:
                ids.append(seg.sample_id(chunk_i))
        seg_idx += 1
    replay.set_versions(version, 1)
    # Compute valid token counts per original 8-sample group before materializing JIT context.
    masks = np.stack([replay.segments[replay.samples[sid]["segment_id"]].action_mask[replay.samples[sid]["index"]] for sid in ids])
    denoms = []
    denoms_by_id = {}
    for i, sid in enumerate(ids):
        g = (i // 8) * 8
        d = int(masks[g : g + 8].sum())
        denoms.append(d)
        denoms_by_id[sid] = d
    batch, _ = replay.materialize(ids, jit_denominators=denoms_by_id)
    return ids, batch, denoms


def _make_owner(model, ids, *, micro, super_batch_size=144, version=5):
    gas = super_batch_size // micro
    engine = ToyEngine(model, gas=gas)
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

    def verify(eng, kind, before, skips):
        if eng.global_steps - before != 1 or eng.skipped_steps - skips != 0:
            raise RuntimeError("Failed optimizer window")

    return SimpleNamespace(
        model=engine,
        base_model=model,
        fresh_config=config,
        global_step=version,
        super_batch_size=super_batch_size,
        train_batch_size=micro,
        rank=0,
        world_size=4,
        cfg=SimpleNamespace(lora_dropout=0.0),
        capture_policy_metadata=dict(sample_ids=list(ids), fresh_versions=[version, 1], jit_pending=True),
        vf_coef=0.5,
        ent_coef=0.01,
        kl_coef=0.1,
        clip_mode="gipo",
        clip_eps=0.2,
        policy_train_start_step=0,
        advantage_ema=ema,
        telemetry=SimpleNamespace(event=lambda name, **kw: events.append((name, kw))),
        events=events,
        _verify_optimizer_update=verify,
    )


class _AccumulatingZeroEngine(ToyEngine):
    """Records exact GAS-averaged parameter gradients without stepping weights."""

    def __init__(self, module, gas):
        super().__init__(module, gas=gas)
        self.saved_grads = None

    def backward(self, loss):
        (loss / self.gas).backward()

    def step(self):
        self.micro_steps += 1
        if self.micro_steps % self.gas == 0:
            self.saved_grads = {name: p.grad.detach().clone() for name, p in self.module.named_parameters()}
            for p in self.module.parameters():
                p.grad = None
            self.global_steps += 1


def _run_gloo_nan_rank(rank, store_uri):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        ids, batch, _ = _make_cohort(16)

        class NanOnFirstMicro(ToyModel):
            def __init__(self):
                super().__init__()
                self.grad_calls = 0

            def forward(self, inputs):
                logits, value = super().forward(inputs)
                if rank == 0 and torch.is_grad_enabled():
                    self.grad_calls += 1
                    if self.grad_calls == 1:
                        value = value * float("nan")
                return logits, value

        owner = _make_owner(NanOnFirstMicro(), ids, micro=8, super_batch_size=16)
        owner.rank = rank
        owner.world_size = 2
        backward_calls = []

        def backward(loss):
            backward_calls.append(1)
            # Simulate ZeRO-2 per-microstep reduce_ipg_grads collective.
            dist.all_reduce(torch.ones((), dtype=torch.int32))
            loss.backward()

        owner.model.backward = backward
        with patch.dict(
            os.environ,
            ACCERL_FAST_JIT_BOUNDARIES="1",
            ACCERL_DEFERRED_FORWARD_VOTE="1",
            ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE="1",
        ):
            try:
                run_jit_policy_update(
                    owner,
                    batch[0],
                    batch[1],
                    batch[3],
                    micro_begin=lambda *a, **k: None,
                    micro_end=lambda *a, **k: None,
                    trim=lambda _: None,
                )
            except RuntimeError as exc:
                if "JIT rank preparation/forward failed" not in str(exc):
                    raise
            else:
                raise AssertionError("Deferred distributed vote did not catch NaN before optimizer boundary")
        # Micro 0 backward ran in lockstep on both ranks; micro 1 backward was aborted before step.
        assert len(backward_calls) == 1, f"rank {rank} backward_calls={backward_calls}"
        assert owner.model.global_steps == 0
        assert owner.advantage_ema.updates == 1
        assert owner._jit_receipts is None
    finally:
        dist.destroy_process_group()


class LargerJitMicroGeometryTests(unittest.TestCase):
    def test_fixed_micro_24_36_48_pass_autotuner_mode_and_receipts(self):
        for micro in (16, 24, 36, 48):
            gas = 144 // micro
            with self.subTest(micro=micro, gas=gas):
                tuner = BatchAutotuner(BatchAutotuneConfig(enabled=True), fixed_train_micro=micro)
                self.assertEqual(tuner.current, dict(train_micro=micro, refresh_micro=2))
                self.assertTrue(tuner.frozen)

                owner = trainer(CpuEngine())
                owner.world_config = SimpleNamespace(backend="model_free")
                owner._batch_autotune_enabled = True
                modes = PolicyJointBatchMode(owner, verify_sources=False, autotune=True)
                owner._policy_joint_batch_mode = modes
                for step in range(1, 4):
                    cfg = configure_training(owner, step, micro)
                    self.assertEqual(cfg["micro"], micro)
                    receipt = modes.begin(step, micro=micro)
                    self.assertEqual((receipt["micro"], receipt["gas"]), (micro, gas))
                    boundaries, used, mean_grad = run_phase(owner, step)
                    self.assertEqual(boundaries, [gas])
                    self.assertEqual(used, list(range(144)))
                    self.assertEqual(owner.model.optimizer.committed_gradients[-1], mean_grad)
                    modes.complete(step)

                rows = adaptive_rows([[micro] * 3] * 4)
                report = validate_policy_batch_mode_receipts(
                    iter(rows), run_id="adaptive", steps=3, model_free=True, autotune=True
                )
                self.assertTrue(report["valid"])
                self.assertEqual(report["micro_steps_per_rank"], 3 * gas)
                self.assertEqual(report["global_exposures"], 3 * 576)
                self.assertEqual(report["final_policy_micro_GAS"], [micro, gas])

    def test_invalid_micro_sizes_are_rejected(self):
        cfg = BatchAutotuneConfig(enabled=True)
        for bad in (12, 32, 64, True):
            with self.assertRaises(ValueError):
                BatchAutotuner(cfg, fixed_train_micro=bad)
        owner = SimpleNamespace(
            _batch_autotune_enabled=True,
            training_role="policy",
            global_step=0,
            _policy_joint_batch_mode=SimpleNamespace(active=None),
            world_config=SimpleNamespace(backend="model_free"),
            rank=0,
        )
        for bad in (12, 32, 64):
            with self.assertRaises(ValueError):
                configure_training(owner, 1, bad)

    def test_batch_autotune_runtime_enforces_configured_fixed_jit_micro(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = BatchAutotuneRuntime(
                ray=None,
                trainers=[],
                inference_pool=[],
                replay=None,
                writer=None,
                experiment=None,
                directory=tmp,
                trajectory_jit=True,
                fixed_train_micro=36,
            )
            self.assertEqual(runtime.fixed_train_micro, 36)
            self.assertEqual(runtime.controller.current["train_micro"], 36)
            with self.assertRaises(ValueError):
                BatchAutotuneRuntime(
                    ray=None,
                    trainers=[],
                    inference_pool=[],
                    replay=None,
                    writer=None,
                    experiment=None,
                    directory=tmp,
                    trajectory_jit=False,
                    fixed_train_micro=24,
                )


class JitMicroNumericalEquivalenceTests(unittest.TestCase):
    def test_16_24_36_48_match_gradients_and_gae_receipts_on_same_144_cohort(self):
        ids, batch, denoms = _make_cohort(144)
        torch.manual_seed(1234)
        base_state = {k: v.detach().clone() for k, v in ToyModel().state_dict().items()}

        results = {}
        for micro in (16, 24, 36, 48):
            model = ToyModel()
            model.load_state_dict(base_state)
            owner = _make_owner(model, ids, micro=micro, super_batch_size=144)
            owner.model = _AccumulatingZeroEngine(model, gas=144 // micro)
            with patch.dict(os.environ, ACCERL_FAST_JIT_BOUNDARIES="1", ACCERL_JIT_TRAIN_MICRO=str(micro)):
                run_jit_policy_update(
                    owner,
                    batch[0],
                    batch[1],
                    batch[3],
                    original_denominators=denoms,
                    micro_begin=lambda *a, **k: None,
                    micro_end=lambda *a, **k: None,
                    trim=lambda _: None,
                )
            details = owner.events[-1][1]["details"]
            self.assertEqual(details["train_micro"], micro)
            self.assertEqual(details["gradient_accumulation"], 144 // micro)
            receipts = {row["sample_id"]: (row["advantage"], row["value_target"]) for row in owner._jit_receipts}
            results[micro] = (owner.model.saved_grads, receipts)

        ref_grads, ref_receipts = results[16]
        for micro in (24, 36, 48):
            grads, receipts = results[micro]
            self.assertEqual(set(receipts), set(ref_receipts))
            for sid in ref_receipts:
                self.assertAlmostEqual(receipts[sid][0], ref_receipts[sid][0], places=5)
                self.assertAlmostEqual(receipts[sid][1], ref_receipts[sid][1], places=5)
            for name in ref_grads:
                torch.testing.assert_close(grads[name], ref_grads[name], rtol=1e-4, atol=1e-5)

    def test_mismatched_env_jit_micro_is_rejected(self):
        ids, batch, denoms = _make_cohort(144)
        owner = _make_owner(ToyModel(), ids, micro=24, super_batch_size=144)
        with patch.dict(os.environ, ACCERL_FAST_JIT_BOUNDARIES="1", ACCERL_JIT_TRAIN_MICRO="16"):
            with self.assertRaises(RuntimeError):
                run_jit_policy_update(
                    owner,
                    batch[0],
                    batch[1],
                    batch[3],
                    original_denominators=denoms,
                    micro_begin=lambda *a, **k: None,
                    micro_end=lambda *a, **k: None,
                    trim=lambda _: None,
                )


class DistributedDeferredVoteTests(unittest.TestCase):
    def test_distributed_deferred_vote_is_opt_in_and_collapses_micro_syncs(self):
        ids, batch, denoms = _make_cohort(144)

        def run_once(extra_env):
            owner = _make_owner(ToyModel(), ids, micro=24, super_batch_size=144)
            votes = []
            def mock_sum(tensor):
                if tensor.dtype == torch.int32 and tensor.ndim == 0:
                    votes.append(int(tensor.item()))
                    return tensor
                tensor.mul_(4)
                return tensor

            with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1", "ACCERL_JIT_TRAIN_MICRO": "24", **extra_env}), \
                 patch.object(jit_gae_runtime, "_distributed", return_value=True), \
                 patch.object(jit_gae_runtime.dist, "get_world_size", return_value=4), \
                 patch.object(jit_gae_runtime, "_same_state", return_value=None), \
                 patch.object(jit_gae_runtime, "_sum", side_effect=mock_sum):
                run_jit_policy_update(
                    owner,
                    batch[0],
                    batch[1],
                    batch[3],
                    original_denominators=denoms,
                    micro_begin=lambda *a, **k: None,
                    micro_end=lambda *a, **k: None,
                    trim=lambda _: None,
                )
            return votes, owner.events[-1][1]["details"]

        default_votes, default_details = run_once({})
        # 1 prepare vote + 6 per-micro votes (GAS=6)
        self.assertEqual(len(default_votes), 7)
        self.assertFalse(default_details["deferred_forward_vote"])
        self.assertFalse(default_details["distributed_deferred_forward_vote"])

        opt_votes, opt_details = run_once({"ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE": "1"})
        # 1 prepare vote + 1 single boundary vote
        self.assertEqual(opt_votes, [0, 0])
        self.assertTrue(opt_details["deferred_forward_vote"])
        self.assertTrue(opt_details["distributed_deferred_forward_vote"])
        self.assertEqual(opt_details["train_micro"], 24)
        self.assertEqual(opt_details["gradient_accumulation"], 6)

    def test_distributed_deferred_vote_aborts_on_nan_before_last_micro_step(self):
        ids, batch, denoms = _make_cohort(144)

        class NanOnMicro0(ToyModel):
            def __init__(self):
                super().__init__()
                self.grad_calls = 0

            def forward(self, inputs):
                logits, value = super().forward(inputs)
                if torch.is_grad_enabled():
                    self.grad_calls += 1
                    if self.grad_calls == 1:
                        value = value * float("nan")
                return logits, value

        owner = _make_owner(NanOnMicro0(), ids, micro=36, super_batch_size=144)
        votes = []
        backwards = []
        orig_backward = owner.model.backward

        def track_backward(loss):
            backwards.append(1)
            return orig_backward(loss)

        owner.model.backward = track_backward
        with patch.dict(
            os.environ,
            ACCERL_FAST_JIT_BOUNDARIES="1",
            ACCERL_JIT_TRAIN_MICRO="36",
            ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE="1",
        ), patch.object(jit_gae_runtime, "_distributed", return_value=True), \
           patch.object(jit_gae_runtime.dist, "get_world_size", return_value=4), \
           patch.object(jit_gae_runtime, "_same_state", return_value=None), \
           patch.object(
               jit_gae_runtime,
               "_sum",
               side_effect=lambda t: (votes.append(int(t.item())) if t.dtype == torch.int32 and t.ndim == 0 else None) or t,
           ):
            with self.assertRaises(RuntimeError):
                run_jit_policy_update(
                    owner,
                    batch[0],
                    batch[1],
                    batch[3],
                    original_denominators=denoms,
                    micro_begin=lambda *a, **k: None,
                    micro_end=lambda *a, **k: None,
                    trim=lambda _: None,
                )
        # Prepare passed (0), boundary caught NaN (1); 3 non-boundary backwards ran, final backward/step aborted.
        self.assertEqual(votes, [0, 1])
        self.assertEqual(len(backwards), 3)
        self.assertEqual(owner.model.global_steps, 0)
        self.assertEqual(owner.advantage_ema.updates, 1)

    @unittest.skipUnless(os.name == "posix" and dist.is_available() and dist.is_gloo_available(), "POSIX CPU Gloo required")
    def test_gloo_distributed_deferred_vote_catches_nan_in_lockstep_without_hang(self):
        with tempfile.TemporaryDirectory() as folder:
            store_uri = (Path(folder) / "gloo_store").as_uri()
            mp.spawn(_run_gloo_nan_rank, args=(store_uri,), nprocs=2, join=True)


class ControlPlaneWiringTests(unittest.TestCase):
    def test_launch_and_runner_and_startup_probe_and_compile_cache(self):
        import launch
        from reference_site.queue_wrapper import training_entry

        # Defaults omit both overrides to preserve backward compatibility.
        default_opts = launch.rollout_options(
            True, 12, True, True, trajectory_jit=True, real_sampling="uniform_blocks"
        )
        self.assertNotIn("jit_train_micro", default_opts)
        self.assertNotIn("distributed_deferred_forward_vote", default_opts)
        self.assertNotIn("--jit-train-micro", launch.rollout_arguments(**default_opts))
        self.assertNotIn("--distributed-deferred-forward-vote", launch.rollout_arguments(**default_opts))

        # Valid overrides round-trip through rollout_options, rollout_arguments, and envs.
        for micro in (24, 36, 48):
            opts = launch.rollout_options(
                True,
                12,
                True,
                False,
                trajectory_jit=True,
                real_sampling="uniform_blocks",
                jit_train_micro=micro,
                distributed_deferred_forward_vote=True,
            )
            self.assertEqual(opts["jit_train_micro"], micro)
            self.assertTrue(opts["distributed_deferred_forward_vote"])
            argv = launch.rollout_arguments(**opts)
            self.assertEqual(argv[argv.index("--jit-train-micro") + 1], str(micro))
            self.assertIn("--distributed-deferred-forward-vote", argv)

            with tempfile.TemporaryDirectory() as tmp:
                env = training_entry.launch_environment(
                    Path(tmp),
                    ENGINE_DIR,
                    {},
                    model_free=True,
                    trajectory_jit=True,
                    batch_autotune=True,
                    no_micro_cache_trim=True,
                    jit_train_micro=micro,
                    distributed_deferred_forward_vote=True,
                )
                self.assertEqual(env["ACCERL_JIT_TRAIN_MICRO"], str(micro))
                self.assertEqual(env["ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE"], "1")

                state = dict(
                    run_id="r1",
                    started_ns=1,
                    model_free=True,
                    trajectory_jit=True,
                    batch_autotune=True,
                    no_micro_cache_trim=True,
                    real_workers=12,
                    jit_train_micro=micro,
                    distributed_deferred_forward_vote=True,
                )
                from test_manual_controller_cpu import env as formal_env
                from training_topology import SPLIT_LAYOUT, ray_init_options

                renv = formal_env(state=state)
                self.assertEqual(renv["ACCERL_JIT_TRAIN_MICRO"], str(micro))
                self.assertEqual(renv["ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE"], "1")
                with patch.dict(os.environ, renv, clear=True):
                    child_env = ray_init_options([], SPLIT_LAYOUT, ("policy",))["runtime_env"]["env_vars"]
                self.assertEqual(child_env["ACCERL_JIT_TRAIN_MICRO"], str(micro))
                self.assertEqual(child_env["ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE"], "1")

        # Invalid combinations are rejected fail-closed.
        with self.assertRaises(ValueError):
            launch.rollout_options(True, 12, True, False, trajectory_jit=False, jit_train_micro=24)
        with self.assertRaises(ValueError):
            launch.rollout_options(True, 12, False, False, trajectory_jit=True, distributed_deferred_forward_vote=True)
        with self.assertRaises(ValueError):
            launch.rollout_options(False, 4, False, False, trajectory_jit=False, jit_train_micro=24)

        # Startup probe rejects either override so pos=162 recipe stays frozen.
        probe_record = dict(spatial_startup_probe.RECIPE)
        spatial_startup_probe.validate_recipe(probe_record)
        with self.assertRaises(ValueError):
            spatial_startup_probe.validate_recipe(dict(probe_record, jit_train_micro=24))
        with self.assertRaises(ValueError):
            spatial_startup_probe.validate_recipe(dict(probe_record, distributed_deferred_forward_vote=True))

        # Shared compile cache isolates distinct micro shapes without changing the default key.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_default = {"ACCERL_MODEL_FREE": "1", "ACCERL_MODEL_FREE_OPT": "1"}
            dir_default_a = trainer_compile._shared_compile_dir(root, env_default, "r")
            dir_default_b = trainer_compile._shared_compile_dir(root, dict(env_default), "r")
            dir_m24 = trainer_compile._shared_compile_dir(root, dict(env_default, ACCERL_JIT_TRAIN_MICRO="24"), "r")
            dir_m36 = trainer_compile._shared_compile_dir(root, dict(env_default, ACCERL_JIT_TRAIN_MICRO="36"), "r")
            self.assertEqual(dir_default_a, dir_default_b)
            self.assertEqual(len({dir_default_a, dir_m24, dir_m36}), 3)

    def test_policy_lr_cosine_decay_math_and_control_plane(self):
        from rl.wm_training_utils import cosine_warmup_lr
        import launch
        from test_manual_controller_cpu import env as formal_env
        from training_topology import SPLIT_LAYOUT, ray_init_options
        from reference_site.queue_wrapper import training_entry

        # Backward-compatible default min_lr_ratio=0.0 decays to 0.0 at total_steps.
        self.assertAlmostEqual(cosine_warmup_lr(20, 2.5e-5, 20, 425), 2.5e-5)
        self.assertAlmostEqual(cosine_warmup_lr(425, 2.5e-5, 20, 425), 0.0)
        # With min_lr_ratio=0.1, decays smoothly to 10% floor and holds past decay_steps.
        self.assertAlmostEqual(cosine_warmup_lr(0, 2.5e-5, 20, 425, min_lr_ratio=0.1), 0.0)
        self.assertAlmostEqual(cosine_warmup_lr(10, 2.5e-5, 20, 425, min_lr_ratio=0.1), 1.25e-5)
        self.assertAlmostEqual(cosine_warmup_lr(20, 2.5e-5, 20, 425, min_lr_ratio=0.1), 2.5e-5)
        mid = cosine_warmup_lr(222, 2.5e-5, 20, 424, min_lr_ratio=0.1)
        self.assertAlmostEqual(mid, 2.5e-5 * 0.55, places=9)
        self.assertAlmostEqual(cosine_warmup_lr(425, 2.5e-5, 20, 425, min_lr_ratio=0.1), 2.5e-6)
        self.assertAlmostEqual(cosine_warmup_lr(600, 2.5e-5, 20, 425, min_lr_ratio=0.1), 2.5e-6)
        with self.assertRaises(ValueError):
            cosine_warmup_lr(10, 2.5e-5, 20, 425, min_lr_ratio=1.2)

        # Control plane wiring & fail-closed validation.
        opts = launch.rollout_options(
            True, 12, True, True, trajectory_jit=True, real_sampling="uniform_blocks",
            policy_lr=2.5e-5, policy_warmup_steps=20,
            policy_lr_decay_steps=425, policy_lr_min_ratio=0.1,
        )
        self.assertEqual(opts["policy_lr_decay_steps"], 425)
        self.assertEqual(opts["policy_lr_min_ratio"], 0.1)
        argv = launch.rollout_arguments(**opts)
        self.assertEqual(argv[argv.index("--policy-lr-decay-steps") + 1], "425")
        self.assertEqual(argv[argv.index("--policy-lr-min-ratio") + 1], "0.1")
        with self.assertRaises(ValueError):
            launch.rollout_options(True, 12, True, False, trajectory_jit=True, policy_lr_min_ratio=0.1)
        with self.assertRaises(ValueError):
            launch.rollout_options(False, 4, False, False, policy_lr_decay_steps=425)
        with self.assertRaises(ValueError):
            spatial_startup_probe.validate_recipe(dict(spatial_startup_probe.RECIPE, policy_lr_decay_steps=425))

        with tempfile.TemporaryDirectory() as tmp:
            env = training_entry.launch_environment(
                Path(tmp), ENGINE_DIR, {}, model_free=True, trajectory_jit=True,
                policy_lr_decay_steps=425, policy_lr_min_ratio=0.1,
            )
            self.assertEqual(env["ACCERL_POLICY_LR_DECAY_STEPS"], "425")
            self.assertEqual(env["ACCERL_POLICY_LR_MIN_RATIO"], "0.1")
            renv = formal_env(state=dict(
                run_id="r_cos", started_ns=1, model_free=True, trajectory_jit=True,
                policy_lr_decay_steps=425, policy_lr_min_ratio=0.1,
            ))
            with patch.dict(os.environ, renv, clear=True):
                child = ray_init_options([], SPLIT_LAYOUT, ("policy",))["runtime_env"]["env_vars"]
            self.assertEqual(child["ACCERL_POLICY_LR_DECAY_STEPS"], "425")
            self.assertEqual(child["ACCERL_POLICY_LR_MIN_RATIO"], "0.1")


if __name__ == "__main__":
    unittest.main()
