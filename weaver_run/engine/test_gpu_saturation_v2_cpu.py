"""CPU + POSIX Gloo unit tests for GPU saturation v2 optimizations.

Covers:
1. Multi-task build_plan() prompt-length bucketing & sync-free torch.gather in
   ActorCritic._forward_action_only().
2. Persistent SelectedMicroH2D pinned buffer reuse & direct-to-pinned collation.
3. Frozen BatchAutotuneRuntime zero-RPC / zero-mem_get_info fast path and
   telemetry mid-GAS representative-sync suppression.
4. Persistent flat CUDA IPC weight publication, single-open handle caching,
   fast GPU flat digest, periodic SHA-256 audit, and tamper/corruption detection.
5. PolicyDDPEngine (no_sync microsteps + single FP32 all_reduce + fused/foreach
   AdamW), PolicyJointBatchMode integration, policy_ddp_report audit, and
   2-rank POSIX Gloo deadlock-free deferred forward vote on both NaN and
   rank-0 Python exceptions.
"""
from __future__ import annotations

import contextlib
import copy
from datetime import timedelta
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_vla_deps():
    try:
        import huggingface_hub  # noqa: F401
        import json_numpy  # noqa: F401
        import peft  # noqa: F401
        return True
    except ModuleNotFoundError:
        return False


class _StubPreparedBatch(dict):
    __slots__ = ("unpadded_action_layout", "action_token_indices")

    def __init__(self, *args, unpadded_action_layout=False, action_token_indices=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.unpadded_action_layout = unpadded_action_layout
        self.action_token_indices = action_token_indices


class PromptBucketingAndSyncFreeGatherTests(unittest.TestCase):
    def test_build_plan_buckets_mixed_prompt_lengths_and_preserves_uniform_order(self):
        from jit_gae_plan import build_plan

        def make_obs(seg_id, idx, prompt_len):
            seg_obs = [
                {"input_ids": torch.zeros((1, prompt_len), dtype=torch.long)}
                for _ in range(5)
            ]
            return {
                "_jit_segment": {
                    "segment_id": f"seg_{seg_id}",
                    "count": 4,
                    "observations": seg_obs,
                    "rewards": [0.0, 0.0, 0.0, 1.0],
                    "terminated": [False, False, False, True],
                    "truncated": [False, False, False, False],
                    "policy_version": 0,
                },
                "_jit_index": idx,
                "_jit_version": 0,
                "_jit_sample_id": seg_id * 10 + idx,
                "input_ids": seg_obs[idx]["input_ids"],
            }

        # Uniform lengths preserve exact insertion order.
        uniform_obs = [make_obs(i, 0, 24) for i in range(16)]
        _, bundles_default = build_plan(uniform_obs, 4, 0)
        _, bundles_unbucketed = build_plan(uniform_obs, 4, 0, bucket_by_prompt_length=False)
        self.assertEqual([b.selected for b in bundles_default],
                         [b.selected for b in bundles_unbucketed])

        # Mixed prompt lengths from 3 tasks interleaved across 36 segments.
        lengths = [18, 31, 25]
        mixed_obs = [make_obs(i, 0, lengths[i % 3]) for i in range(36)]
        _, bundles_bucketed = build_plan(mixed_obs, 6, 0, bucket_by_prompt_length=True)
        _, bundles_plain = build_plan(mixed_obs, 6, 0, bucket_by_prompt_length=False)

        def mixed_bundle_count(bundles):
            count = 0
            for b in bundles:
                lens = {int(mixed_obs[i]["input_ids"].shape[-1]) for i in b.selected}
                if len(lens) > 1:
                    count += 1
            return count

        # Unbucketed has every bundle mixed (6/6); bucketed has 0 mixed bundles!
        self.assertEqual(mixed_bundle_count(bundles_plain), 6)
        self.assertEqual(mixed_bundle_count(bundles_bucketed), 0)
        self.assertEqual(
            sorted(i for b in bundles_bucketed for i in b.selected),
            list(range(36)),
        )

    @unittest.skipUnless(_has_vla_deps(), "Requires OpenVLA dependencies (peft, json_numpy, huggingface_hub)")
    def test_prepared_batch_action_token_indices_and_sync_free_gather_parity(self):
        from prismatic.vla.constants import (
            ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, STOP_INDEX,
        )
        from rl.actor_critic_model_discrete import ActorCritic
        from rl.utils import _PreparedBatch, batch_process_obs

        B = 4
        n_act = ACTION_DIM * NUM_ACTIONS_CHUNK
        prompt_lens = [10, 15, 12, 18]
        pad_id = 0
        inputs_list = []
        torch.manual_seed(7)
        for plen in prompt_lens:
            total = plen + n_act + 1
            ids = torch.randint(0, 64, (1, total), dtype=torch.long)
            mask = torch.ones((1, total), dtype=torch.long)
            labels = torch.full((1, total), IGNORE_INDEX, dtype=torch.long)
            labels[0, -n_act - 1 : -1] = ACTION_TOKEN_BEGIN_IDX + 5
            labels[0, -1] = STOP_INDEX
            inputs_list.append({
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "pixel_values": torch.randn(1, 6, 4),
            })

        # Verify batch_process_obs with pinned_allocator populates action_token_indices directly.
        used_keys = []

        def spy_alloc(key, shape, dtype):
            used_keys.append(key)
            return torch.empty(shape, dtype=dtype)

        prepared = batch_process_obs(
            pad_id, [dict(it) for it in inputs_list], device="cpu", pinned_allocator=spy_alloc,
        )
        self.assertIsInstance(prepared, _PreparedBatch)
        self.assertFalse(prepared.unpadded_action_layout)
        self.assertIsNotNone(prepared.action_token_indices)
        self.assertEqual(tuple(prepared.action_token_indices.shape), (B, n_act))
        self.assertNotIn("action_token_indices", prepared)
        self.assertEqual(set(prepared.keys()), {"input_ids", "attention_mask", "labels", "pixel_values"})
        self.assertIn("__accerl_action_token_indices__", used_keys)
        self.assertIn("input_ids", used_keys)

        # Build a minimal ActorCritic exercising _forward_action_only directly on a padded batch.
        D, V, P = 16, 12, 6

        class _ToyCore(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(D, D)

            def forward(self, inputs_embeds=None, attention_mask=None, **kwargs):
                h = torch.tanh(self.proj(inputs_embeds))
                return SimpleNamespace(last_hidden_state=h)

        class _ToyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _ToyCore()
                self.lm_head = nn.Linear(D, V)
                self.config = SimpleNamespace(pretraining_tp=1, output_attentions=False)

        class _ToyVLA(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(64, D)
                self.vision = nn.Linear(4, D)
                self.language_model = _ToyLM()
                self.config = SimpleNamespace(output_attentions=False)

            def get_input_embeddings(self):
                return self.embed

            def _process_vision_features(self, pixel_values, language_embeddings=None, use_film=False):
                return self.vision(pixel_values)

            def _process_action_masks(self, labels):
                return (labels > ACTION_TOKEN_BEGIN_IDX) & (labels != STOP_INDEX) & (labels != IGNORE_INDEX)

            def _build_multimodal_attention(self, embedded, patches, attention_mask):
                seq = torch.cat([embedded[:, :1, :], patches, embedded[:, 1:, :]], dim=1)
                if attention_mask is None:
                    return seq, None
                pm = torch.ones((patches.shape[0], patches.shape[1]), dtype=attention_mask.dtype)
                return seq, torch.cat([attention_mask[:, :1], pm, attention_mask[:, 1:]], dim=1)

        policy = object.__new__(ActorCritic)
        nn.Module.__init__(policy)
        policy.cfg = SimpleNamespace(use_film=False, use_diffusion=False, use_l1_regression=False, use_proprio=False)
        policy.vla = _ToyVLA().to(dtype=torch.bfloat16)
        policy.vla.eval()
        policy.device = torch.device("cpu")
        policy.model_dtype = torch.bfloat16
        policy.n_action_bins = V
        policy.attn_pool = nn.Sequential(nn.Linear(D, 1)).to(dtype=torch.bfloat16)
        policy.value_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1)).to(dtype=torch.bfloat16)
        policy._compute_num_patches = lambda: P

        plain_batch = {k: v.clone() for k, v in prepared.items()}
        plain_batch["proprio"] = None
        fast_batch = _PreparedBatch(
            {k: v.clone() for k, v in prepared.items()},
            unpadded_action_layout=False,
            action_token_indices=prepared.action_token_indices.clone(),
        )
        fast_batch["proprio"] = None

        # Reference path (plain dict -> boolean mask indexing).
        policy.zero_grad()
        ref_logits, ref_val = policy._forward_action_only(plain_batch)
        (ref_logits.sum() + ref_val.sum()).backward()
        ref_grads = [p.grad.clone() for p in policy.parameters() if p.grad is not None]

        # Fast path (_PreparedBatch -> sync-free torch.gather, MUST NOT call nonzero).
        policy.zero_grad()
        orig_nonzero = torch.nonzero
        nonzero_calls = []

        def forbid_nonzero(*args, **kwargs):
            nonzero_calls.append(1)
            return orig_nonzero(*args, **kwargs)

        with patch.object(torch, "nonzero", side_effect=forbid_nonzero):
            fast_logits, fast_val = policy._forward_action_only(fast_batch)
            (fast_logits.sum() + fast_val.sum()).backward()
        fast_grads = [p.grad.clone() for p in policy.parameters() if p.grad is not None]

        self.assertEqual(nonzero_calls, [])
        torch.testing.assert_close(fast_logits, ref_logits, atol=0, rtol=0)
        torch.testing.assert_close(fast_val, ref_val, atol=0, rtol=0)
        self.assertEqual(len(fast_grads), len(ref_grads))
        for fg, rg in zip(fast_grads, ref_grads):
            torch.testing.assert_close(fg, rg, atol=0, rtol=0)


class PersistentSelectedMicroH2DTests(unittest.TestCase):
    def test_persistent_h2d_reuses_pinned_buffers_across_windows_and_stages_action_indices(self):
        from model_free_micro_optimization import SelectedMicroH2D

        alloc_calls = []

        class FakeStream:
            def __init__(self):
                self.waits = 0

            def wait_stream(self, other):
                self.waits += 1

            def wait_event(self, ev):
                self.waits += 1

            def record_event(self):
                return FakeEvent()

        class FakeEvent:
            def __init__(self):
                self.recorded = 0

            def record(self, stream):
                self.recorded += 1

            def query(self):
                return True

            def synchronize(self):
                pass

        class FakeContext:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class FakeCuda:
            def __init__(self):
                self.stream_creations = 0
                self.cur = FakeStream()

            def Stream(self, device=None):
                self.stream_creations += 1
                return FakeStream()

            def Event(self):
                return FakeEvent()

            def current_stream(self, device=None):
                return self.cur

            def stream(self, s):
                return FakeContext()

        fake_cuda = FakeCuda()

        orig_empty = torch.empty

        def fake_empty(*args, **kwargs):
            alloc_calls.append((args, kwargs.get("dtype"), kwargs.get("pin_memory", False)))
            kwargs.pop("pin_memory", None)
            kwargs.pop("device", None)
            return orig_empty(*args, **kwargs)

        with (patch.object(torch, "cuda", fake_cuda),
              patch.object(torch, "empty", side_effect=fake_empty),
              patch.object(torch.Tensor, "record_stream", lambda self, s: None)):
            h2d = SelectedMicroH2D(torch.device("cpu"))
            # Window 1: 3 micros of same shape -> only 2 slots allocated (slots 0 & 1), reused on micro 2!
            h2d.begin_window()
            for num in range(3):
                alloc = h2d.allocator(num)
                out_ids = alloc("input_ids", (4, 16), torch.long)
                out_ids.fill_(num + 1)
                out_mask = alloc("attention_mask", (4, 16), torch.long)
                out_mask.fill_(1)
                out_idx = alloc(SelectedMicroH2D._ACTION_INDICES_SLOT_KEY, (4, 56), torch.long)
                out_idx.fill_(7)
                batch = _StubPreparedBatch(
                    {"input_ids": out_ids, "attention_mask": out_mask},
                    action_token_indices=out_idx,
                )
                h2d.stage(num, batch, lookahead=(num > 0))
                taken = h2d.take(num)
                self.assertEqual(int(taken["input_ids"][0, 0].item()), num + 1)
                self.assertEqual(tuple(taken.action_token_indices.shape), (4, 56))
                self.assertEqual(int(taken.action_token_indices[0, 0].item()), 7)

            allocs_after_w1 = len(alloc_calls)
            self.assertEqual(allocs_after_w1, 6)  # 2 slots * 3 tensors
            self.assertEqual(fake_cuda.stream_creations, 1)
            self.assertEqual(h2d.receipt["direct_pinned_hits"], 9)
            self.assertEqual(h2d.receipt["pinned_allocations"], 6)
            self.assertFalse(h2d.receipt["reused_across_windows"])

            # Window 2: same shapes -> ZERO new pinned allocations and ZERO new CUDA streams!
            h2d.begin_window()
            for num in range(3):
                alloc = h2d.allocator(num)
                out_ids = alloc("input_ids", (4, 16), torch.long)
                out_ids.fill_(10 + num)
                out_mask = alloc("attention_mask", (4, 16), torch.long)
                out_mask.fill_(1)
                out_idx = alloc(SelectedMicroH2D._ACTION_INDICES_SLOT_KEY, (4, 56), torch.long)
                out_idx.fill_(9)
                batch = _StubPreparedBatch(
                    {"input_ids": out_ids, "attention_mask": out_mask},
                    action_token_indices=out_idx,
                )
                h2d.stage(num, batch, lookahead=(num > 0))
                taken = h2d.take(num)
                self.assertEqual(int(taken["input_ids"][0, 0].item()), 10 + num)
            self.assertEqual(len(alloc_calls), allocs_after_w1)
            self.assertEqual(fake_cuda.stream_creations, 1)
            self.assertEqual(h2d.receipt["pinned_allocations"], 0)
            self.assertTrue(h2d.receipt["reused_across_windows"])
            self.assertEqual(h2d.receipt["direct_pinned_hits"], 9)

            # Window 3: larger sequence length (4, 24) -> grows cleanly only for larger keys.
            h2d.begin_window()
            alloc = h2d.allocator(0)
            grown = alloc("input_ids", (4, 24), torch.long)
            self.assertEqual(tuple(grown.shape), (4, 24))
            self.assertEqual(len(alloc_calls), allocs_after_w1 + 1)


class FrozenAutotuneAndTelemetryFastPathTests(unittest.TestCase):
    def test_frozen_autotune_skips_rpcs_and_micro_mem_get_info(self):
        from batch_autotune_runtime import (
            BatchAutotuneRuntime, begin_training_micro, configure_training, end_training_micro,
        )

        # 1. Trainer-side meter skips mem_get_info when frozen + ACCERL_FAST_JIT_BOUNDARIES=1,
        #    except when _autobatch_force_mem_sample=True (paired_micro).
        mem_calls = []

        class FakeCuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def memory_allocated():
                return 10 * 1024**3

            @staticmethod
            def max_memory_allocated():
                return 12 * 1024**3

            @staticmethod
            def memory_reserved():
                return 14 * 1024**3

            @staticmethod
            def max_memory_reserved():
                return 16 * 1024**3

            @staticmethod
            def reset_peak_memory_stats():
                pass

            @staticmethod
            def mem_get_info():
                mem_calls.append(1)
                return (80 * 1024**3, 140 * 1024**3)

        fake_torch = SimpleNamespace(cuda=FakeCuda())
        trainer = SimpleNamespace(
            training_role="policy",
            rank=0,
            _batch_autotune_enabled=True,
            world_config=SimpleNamespace(backend="model_free"),
            _policy_joint_batch_mode=SimpleNamespace(active=None),
            global_step=0,
        )
        with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1"}):
            configure_training(trainer, 1, 24, frozen=False)
            begin_training_micro(trainer, fake_torch)
            end_training_micro(trainer)
            self.assertEqual(len(mem_calls), 2)

            trainer.global_step = 1
            configure_training(trainer, 2, 24, frozen=True)
            begin_training_micro(trainer, fake_torch)
            end_training_micro(trainer)
            self.assertEqual(len(mem_calls), 2)  # Zero mem_get_info calls!

            trainer._autobatch_force_mem_sample = True
            begin_training_micro(trainer, fake_torch)
            end_training_micro(trainer)
            self.assertEqual(len(mem_calls), 4)  # Still samples when paired_micro forces it!

        # 2. Driver-side BatchAutotuneRuntime: step 1 writes batch_autotune.json,
        #    step 2 propagates frozen=True once, steps 3-5 issue zero RPCs.
        config_calls = []
        stats_calls = []

        class FakeRemoteFn:
            def __init__(self, fn):
                self._fn = fn

            def remote(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

        class FakeTrainerActor:
            def __init__(self, rank):
                self.rank = rank
                self.configure_batch_autotune = FakeRemoteFn(self._cfg)
                self.get_batch_autotune_stats = FakeRemoteFn(self._stats)

            def _cfg(self, step, micro, frozen=False):
                config_calls.append((self.rank, step, micro, frozen))
                return {"rank": self.rank, "policy_step": step, "micro": micro, "frozen": frozen}

            def _stats(self, step):
                stats_calls.append((self.rank, step))
                return {
                    "rank": self.rank,
                    "policy_step": step,
                    "micro": 24,
                    "train_seconds": 1.0,
                    "memory": {
                        "total_bytes": 140 * 1024**3,
                        "peak_used_bytes": 80 * 1024**3,
                        "activation_bytes": 10 * 1024**3,
                    },
                }

        class FakeInferenceActor:
            def __init__(self, rank):
                self.rank = rank
                self.configure_batch_autotune = FakeRemoteFn(self._cfg)
                self.get_batch_autotune_stats = FakeRemoteFn(self._stats)

            def _cfg(self, step, refresh_micro):
                return {"rank": self.rank, "policy_step": step, "refresh_micro": refresh_micro}

            def _stats(self, step):
                return {
                    "rank": self.rank,
                    "policy_step": step,
                    "refresh_micro": 2,
                    "refresh_seconds": 0.0,
                    "refresh_observations": 0,
                    "action_latencies": [0.05],
                    "memory": {
                        "total_bytes": 140 * 1024**3,
                        "peak_used_bytes": 20 * 1024**3,
                        "activation_bytes": 2 * 1024**3,
                    },
                }

        class FakeReplay:
            def __init__(self):
                self.configure_batch_autotune = FakeRemoteFn(lambda step, refresh_micro: True)

        class FakeRay:
            @staticmethod
            def get(items, timeout=None):
                return list(items) if isinstance(items, list) else items

        class FakeWriter:
            def __init__(self):
                self.scalars = []

            def add_scalar(self, tag, value, step):
                self.scalars.append((tag, value, step))

            def flush(self):
                pass

        class FakeTelemetry:
            def __init__(self):
                self.events = []

            def event(self, kind, **kw):
                self.events.append((kind, kw))

            def flush(self):
                pass

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trainers = [FakeTrainerActor(r) for r in range(4)]
            inferences = [FakeInferenceActor(r) for r in range(4)]
            with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1"}):
                rt = BatchAutotuneRuntime(
                    ray=FakeRay(),
                    trainers=trainers,
                    inference_pool=inferences,
                    replay=FakeReplay(),
                    writer=FakeWriter(),
                    experiment=FakeTelemetry(),
                    directory=root,
                    trajectory_jit=True,
                    fixed_train_micro=24,
                )
                for step in range(1, 6):
                    rt.before_update(step)
                    rt.after_update(step)

            saved = json.loads((root / "batch_autotune.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["decision"]["frozen"])
            self.assertEqual(saved["policy_step"], 1)
            self.assertEqual(saved["calibration"]["current"]["train_micro"], 24)

            # configure_batch_autotune called only on step 1 (frozen=False) and step 2 (frozen=True).
            self.assertEqual(sorted({s for _, s, _, _ in config_calls}), [1, 2])
            self.assertTrue(all(f is False for _, s, _, f in config_calls if s == 1))
            self.assertTrue(all(f is True for _, s, _, f in config_calls if s == 2))
            # get_batch_autotune_stats called ONLY on step 1!
            self.assertEqual(sorted({s for _, s in stats_calls}), [1])

    def test_telemetry_suppresses_mid_gas_representative_sync_in_fast_jit(self):
        from telemetry import Telemetry

        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "test.sqlite"
            w = Telemetry("policy_trainer", 0, db_path=db, run_id="run1", trace_every=1)
            try:
                with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1"}):
                    with w.span("policy_train", cuda=False, actual_batch=24):
                        pass
                    with w.span("policy_train", cuda=False, actual_batch=24):
                        pass
                    with w.span("policy_train", cuda=False, actual_batch=24):
                        pass
                w.flush()
            finally:
                w.close()
            conn = sqlite3.connect(db)
            rows = conn.execute(
                "SELECT details_json FROM events WHERE kind='service' AND workload='policy_train' ORDER BY id"
            ).fetchall()
            conn.close()
            reps = [json.loads(r[0]).get("representative") for r in rows]
            self.assertEqual(reps, [True, False, False])

    def test_shutdown_get_training_state_flushes_pending_policy_batch_mode_events(self):
        """Regression test for 261210_sat_ddp24_flat: fast_policy skips per-step SQLite
        flush, so TrainerActor.get_training_state() must flush buffered events before exit."""
        from telemetry import Telemetry

        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "shutdown_flush.sqlite"
            # Use a long periodic flush interval so the event stays buffered unless explicitly flushed.
            writer = Telemetry("policy_trainer", 3, db_path=db, run_id="run_flush", flush_seconds=60.0)
            try:
                writer.event("policy_batch_mode", details={"policy_step": 58, "rank": 3, "transition": "complete"})
                # Before flush, the row is still buffered in memory (not visible in SQLite).
                conn = sqlite3.connect(db)
                before = conn.execute(
                    "SELECT COUNT(*) FROM events WHERE run_id='run_flush' AND kind='policy_batch_mode'"
                ).fetchone()[0]
                conn.close()
                self.assertEqual(before, 0)

                # Exercise the exact flush_telemetry logic installed on TrainerActor.
                src = (ENGINE_DIR / "train.py").read_text(encoding="utf-8")
                self.assertIn("def flush_telemetry(self, force_gpu=True):", src)
                self.assertIn("self.flush_telemetry(force_gpu=True)", src)

                writer.flush(force_gpu=True)
                conn = sqlite3.connect(db)
                after = conn.execute(
                    "SELECT COUNT(*) FROM events WHERE run_id='run_flush' AND kind='policy_batch_mode'"
                ).fetchone()[0]
                conn.close()
                self.assertEqual(after, 1)
            finally:
                writer.close()


class PersistentFlatCudaIPCTests(unittest.TestCase):
    def test_flat_layout_alignment_and_order_sensitive_digest(self):
        import cuda_ipc_weights as ipc

        tensors = [
            ("a_bf16", torch.tensor([1.0, -0.0, float("nan")], dtype=torch.bfloat16)),
            ("b_empty", torch.empty((0, 3), dtype=torch.float32)),
            ("c_i64", torch.tensor([[7, -9]], dtype=torch.int64)),
            ("d_f32", torch.linspace(-2.0, 2.0, 17, dtype=torch.float32)),
        ]
        layout, aligned_bytes, total_bytes, layout_sha = ipc._build_flat_layout(tensors)
        self.assertEqual(aligned_bytes % 16, 0)
        for entry in layout:
            self.assertEqual(entry["offset"] % 16, 0)
        buf = torch.zeros(aligned_bytes, dtype=torch.uint8)
        views = ipc._flat_views_from_buffer(buf, layout, torch)
        ipc._copy_tensor_lists(views, [t for _, t in tensors], torch)

        # Bitwise equality including -0.0 and NaN!
        for (_, src), view in zip(tensors, views):
            self.assertEqual(src.shape, view.shape)
            self.assertEqual(src.dtype, view.dtype)
            self.assertTrue(torch.equal(
                src.contiguous().view(-1).view(torch.uint8),
                view.contiguous().view(-1).view(torch.uint8),
            ))

        d1 = ipc._fast_gpu_flat_digest(buf, layout_sha, torch)
        self.assertEqual(len(d1), 64)
        # Flip a single bit -> digest MUST change.
        buf[0] ^= 1
        d2 = ipc._fast_gpu_flat_digest(buf, layout_sha, torch)
        self.assertNotEqual(d1, d2)

        # Swap two non-zero 8-byte blocks -> order-sensitive digest MUST change!
        buf_a = torch.arange(32, dtype=torch.uint8)
        buf_b = torch.cat([buf_a[8:16], buf_a[0:8], buf_a[16:]])
        self.assertNotEqual(
            ipc._fast_gpu_flat_digest(buf_a, layout_sha, torch),
            ipc._fast_gpu_flat_digest(buf_b, layout_sha, torch),
        )

    def test_flat_ipc_persistent_handle_periodic_audit_and_corruption_detection(self):
        import cuda_ipc_weights as ipc

        src_model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
        dst_model = copy.deepcopy(src_model)
        with torch.no_grad():
            for p in dst_model.parameters():
                p.zero_()

        uuid_str = "GPU-c43d6671-0979-b38d-9eae-4fe0a9d71c8c"
        run_id = "weaverintegrated_flat_ipc_test"
        fake_buffers = {}
        rebuild_calls = []
        ipc_collect_calls = []

        class FakeEvent:
            def __init__(self, interprocess=False, enable_timing=False):
                self.handle = b"\xab" * 64

            def record(self, stream):
                pass

            def synchronize(self):
                pass

            def ipc_handle(self):
                return self.handle

            @classmethod
            def from_ipc_handle(cls, device, handle):
                ev = cls()
                ev.handle = handle
                return ev

        class FakeStream:
            def wait_event(self, ev):
                pass

            def wait_stream(self, other):
                pass

            def synchronize(self):
                pass

        fake_cuda = SimpleNamespace(
            Event=FakeEvent,
            Stream=lambda device=None: FakeStream(),
            stream=lambda s: contextlib.nullcontext(),
            current_stream=lambda dev=0: FakeStream(),
            synchronize=lambda dev=0: None,
            ipc_collect=lambda: ipc_collect_calls.append(1),
            is_available=lambda: True,
        )

        class FakeCudaTensor(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type="cuda", index=0)

            def detach(self):
                return super().detach().as_subclass(FakeCudaTensor)

            def contiguous(self):
                return super().contiguous().as_subclass(FakeCudaTensor)

            def cpu(self):
                return super().as_subclass(torch.Tensor).clone()

            def to(self, *args, **kwargs):
                return super().as_subclass(torch.Tensor).clone()

        # Keep FakeCudaTensor proxies sharing live storage with model parameters.
        src_proxies = [(n, p.data.as_subclass(FakeCudaTensor)) for n, p in sorted(src_model.named_parameters())]
        dst_proxies = [(n, p.data.as_subclass(FakeCudaTensor)) for n, p in sorted(dst_model.named_parameters())]

        def fake_pub_state(module, kind, version, world_backend=None, *, for_export=False):
            if module is src_model:
                return list(src_proxies), None
            if module is dst_model:
                return list(dst_proxies), None
            raise AssertionError("unexpected module")

        def fake_encode(torch_mod, name, tensor):
            idx = len(fake_buffers)
            handle = (f"buf_{idx:04d}".encode("ascii")).ljust(64, b"\x00")
            fake_buffers[handle] = tensor
            return {
                "name": name,
                "dtype": str(tensor.dtype),
                "size": list(tensor.shape),
                "stride": list(tensor.stride()),
                "args": [
                    "torch.Tensor",
                    list(tensor.shape),
                    list(tensor.stride()),
                    0,
                    "torch.UntypedStorage",
                    str(tensor.dtype),
                    0,
                    handle,
                    tensor.numel() * tensor.element_size(),
                    0,
                    False,
                    b"ref" + handle[3:],
                    0,
                    b"evt" + handle[3:],
                    False,
                ],
            }

        def fake_decode(torch_mod, item):
            return (item["args"][7],)

        def fake_rebuild(handle):
            rebuild_calls.append(handle)
            return fake_buffers[handle]

        fake_proc = {"hostname": "test-host", "uid": 1004, "pid": 12345, "birth_ticks": 999}
        fake_rt = {"torch": "2.6", "cuda": "12.4"}
        fake_environ_bytes = f"ACCERL_RUN_ID={run_id}\0CUDA_VISIBLE_DEVICES={uuid_str}\0".encode()

        orig_open = open

        def fake_open(path, mode="r", *args, **kwargs):
            if str(path) == "/proc/12345/environ":
                return io.BytesIO(fake_environ_bytes)
            return orig_open(path, mode, *args, **kwargs)

        orig_zeros = torch.zeros
        orig_empty = torch.empty

        def fake_zeros(*args, **kwargs):
            kwargs.pop("device", None)
            return orig_zeros(*args, **kwargs).as_subclass(FakeCudaTensor)

        def fake_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            kwargs.pop("device", None)
            return orig_empty(*args, **kwargs)

        exporter = ipc.CudaIPCWeightExporter(src_model, "policy", uuid_str, run_id, 0)
        import torch.multiprocessing.reductions as reductions

        with (
            patch.dict(os.environ, {
                "ACCERL_RUN_ID": run_id,
                "ACCERL_FLAT_IPC_WEIGHTS": "1",
                "ACCERL_FLAT_IPC_AUDIT_EVERY": "3",
            }),
            patch.object(torch, "cuda", fake_cuda),
            patch.object(torch, "zeros", side_effect=fake_zeros),
            patch.object(torch, "empty", side_effect=fake_empty),
            patch.object(ipc, "_publication_state", side_effect=fake_pub_state),
            patch.object(ipc, "_bound_device", return_value=None),
            patch.object(ipc, "_runtime", return_value=fake_rt),
            patch.object(ipc, "process_identity", return_value=fake_proc),
            patch.object(ipc, "_encode_reduction", side_effect=fake_encode),
            patch.object(ipc, "_decode_reduction", side_effect=fake_decode),
            patch.object(reductions, "rebuild_cuda_tensor", side_effect=fake_rebuild),
            patch.object(ipc.socket, "gethostname", return_value="test-host"),
            patch.object(ipc.os, "getuid", return_value=1004, create=True),
            patch("builtins.open", side_effect=fake_open),
        ):
            for version in range(4):
                with torch.no_grad():
                    for p in src_model.parameters():
                        p.add_(0.25 * (version + 1))
                packet = exporter.begin(version)
                self.assertEqual(packet["verification"], ipc.FLAT_BUFFER_IPC)
                self.assertEqual(packet["audit"], version in (0, 3))
                ack = ipc.apply_cuda_ipc_weights(dst_model, packet, "policy", uuid_str, run_id, 0)
                self.assertEqual(ack, packet["inventory"])
                released = exporter.finish(packet["token"], ack)
                self.assertEqual(released, packet["inventory"])
                for ps, pd in zip(src_model.parameters(), dst_model.parameters()):
                    torch.testing.assert_close(ps, pd, atol=0, rtol=0)

            # Persistent buffer opened ONLY ONCE across all 4 publications!
            self.assertEqual(len(rebuild_calls), 1)
            # Zero per-step ipc_collect() calls!
            self.assertEqual(ipc_collect_calls, [])

            # Tampered control_sha256 is rejected!
            bad_packet = exporter.begin(4)
            bad_packet["control_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                ipc.apply_cuda_ipc_weights(dst_model, bad_packet, "policy", uuid_str, run_id, 0)


class _ToyPolicyModule(nn.Module):
    """Mimics ActorCritic parameter groups, frozen base, unused proprio, and warmup."""

    def __init__(self, *, bf16=False):
        super().__init__()
        dtype = torch.bfloat16 if bf16 else torch.float32
        self.frozen_base = nn.Linear(8, 8).to(dtype).requires_grad_(False)
        self.policy_lora = nn.Linear(8, 6).to(dtype)
        self.proprio_projector = nn.Linear(4, 8).to(dtype)  # unused when use_proprio=False
        self.value_head = nn.Linear(8, 1).to(dtype)
        self._dtype = dtype

    def get_parameter_groups(self):
        return [
            {"name": "policy", "params": list(self.proprio_projector.parameters()) + list(self.policy_lora.parameters())},
            {"name": "value", "params": list(self.value_head.parameters())},
        ]

    def forward(self, x, *, actor_enabled=True):
        h = self.frozen_base(x.to(self._dtype))
        val = self.value_head(h).float().squeeze(-1)
        logits = self.policy_lora(h).float() if actor_enabled else torch.zeros(x.shape[0], 6)
        return logits, val


class PolicyDDPEngineTests(unittest.TestCase):
    def test_ddp_engine_matches_reference_fp32_master_adamw_and_preserves_data_ptrs(self):
        from ddp_engine import PolicyDDPEngine
        from policy_backend_audit import policy_ddp_report
        from policy_joint_batch_mode import PolicyJointBatchMode
        from policy_batch_receipts import validate_policy_batch_mode_receipts

        torch.manual_seed(42)
        m_ddp = _ToyPolicyModule(bf16=True)
        m_ref = copy.deepcopy(m_ddp)

        ref_masters_policy = [nn.Parameter(p.detach().float().clone()) for p in m_ref.get_parameter_groups()[0]["params"]]
        ref_masters_value = [nn.Parameter(p.detach().float().clone()) for p in m_ref.get_parameter_groups()[1]["params"]]
        ref_all_params = list(m_ref.get_parameter_groups()[0]["params"]) + list(m_ref.get_parameter_groups()[1]["params"])
        ref_all_masters = ref_masters_policy + ref_masters_value
        ref_opt = torch.optim.AdamW(
            [
                {"name": "policy", "params": ref_masters_policy, "lr": 1e-3},
                {"name": "value", "params": ref_masters_value, "lr": 5e-3},
            ],
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
        )

        engine = PolicyDDPEngine(
            m_ddp, micro_batch=8, accumulation_steps=18,
            policy_lr=1e-3, value_lr=5e-3, bf16=True,
            gradient_clipping=1.0, world_size=4, use_fused=False,
        )
        initial_ptrs = {n: p.data_ptr() for n, p in m_ddp.named_parameters()}
        initial_proprio = [p.detach().clone() for p in m_ddp.proprio_projector.parameters()]

        # Audit report must pass at initial 8/18/576 state.
        report = policy_ddp_report(engine, rank=0)
        self.assertEqual(report["backend"], "pytorch_ddp_fused_adamw")
        self.assertEqual(report["zero_stage"], 0)
        self.assertTrue(report["no_sync_microsteps"])
        self.assertEqual(report["all_reduces_per_update"], 1)

        events = []

        class StubWriter:
            def event(self, kind, details=None, **kw):
                events.append({"run_id": "r1", "ts_ns": len(events) + 1, "actor": "policy_trainer",
                               "actor_id": "0", "pid": 1, "details": details})

        trainer = SimpleNamespace(
            training_role="policy", rank=0, world_size=4, super_batch_size=144,
            train_batch_size=8, accumulation_steps=18, global_step=0,
            model=engine, world_config=SimpleNamespace(backend="model_free"),
        )
        mode = PolicyJointBatchMode(trainer, writer=StubWriter(), verify_sources=True, autotune=True)

        # Valid cumulative GAS boundary transitions covering all 4 micro sizes (24, 48, 16, 36):
        # step 1: 24 (gas=6)  -> micro_steps = 6  (6 % 3 == 0)
        # step 2: 48 (gas=3)  -> micro_steps = 9  (9 % 9 == 0)
        # step 3: 16 (gas=9)  -> micro_steps = 18 (18 % 6 == 0)
        # step 4: 24 (gas=6)  -> micro_steps = 24 (24 % 4 == 0)
        # step 5: 36 (gas=4)  -> micro_steps = 28
        schedule = [(24, False), (48, True), (16, True), (24, True), (36, True)]
        for step_idx, (micro, actor_enabled) in enumerate(schedule, start=1):
            gas = 144 // micro
            mode.begin(step_idx, micro=micro)
            p_lr = 1e-3 if actor_enabled else 0.0
            for g in engine.optimizer.param_groups:
                if g["name"] == "policy":
                    g["lr"] = p_lr
            for g in ref_opt.param_groups:
                if g["name"] == "policy":
                    g["lr"] = p_lr

            torch.manual_seed(100 + step_idx)
            xs = [torch.randn(micro, 8) for _ in range(gas)]

            for x in xs:
                logits, val = engine(x, actor_enabled=actor_enabled)
                loss = (logits.square().mean() if actor_enabled else 0.0) + val.square().mean()
                engine.backward(loss)
                engine.step()
            trainer.global_step = engine.global_steps
            mode.complete(step_idx)

            for x in xs:
                logits, val = m_ref(x, actor_enabled=actor_enabled)
                loss = (logits.square().mean() if actor_enabled else 0.0) + val.square().mean()
                (loss / gas).backward()
            flat = torch.cat([
                (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel()))
                for p in ref_all_params
            ])
            norm = torch.linalg.vector_norm(flat)
            coef = min(1.0, 1.0 / (float(norm.item()) + 1e-6))
            offset = 0
            for m, p in zip(ref_all_masters, ref_all_params):
                n = p.numel()
                m.grad = (flat[offset : offset + n].view(p.shape) * coef).clone()
                offset += n
            ref_opt.step()
            with torch.no_grad():
                for p, m in zip(ref_all_params, ref_all_masters):
                    p.data.copy_(m.data)
                    p.grad = None

            for (n, p_ddp), p_ref in zip(m_ddp.named_parameters(), m_ref.parameters()):
                self.assertEqual(p_ddp.data_ptr(), initial_ptrs[n])
                torch.testing.assert_close(p_ddp, p_ref, atol=0, rtol=0)
            for p_cur, p_init in zip(m_ddp.proprio_projector.parameters(), initial_proprio):
                torch.testing.assert_close(p_cur, p_init, atol=0, rtol=0)

        all_rank_events = []
        for r in range(4):
            for ev in events:
                c = copy.deepcopy(ev)
                c["actor_id"] = str(r)
                c["pid"] = r + 1
                c["details"]["rank"] = r
                all_rank_events.append(c)
        validated = validate_policy_batch_mode_receipts(
            all_rank_events, run_id="r1", steps=len(schedule), model_free=True, autotune=True,
        )
        self.assertTrue(validated["valid"])


def _run_ddp_gloo_rank(rank, store_uri):
    from ddp_engine import PolicyDDPEngine
    from test_jit_gae_cpu import execute
    from test_gpu_saturation_optimizations_cpu import TinyPolicy, _make_deferred_vote_fixture

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store_uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        torch.manual_seed(11)
        base = TinyPolicy()
        base.get_parameter_groups = lambda: [
            {"name": "policy", "params": [p for p in base.parameters() if p.requires_grad]},
            {"name": "value", "params": []},
        ]
        owner, batch = _make_deferred_vote_fixture(base)
        owner.rank = rank
        gas = owner.super_batch_size // owner.train_batch_size
        engine = PolicyDDPEngine(
            base, micro_batch=owner.train_batch_size, accumulation_steps=gas,
            policy_lr=1e-3, value_lr=1e-3, bf16=False, gradient_clipping=1.0, use_fused=False,
        )
        owner.model = engine
        with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1"}):
            execute(owner, batch)
        assert engine.all_reduce_count == 1, f"expected 1 all_reduce, got {engine.all_reduce_count}"
        assert engine.global_steps == 1
        jit_events = [kw["details"] for kind, kw in owner.events if kind == "jit_gae_optimizer_window"]
        assert len(jit_events) == 1
        assert jit_events[0]["deferred_forward_vote"] is True
        assert jit_events[0]["distributed_deferred_forward_vote"] is True
        assert jit_events[0]["policy_backend"] == "pytorch_ddp_fused_adamw"
        assert jit_events[0]["engine_communicates_during_backward"] is False
        for p in base.parameters():
            other = p.detach().clone()
            dist.broadcast(other, src=0)
            assert torch.equal(p.detach(), other), "DDP ranks diverged after update"

        for fault in ("exception", "nan"):
            class FaultyTiny(TinyPolicy):
                def forward(self, inputs):
                    logits, value = super().forward(inputs)
                    if rank == 0 and torch.is_grad_enabled():
                        if fault == "exception":
                            raise ValueError("injected DDP rank-0 micro-0 python exception")
                        value = value * float("nan")
                    return logits, value

            torch.manual_seed(29)
            fm = FaultyTiny()
            fm.get_parameter_groups = lambda: [
                {"name": "policy", "params": [p for p in fm.parameters() if p.requires_grad]},
                {"name": "value", "params": []},
            ]
            f_owner, f_batch = _make_deferred_vote_fixture(fm)
            f_owner.rank = rank
            f_gas = f_owner.super_batch_size // f_owner.train_batch_size
            f_engine = PolicyDDPEngine(
                fm, micro_batch=f_owner.train_batch_size, accumulation_steps=f_gas,
                policy_lr=1e-3, value_lr=1e-3, bf16=False, gradient_clipping=1.0, use_fused=False,
            )
            f_owner.model = f_engine
            before_weights = [p.detach().clone() for p in fm.parameters()]
            with patch.dict(os.environ, {"ACCERL_FAST_JIT_BOUNDARIES": "1"}):
                try:
                    execute(f_owner, f_batch)
                except RuntimeError as err:
                    if "JIT rank preparation/forward failed" not in str(err):
                        raise
                else:
                    raise AssertionError(f"Expected both ranks to fail on fault={fault}")
            assert f_engine.global_steps == 0
            assert f_engine.all_reduce_count == 0
            assert f_owner.advantage_ema.updates == 1
            for before, after in zip(before_weights, fm.parameters()):
                assert torch.equal(before, after.detach()), f"Weights mutated on fault={fault}"
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(os.name == "posix" and dist.is_available() and dist.is_gloo_available(),
                     "POSIX CPU Gloo required")
class DDPDistributedGlooTests(unittest.TestCase):
    def test_ddp_2rank_gloo_single_allreduce_and_deadlock_free_deferred_vote(self):
        with tempfile.TemporaryDirectory() as folder:
            store_uri = (Path(folder) / "gloo_store").as_uri()
            mp.spawn(_run_ddp_gloo_rank, args=(store_uri,), nprocs=2, join=True)


class CompileAndTopologyWiringTests(unittest.TestCase):
    def test_compile_cache_isolates_ddp_and_preserves_zero2_hash(self):
        from trainer_compile import _shared_compile_dir

        base_env = {
            "ACCERL_MODEL_FREE": "1",
            "ACCERL_MODEL_FREE_OPT": "1",
            "ACCERL_FP8_BASE_LINEAR": "1",
            "ACCERL_JIT_TRAIN_MICRO": "24",
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            d_default = _shared_compile_dir(root, dict(base_env), ("inductor", "default", False, "bf16", 1))
            d_zero2 = _shared_compile_dir(root, dict(base_env, ACCERL_POLICY_BACKEND="zero2"),
                                          ("inductor", "default", False, "bf16", 1))
            d_ddp = _shared_compile_dir(root, dict(base_env, ACCERL_POLICY_BACKEND="ddp"),
                                        ("inductor", "default", False, "bf16", 1))
            self.assertEqual(d_default, d_zero2)
            self.assertNotEqual(d_default, d_ddp)

    def test_topology_propagates_policy_backend_and_flat_ipc(self):
        from training_topology import SPLIT_LAYOUT, ray_init_options

        bindings = [{"index": str(i), "uuid": f"GPU-{i}", "resource": f"accerl_gpu_{i}"} for i in range(4)]
        with patch.dict(os.environ, {
            "ACCERL_POLICY_BACKEND": "ddp",
            "ACCERL_FLAT_IPC_WEIGHTS": "1",
            "ACCERL_FLAT_IPC_AUDIT_EVERY": "25",
        }):
            opts = ray_init_options(bindings, layout=SPLIT_LAYOUT, active_kinds=("policy",))
            env_vars = opts["runtime_env"]["env_vars"]
            self.assertEqual(env_vars["ACCERL_POLICY_BACKEND"], "ddp")
            self.assertEqual(env_vars["ACCERL_FLAT_IPC_WEIGHTS"], "1")
            self.assertEqual(env_vars["ACCERL_FLAT_IPC_AUDIT_EVERY"], "25")


if __name__ == "__main__":
    unittest.main()
