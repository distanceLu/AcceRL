import os
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_compiled_policy_inference_cpu import FakeGraph, TinyPolicy
from compiled_policy_inference import CompiledPolicyInference
from trainer_compile import configure_compile_cache


class WarmupTests(unittest.TestCase):
    def test_real_task_text_camera_and_shape_selection(self):
        from policy_graph_warmup import make_warmup_requests
        seen = []
        def prepare(cfg, processor, obs, label, dtype):
            seen.append((label, sorted(obs), obs["full_image"].shape))
            return dict(input_ids=torch.zeros(1,len(label)), pixel_values=torch.zeros(1,cfg.num_images_in_input,2,2))
        cfg = SimpleNamespace(num_images_in_input=2, use_proprio=False)
        suite = SimpleNamespace(n_tasks=3, get_task=lambda i: SimpleNamespace(language=["aa","bb","xxx"][i]))
        samples = make_warmup_requests(cfg, None, torch.float32, suite, [0,1,2], 224, prepare)
        self.assertEqual(len(samples), 2)
        self.assertEqual([v[0] for v in seen], ["aa","bb","xxx"])
        self.assertEqual(seen[1][1:], (["full_image","wrist_image"],(224,224,3)))
        seen.clear()
        cfg.num_images_in_input=1
        self.assertEqual(len(make_warmup_requests(cfg,None,torch.float32,suite,[1],224,prepare)),1)
        self.assertEqual(seen, [("bb",["full_image"],(224,224,3))])

    def test_synthetic_capture_keeps_first_real_check_and_rng(self):
        model = TinyPolicy().eval()
        model.device = torch.device("cpu")
        model.prepare_inputs_batch = lambda items: items[0]
        events = []
        path = CompiledPolicyInference(model, lambda k, d: events.append((k, d)))
        sample = dict(input_ids=torch.ones(1, 3), attention_mask=torch.ones(1, 3),
                      labels=torch.ones(1, 3), pixel_values=torch.ones(1, 2))
        state = torch.get_rng_state().clone()
        with patch.object(path, "_capture", return_value=FakeGraph(model)) as capture, \
                patch.object(path, "_unsupported", return_value=None), torch.inference_mode():
            ready = path.prewarm([sample, sample], 0)
            self.assertEqual(ready["retained_shapes"], 1)
            self.assertEqual(path.summary()["graph_replays"], 0)
            self.assertEqual(path.summary()["validated_versions"], [])
            path(sample, 0, original=sample)
            path(sample, 0, original=sample)
        self.assertEqual(capture.call_count, 1)
        self.assertEqual(len([e for e, d in events if e == "compiled_policy_validation"]), 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual(path.summary()["graph_replays"], 2)

    def test_rank_independent_cache_is_partitioned_by_hardware_and_recipe(self):
        with tempfile.TemporaryDirectory() as temp, patch("trainer_compile._SITE_CACHE_ROOT", Path(temp)/"unused"/"cache"):
            def cache(rank, device, fp8="0"):
                env=dict(ACCERL_MODEL_FREE="1", ACCERL_MODEL_FREE_OPT="1", ACCERL_FP8_BASE_LINEAR=fp8,
                         ACCERL_EXPERIMENT_ROOT=str(Path(temp)/"run"))
                with patch("trainer_compile._compile_device", return_value=device):
                    return configure_compile_cache(env, rank=rank)
            a=cache(0, "fake_a")
            self.assertTrue(a["shared"])
            self.assertEqual(a["inductor_cache_dir"], cache(3,"fake_a")["inductor_cache_dir"])
            self.assertNotEqual(a["inductor_cache_dir"], cache(0,"fake_b")["inductor_cache_dir"])
            self.assertNotEqual(a["inductor_cache_dir"], cache(0,"fake_a","1")["inductor_cache_dir"])
            if os.name=="posix":
                self.assertEqual(Path(a["inductor_cache_dir"]).parent.stat().st_mode & 0o077, 0)

    def test_stochastic_synthetic_failure_preserves_rng_and_allows_live_retry(self):
        class RandomPolicy(TinyPolicy):
            def forward(self, batch):
                torch.rand(())
                return super().forward(batch)

        model = RandomPolicy().eval()
        model.device = torch.device("cpu")
        model.prepare_inputs_batch = lambda rows: rows[0]
        path = CompiledPolicyInference(model, lambda *args: None)
        sample = {"pixel_values": torch.ones(1, 2)}
        state = torch.get_rng_state().clone()
        with patch.object(path, "_unsupported", return_value=None):
            outcome = path.prewarm([sample], 0)
        self.assertEqual(outcome["retained_shapes"], 0)
        self.assertIsNone(path.retry_at)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_low_headroom_stops_before_allocating_a_batch(self):
        model = TinyPolicy().eval()
        model.device = torch.device("cuda:0")
        path = CompiledPolicyInference(model, lambda *args: None)
        with patch("compiled_policy_inference._headroom", return_value=(5*2**30, 8*2**30)), \
             patch("torch.random.fork_rng", return_value=nullcontext()), \
             patch.object(model, "prepare_inputs_batch", create=True) as prepare:
            self.assertEqual(path.prewarm([{}], 0)["attempted_shapes"], 0)
            prepare.assert_not_called()
