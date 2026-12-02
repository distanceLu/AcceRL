"""CPU unit tests for real-EGL FP8-KL causal probe metrics, counterfactual math, and queue spec."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "weaver_run", REPO / "weaver_run" / "engine"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from weaver_run.diagnostics.fp8_kl_metrics import (
    action_mask_from_executed,
    classify_phase,
    compare_distributions,
    compute_segment_gae,
    cross_dim_correlation,
    decode_tokens_to_env_actions,
    select_stratified_panel,
    summarize_paired_report,
)
from weaver_run.diagnostics.fp8_kl_causal import (
    RECIPES,
    _build_unnormalize_fn,
    _micro_token_weights,
    compare_grad_dicts,
)
from weaver_run.diagnostics.fp8_kl_queue import DEFAULT_COUNTERFACTUAL_RECIPES, make_plan
from weaver_run.engine.jit_gae import masked_policy_loss


class FP8KLCausalMetricsTests(unittest.TestCase):
    def test_forward_kl_gradient_sharpens_flat_q_and_flattens_on_divergent_mixture(self):
        # Verify the exact mathematical distinction from the causal hypothesis:
        # 1) Fixed sharp teacher p=(0.99, 0.01), flatter q=(0.5, 0.5):
        #    minimizing D_KL(p || q) MUST lower entropy of q.
        p_logits = torch.tensor([[[[math.log(0.99), math.log(0.01)]]]], dtype=torch.float64)
        q_logits = torch.zeros((1, 1, 1, 2), dtype=torch.float64, requires_grad=True)
        dist_p = torch.distributions.Categorical(logits=p_logits)
        dist_q = torch.distributions.Categorical(logits=q_logits)
        h_before = float(dist_q.entropy().item())
        kl = torch.distributions.kl_divergence(dist_p, dist_q).sum()
        kl.backward()
        # Gradient wrt logits must equal q - p.
        expected_grad = dist_q.probs - dist_p.probs
        self.assertTrue(torch.allclose(q_logits.grad, expected_grad, atol=1e-12))
        with torch.no_grad():
            q_next = q_logits - 0.5 * q_logits.grad
        h_after = float(torch.distributions.Categorical(logits=q_next).entropy().item())
        self.assertLess(h_after, h_before)

        # 2) Divergent teachers p1=(0.99, 0.01), p2=(0.01, 0.99) on the same state,
        #    starting from a sharp q=(0.99, 0.01):
        #    minimizing average forward KL pulls q toward the mixture (0.5, 0.5) -> entropy RISES!
        p1 = torch.distributions.Categorical(logits=torch.tensor([math.log(0.99), math.log(0.01)], dtype=torch.float64))
        p2 = torch.distributions.Categorical(logits=torch.tensor([math.log(0.01), math.log(0.99)], dtype=torch.float64))
        q_mix = torch.tensor([math.log(0.99), math.log(0.01)], dtype=torch.float64, requires_grad=True)
        h_mix_before = float(torch.distributions.Categorical(logits=q_mix).entropy().item())
        loss_mix = 0.5 * (
            torch.distributions.kl_divergence(p1, torch.distributions.Categorical(logits=q_mix))
            + torch.distributions.kl_divergence(p2, torch.distributions.Categorical(logits=q_mix))
        )
        loss_mix.backward()
        with torch.no_grad():
            q_mix_next = q_mix - 0.5 * q_mix.grad
        h_mix_after = float(torch.distributions.Categorical(logits=q_mix_next).entropy().item())
        self.assertGreater(h_mix_after, h_mix_before)

    def test_decoded_robot_action_deltas_and_gripper_flip(self):
        edges = np.linspace(-1.0, 1.0, 257, dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        stats = {
            "q01": [-0.5, -0.5, -0.5, -1.0, -1.0, -1.0, -1.0],
            "q99": [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0],
            "mask": [True, True, True, True, True, True, False],
        }
        unnorm = _build_unnormalize_fn(stats)

        # Build two distributions differing on dim 0 (dx) and dim 6 (gripper sign flip).
        old_logits = np.full((2, 8, 7, 256), -10.0, dtype=np.float64)
        new_logits = np.full((2, 8, 7, 256), -10.0, dtype=np.float64)
        old_logits[:, :, :, 128] = 5.0
        new_logits[:, :, :, 128] = 5.0
        # Flip gripper from token 20 (norm > 0) to token 240 (norm < 0) on sample 0 step 0.
        old_logits[0, 0, 6, :] = -10.0
        old_logits[0, 0, 6, 20] = 6.0
        new_logits[0, 0, 6, :] = -10.0
        new_logits[0, 0, 6, 240] = 6.0
        # Shift dx token on sample 0 step 0 from 128 to 0 (norm ~ +1 -> +0.5m).
        new_logits[0, 0, 0, :] = -10.0
        new_logits[0, 0, 0, 0] = 6.0

        metas = [
            {"task_id": 0, "phase": "early", "success": True, "action_mask": action_mask_from_executed(8)},
            {"task_id": 8, "phase": "contact_late", "success": False, "action_mask": action_mask_from_executed(4)},
        ]
        beh_tokens = np.full((2, 8, 7), 128, dtype=np.int64)
        rep = summarize_paired_report(
            old_logits,
            new_logits,
            metas,
            behavior_tokens=beh_tokens,
            n_action_bins=256,
            bin_centers=centers,
            unnormalize_fn=unnorm,
        )
        s = rep["summary"]
        self.assertEqual(s["valid_action_steps"], 12)
        self.assertAlmostEqual(s["gripper_flip_rate"], 1.0 / 12.0, places=9)
        self.assertGreater(s["pos_l2_max"], 0.45)
        self.assertAlmostEqual(s["rot_l2_mean"], 0.0, places=9)
        self.assertEqual(set(rep["by_task"].keys()), {"0", "8"})
        self.assertEqual(set(rep["by_phase"].keys()), {"early", "contact_late"})
        self.assertEqual(set(rep["by_outcome"].keys()), {"success", "failure"})
        self.assertEqual(len(rep["by_action_dim"]), 7)
        self.assertGreater(rep["by_action_dim"][0]["kl_old_new"], 0.0)
        self.assertGreater(rep["by_action_dim"][6]["kl_old_new"], 0.0)
        self.assertAlmostEqual(rep["by_action_dim"][3]["kl_old_new"], 0.0, places=9)

    def test_stratified_panel_selection_covers_outcomes_phases_and_tasks(self):
        episodes = []
        for tid in range(10):
            for succ in (True, False):
                episodes.append(
                    {
                        "task_id": tid,
                        "success": succ,
                        "chunks": [{"idx": c} for c in range(12)],
                    }
                )
        picks = select_stratified_panel(episodes, target_chunks=64)
        self.assertEqual(len(picks), 64)
        self.assertEqual(len(set(picks)), 64)
        phases = {classify_phase(c, 12) for _, c in picks}
        outcomes = {episodes[e]["success"] for e, _ in picks}
        tasks = {episodes[e]["task_id"] for e, _ in picks}
        self.assertEqual(phases, {"early", "mid", "contact_late"})
        self.assertEqual(outcomes, {True, False})
        self.assertEqual(len(tasks), 10)

    def test_reverse_gae_and_cross_dim_correlation(self):
        adv, ret = compute_segment_gae(
            rewards=[0.0, 0.0, 1.0],
            terminated=[False, False, True],
            truncated=[False, False, False],
            values=[0.2, 0.5, 0.8],
            gamma=0.99,
            gae_lambda=0.95,
        )
        self.assertEqual(adv.shape, (3,))
        self.assertEqual(ret.shape, (3,))
        # Last step terminated with reward 1.0, value 0.8 -> adv=0.2, ret=1.0
        self.assertAlmostEqual(float(adv[2]), 0.2, places=5)
        self.assertAlmostEqual(float(ret[2]), 1.0, places=5)

        # Horizon-truncated failure episode (terminated=False, truncated=True, bootstrap_value=0.0)
        adv_tr, ret_tr = compute_segment_gae(
            rewards=[0.0, 0.0, 0.0],
            terminated=[False, False, False],
            truncated=[False, False, True],
            values=[0.2, 0.5, 0.8],
            gamma=0.99,
            gae_lambda=0.95,
        )
        self.assertEqual(adv_tr.shape, (3,))
        self.assertAlmostEqual(float(adv_tr[2]), -0.8, places=5)
        self.assertAlmostEqual(float(ret_tr[2]), 0.0, places=5)

        corr = cross_dim_correlation([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertAlmostEqual(corr["pearson_r"], 1.0, places=9)
        self.assertAlmostEqual(corr["spearman_rho"], 1.0, places=9)
        flat = cross_dim_correlation([1.0] * 7, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertIsNone(flat["pearson_r"])

    def test_masked_policy_loss_and_queue_plan_contract(self):
        logits = torch.randn(16, 8 * 7, 16, requires_grad=True)
        old_logits = logits.detach().reshape(16, 8, 7, 16).clone()
        values = torch.randn(16, requires_grad=True)
        actions = torch.randint(0, 16, (16, 8, 7))
        adv = torch.randn(16)
        ret = torch.randn(16)
        masks_np = np.ones((16, 8, 7), dtype=bool)
        tw = torch.as_tensor(_micro_token_weights(masks_np, num_micros=4), dtype=torch.float32)
        loss, stats = masked_policy_loss(
            logits, values, actions, old_logits, adv, ret,
            torch.as_tensor(masks_np), tw,
            vf_coef=0.5, ent_coef=0.0, kl_coef=0.1, clip_mode="gipo", clip_eps=0.2,
            actor_enabled=True, action_tokens_checked=True,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(stats[6].item()), 0.0, places=6)

        plan = make_plan(
            "a" * 40,
            Path("/tmp/rt"),
            Path("/tmp/out"),
            "weaver-fp8kl-test",
            reuse_panels_dir="/tmp/panels",
            reuse_replay_dir="/tmp/replay",
        )
        self.assertEqual(plan["panel_chunks"], 64)
        self.assertEqual(plan["replay_recipes"], list(RECIPES.keys()))
        self.assertEqual(plan["counterfactual_recipes"], DEFAULT_COUNTERFACTUAL_RECIPES)
        self.assertIn("bf16_fwd_fp8_bwd", plan["counterfactual_recipes"])
        self.assertIn("fp8_keep_vision_down_proj_no_fast", plan["counterfactual_recipes"])
        self.assertTrue(plan["reuse_panels_dir"].endswith("panels"))
        self.assertTrue(plan["reuse_replay_dir"].endswith("replay"))

    def test_compare_grad_dicts_matches_exact_cosine_and_rel_l2(self):
        ref = {
            "actor": {"p1": torch.tensor([3.0, 0.0]), "p2": torch.tensor([0.0, 4.0])},
            "kl": {"p1": torch.tensor([0.0, 1.0]), "p2": torch.tensor([0.0, 0.0])},
            "critic": {"p1": torch.tensor([0.0, 0.0]), "p2": torch.tensor([2.0, 0.0])},
        }
        cand_same = {k: {n: t.clone() for n, t in v.items()} for k, v in ref.items()}
        res_same = compare_grad_dicts(ref, cand_same)
        for comp in ("actor", "kl", "critic", "full"):
            self.assertAlmostEqual(res_same[comp]["cos_vs_bf16"], 1.0, places=9)
            self.assertAlmostEqual(res_same[comp]["rel_l2_vs_bf16"], 0.0, places=9)
            self.assertAlmostEqual(res_same[comp]["norm_ratio_vs_bf16"], 1.0, places=9)

        cand_neg_kl = {
            "actor": {"p1": torch.tensor([3.0, 0.0]), "p2": torch.tensor([0.0, 4.0])},
            "kl": {"p1": torch.tensor([0.0, -2.0]), "p2": torch.tensor([0.0, 0.0])},
            "critic": {"p1": torch.tensor([0.0, 0.0]), "p2": torch.tensor([2.0, 0.0])},
        }
        res_neg = compare_grad_dicts(ref, cand_neg_kl)
        self.assertAlmostEqual(res_neg["actor"]["cos_vs_bf16"], 1.0, places=9)
        self.assertAlmostEqual(res_neg["kl"]["cos_vs_bf16"], -1.0, places=9)
        self.assertAlmostEqual(res_neg["kl"]["norm_ratio_vs_bf16"], 2.0, places=9)
        self.assertLess(res_neg["full"]["cos_vs_bf16"], 1.0)


if __name__ == "__main__":
    unittest.main()
