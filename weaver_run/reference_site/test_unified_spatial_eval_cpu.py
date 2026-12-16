"""CPU unit tests for RLinf-to-ActorCritic weight bridge and unified frozen evaluation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from weaver_run.reference_site.rlinf_weight_bridge import (
    load_rlinf_weights_into_actor_critic,
    merge_rlinf_vla_state_dict,
    slice_lm_head_for_actor_critic,
)
from weaver_run.reference_site import unified_spatial_eval as unified
from weaver_run.reference_site import weaver_spatial_p0_eval as worker
import frozen_policy_eval as frozen


class _TinyVLA(nn.Module):
    def __init__(self, vocab_size=320, action_bins=16, hidden=8):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.lm_head = nn.Linear(hidden, action_bins, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=True)
        self.patch_conv = nn.Conv2d(3, 4, kernel_size=2, stride=2, bias=True)
        self.norm_stats = {"libero_spatial_no_noops": {"action": {"mean": [0.0]}}}
        self.config = type("Cfg", (), {"tie_word_embeddings": True})()


class _FakeActorCritic(nn.Module):
    def __init__(self, vocab_size=320, action_bins=16, hidden=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_action_bins = action_bins
        self.action_vocab_start = vocab_size - action_bins
        self.model_dtype = torch.bfloat16
        self.vla = _TinyVLA(vocab_size=vocab_size, action_bins=action_bins, hidden=hidden).to(torch.bfloat16)


class RLinfWeightBridgeTests(unittest.TestCase):
    def test_merge_peft_linear_and_conv2d_exact(self):
        torch.manual_seed(0)
        r = 4
        alpha = 4  # scale = 1.0 matching RLinf openvla_oft
        base_lm = torch.randn(320, 8, dtype=torch.bfloat16)
        lm_a = torch.randn(r, 8, dtype=torch.bfloat16) * 0.05
        lm_b = torch.randn(320, r, dtype=torch.bfloat16) * 0.05

        base_proj_w = torch.randn(8, 8, dtype=torch.bfloat16)
        base_proj_b = torch.randn(8, dtype=torch.bfloat16)
        proj_a = torch.randn(r, 8, dtype=torch.bfloat16) * 0.05
        proj_b = torch.randn(8, r, dtype=torch.bfloat16) * 0.05

        base_conv_w = torch.randn(4, 3, 2, 2, dtype=torch.bfloat16)
        base_conv_b = torch.randn(4, dtype=torch.bfloat16)
        conv_a = torch.randn(r, 3, 2, 2, dtype=torch.bfloat16) * 0.05
        conv_b = torch.randn(4, r, 1, 1, dtype=torch.bfloat16) * 0.05

        raw_sd = {
            "base_model.model.language_model.lm_head.base_layer.weight": base_lm,
            "base_model.model.language_model.lm_head.lora_A.default.weight": lm_a,
            "base_model.model.language_model.lm_head.lora_B.default.weight": lm_b,
            "base_model.model.proj.base_layer.weight": base_proj_w,
            "base_model.model.proj.base_layer.bias": base_proj_b,
            "base_model.model.proj.lora_A.default.weight": proj_a,
            "base_model.model.proj.lora_B.default.weight": proj_b,
            "base_model.model.patch_conv.base_layer.weight": base_conv_w,
            "base_model.model.patch_conv.base_layer.bias": base_conv_b,
            "base_model.model.patch_conv.lora_A.default.weight": conv_a,
            "base_model.model.patch_conv.lora_B.default.weight": conv_b,
            "base_model.model.value_head.mlp.0.weight": torch.randn(4, 8, dtype=torch.bfloat16),
            "base_model.model.value_head.mlp.0.bias": torch.randn(4, dtype=torch.bfloat16),
        }
        expected_keys = [
            "language_model.lm_head.weight",
            "proj.weight",
            "proj.bias",
            "patch_conv.weight",
            "patch_conv.bias",
        ]
        merged, audit = merge_rlinf_vla_state_dict(
            raw_sd, expected_vla_keys=expected_keys, lora_rank=r, lora_alpha=alpha, target_dtype=torch.bfloat16
        )
        self.assertEqual(audit["format"], "rlinf_peft_lora")
        self.assertEqual(audit["tensor_count"], 5)
        self.assertEqual(audit["merged_lora_layers"], 3)
        self.assertEqual(audit["nonzero_lora_layers"], 3)
        self.assertEqual(audit["dropped_value_head_keys"], ["value_head.mlp.0.bias", "value_head.mlp.0.weight"])

        # Verify Linear forward equivalence with unmerged W x + B (A x)
        x = torch.randn(2, 8, dtype=torch.float32)
        y_merged = nn.functional.linear(x, merged["proj.weight"].float(), merged["proj.bias"].float())
        y_unmerged = nn.functional.linear(x, base_proj_w.float(), base_proj_b.float()) + nn.functional.linear(
            nn.functional.linear(x, proj_a.float()), proj_b.float()
        )
        self.assertLess((y_merged - y_unmerged).abs().max().item(), 2e-2)

        # Verify Conv2d forward equivalence with unmerged conv(base) + conv_b(conv_a(img))
        img = torch.randn(2, 3, 4, 4, dtype=torch.float32)
        c_merged = nn.functional.conv2d(img, merged["patch_conv.weight"].float(), merged["patch_conv.bias"].float(), stride=2)
        c_unmerged = nn.functional.conv2d(img, base_conv_w.float(), base_conv_b.float(), stride=2) + nn.functional.conv2d(
            nn.functional.conv2d(img, conv_a.float(), stride=2), conv_b.float(), stride=1
        )
        self.assertLess((c_merged - c_unmerged).abs().max().item(), 2e-2)

    def test_merge_full_grpo_and_load_into_actor_critic(self):
        torch.manual_seed(7)
        model = _FakeActorCritic(vocab_size=320, action_bins=16, hidden=8)
        raw_grpo = {
            "language_model.lm_head.weight": torch.randn(320, 8, dtype=torch.bfloat16),
            "proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "proj.bias": torch.randn(8, dtype=torch.bfloat16),
            "patch_conv.weight": torch.randn(4, 3, 2, 2, dtype=torch.bfloat16),
            "patch_conv.bias": torch.randn(4, dtype=torch.bfloat16),
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "full_weights.pt"
            torch.save(raw_grpo, ckpt)
            audit = load_rlinf_weights_into_actor_critic(ckpt, model, lora_rank=32, lora_alpha=32)
            self.assertEqual(audit["format"], "rlinf_full_vla")
            self.assertEqual(audit["tensor_count"], 5)
            self.assertTrue(audit["strict"])
            self.assertEqual(audit["lm_head_slice"], [304, 320])
            self.assertTrue(torch.equal(model.vla.language_model.lm_head.weight, raw_grpo["language_model.lm_head.weight"][304:320]))
            self.assertTrue(torch.equal(model.vla.proj.weight, raw_grpo["proj.weight"]))
            self.assertTrue(torch.equal(model.vla.patch_conv.weight, raw_grpo["patch_conv.weight"]))

    def test_rejects_rank_mismatch_and_missing_keys(self):
        raw_sd = {
            "base_model.model.proj.base_layer.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
            "base_model.model.proj.lora_A.default.weight": torch.zeros(16, 8, dtype=torch.bfloat16),
            "base_model.model.proj.lora_B.default.weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        }
        with self.assertRaises(ValueError):
            merge_rlinf_vla_state_dict(raw_sd, expected_vla_keys=["proj.weight"], lora_rank=32, lora_alpha=32)
        with self.assertRaises(ValueError):
            merge_rlinf_vla_state_dict(raw_sd, expected_vla_keys=["proj.weight", "missing.weight"], lora_rank=16, lora_alpha=16)

    def test_lm_head_slice_rejects_short_vocab(self):
        with self.assertRaises(ValueError):
            slice_lm_head_for_actor_critic(
                {"language_model.lm_head.weight": torch.zeros(100, 8)},
                action_vocab_start=304,
                vocab_size=320,
                n_action_bins=16,
            )


class UnifiedEvalSpecTests(unittest.TestCase):
    def test_accerl_four_shards_must_restore_the_same_weights_and_recipe(self):
        arm = dict(name="f41", kind="accerl", experiment="exp", weights="weights.pt",
                   policy_step=425, freeze_vit=True)
        receipt = dict(freeze_vit=True, frozen_vit_tensor_count=422, weights_sha256="a"*64,
                       trainable_names_sha256="b"*64, training_run_id="run", policy_step=425)
        audit = dict(public_model="model", p0_base_parity=None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(unified, "verify_host_binding"), \
                patch.object(unified, "check_only", return_value=audit), \
                patch.object(unified.site, "_run_weaver_public_p0_host") as run:
            for bad in ([], [receipt]*3 + [dict(receipt, weights_sha256="c"*64)],
                        [dict(receipt, frozen_vit_tensor_count=0)]*4,
                        [dict(receipt, policy_step=424)]*4):
                run.return_value = dict(load_audits=bad)
                with self.assertRaisesRegex(ValueError, "shard load receipts"):
                    unified.run_unified_eval(Path(tmp), [arm])

    def test_frozen_milestone_uses_own_experiment_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "exp_freeze"
            folder = exp / "formal_v3" / "training" / "action_milestones" / "480000"
            folder.mkdir(parents=True)
            weights = folder / "latest_weights.pt"
            weights.write_bytes(b"stub")
            (folder / "measurement.json").write_text(json.dumps({"policy_step": 425}))
            record = dict(label=exp.name, root=str(exp), freeze_vit=True, job={"argv": ["--freeze-vit"]})
            (exp / "experiment.json").write_text(json.dumps(record))
            (exp / "training_queue_receipt.json").write_text(json.dumps({"run_id": "freeze_run"}))
            parsed = unified.parse_arms("p0_public_sft,f41=accerl:exp_freeze@480000", experiments_root=root)
            self.assertTrue(parsed[1]["freeze_vit"])
            self.assertTrue(worker.spatial_freeze_vit(weights, training_run_id="freeze_run"))
            with self.assertRaisesRegex(ValueError, "run"):
                worker.spatial_freeze_vit(weights, training_run_id="another")
            for bad in (dict(record, freeze_vit="false"), dict(record, label="another"),
                        dict(record, job={"argv": []})):
                (exp / "experiment.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    worker.spatial_freeze_vit(weights)

    def test_spatial_restore_isolates_freeze_recipe_and_preserves_strict_loading(self):
        class TinyActor(nn.Module):
            def __init__(self, cfg, torch_dtype):
                super().__init__()
                self.vla = nn.Module()
                self.vla.norm_stats = {cfg.unnorm_key: {}}
                self.vla.vision_backbone = nn.Module()
                self.vla.vision_backbone.lora_A = nn.Linear(1, 1, bias=False)
                self.vla.lora_A = nn.Linear(1, 1, bias=False)
                self.vla.lm_head = nn.Linear(1, 1, bias=False)
                self.attn_pool = nn.Linear(1, 1, bias=False)
                self.value_head = nn.Linear(1, 1, bias=False)
                self._frozen_vit_tensor_count = int(os.environ.get("ACCERL_FREEZE_VIT") == "1")
                self.vla.vision_backbone.requires_grad_(not self._frozen_vit_tensor_count)
                self.to(dtype=torch_dtype)

            def cuda(self):
                return self

        modules = {"experiments.robot.libero.libero_utils": SimpleNamespace(GenerateConfig=SimpleNamespace),
                   "prismatic.vla.constants": SimpleNamespace(NUM_ACTIONS_CHUNK=8),
                   "rl.actor_critic_model_discrete": SimpleNamespace(ActorCritic=TinyActor)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.dict(os.environ, ACCERL_FREEZE_VIT="1"):
            args = dict(pretrained_checkpoint=tmp, checkpoint2=None, benchmark="libero_spatial",
                        num_images_in_input=1, use_proprio=False, use_bf16=True)
            for freeze in (False, True, False):
                names = ["vla.lora_A.weight", "vla.lm_head.weight", "attn_pool.weight", "value_head.weight"]
                if not freeze:
                    names.append("vla.vision_backbone.lora_A.weight")
                state = {k: torch.ones(1, 1, dtype=torch.bfloat16) for k in names}
                payload = dict(format=frozen.CHECKPOINT_FORMAT,
                    manifest=dict(format=frozen.CHECKPOINT_FORMAT, weights_only=True,
                                  steps={"policy": 425}, tensor_counts={"policy": len(state)},
                                  metadata=dict(run_id="test", args=args)),
                    models={"policy": dict(state_dict=state, trainable_names=names, full_state=False)})
                with worker.actor_freeze_vit(freeze):
                    model, _, _ = frozen.restore_policy(payload, float("inf"))
                self.assertEqual(model._frozen_vit_tensor_count, int(freeze))
                self.assertTrue(torch.equal(model.vla.lm_head.weight, state["vla.lm_head.weight"]))
                self.assertEqual(os.environ["ACCERL_FREEZE_VIT"], "1")
                with self.assertRaisesRegex(ValueError, "trainable parameter names"), worker.actor_freeze_vit(not freeze):
                    frozen.restore_policy(payload, float("inf"))
                self.assertEqual(os.environ["ACCERL_FREEZE_VIT"], "1")
                state["vla.lm_head.weight"] = torch.ones(2, 1, dtype=torch.bfloat16)
                with self.assertRaisesRegex(ValueError, "tensor signature"), worker.actor_freeze_vit(freeze):
                    frozen.restore_policy(payload, float("inf"))
                self.assertEqual(os.environ["ACCERL_FREEZE_VIT"], "1")

    def test_host_binding_accepts_only_the_four_leased_physical_cards(self):
        uuids = list(unified.site.GPU_UUIDS)
        host = [f"{i}, GPU-other-{i}" for i in range(4)] + [
            f"{i}, {uuid}" for i, uuid in enumerate(uuids, 4)
        ]
        class ReachedWeights(Exception):
            pass

        for lease, inventory, expected in [
            (uuids, host, ReachedWeights),
            (uuids[::-1], host, ValueError),
            (uuids, host[:-1], ValueError),
            (uuids, host[:4] + [f"{i}, {uuid}" for i, uuid in enumerate(uuids[::-1], 4)], ValueError),
        ]:
            with self.subTest(lease=lease, inventory=inventory), tempfile.TemporaryDirectory() as tmp:
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(lease)), \
                        patch("subprocess.check_output", return_value="\n".join(inventory)), \
                        patch.object(unified, "check_only", side_effect=ReachedWeights), \
                        self.assertRaises(expected):
                    unified.run_unified_eval(Path(tmp), [])
                if expected is ReachedWeights:
                    receipt = json.loads((Path(tmp) / "gpu_binding.json").read_text())
                    self.assertEqual(receipt["cuda_visible_devices"], uuids)

    def test_evaluation_profiles_cannot_mix_across_shards_or_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / str(i) for i in range(4)]
            cfg = dict(profile="no_cudnn_sdp", cudnn_sdp=False)
            item = dict(complete=True, rows=[], identity=dict(eval_backend=cfg))
            for path in paths:
                path.write_text(json.dumps(item))
            self.assertEqual(unified.site.merge_eval_shards(paths, unified.MODES)["eval_backend"], cfg)
            for identity in [{}, dict(eval_backend=dict(cfg, cudnn_sdp=True))]:
                paths[-1].write_text(json.dumps(dict(item, identity=identity)))
                with self.assertRaisesRegex(ValueError, "disagree"):
                    unified.site.merge_eval_shards(paths, unified.MODES)
            with self.assertRaisesRegex(ValueError, "full paired"):
                unified.site._run_weaver_public_p0_host(root, suite337=True, task_ids=unified.TASKS,
                    eval_profile="no_cudnn_sdp", replay_probe=("forward", "native", None))

    def test_resolve_arm_spec_and_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Fake AcceRL arm
            m480 = root / "exp_accerl" / "formal_v3" / "training" / "action_milestones" / "480000"
            m480.mkdir(parents=True)
            (m480 / "measurement.json").write_text(json.dumps({"policy_step": 423, "known_action_steps": 480000}))
            (m480 / "latest_weights.pt").write_bytes(b"stub")
            spec_a = unified.resolve_arm_spec("accerl_cos_gate41", "accerl", "exp_accerl", experiments_root=root)
            self.assertEqual(spec_a["policy_step"], 423)
            self.assertFalse(spec_a["freeze_vit"])

            # Fake RLinf arm
            r_exp = root / "exp_rlinf"
            r_exp.mkdir(parents=True)
            fw = r_exp / "full_weights.pt"
            fw.write_bytes(b"stub")
            (r_exp / "training_complete.json").write_text(json.dumps({"global_step": 101, "full_weights": str(fw)}))
            spec_r = unified.resolve_arm_spec("rlinf_ppofix_sched41", "rlinf", "exp_rlinf", experiments_root=root)
            self.assertEqual(spec_r["policy_step"], 101)
            self.assertEqual(spec_r["lora_rank"], 32)
            self.assertEqual(spec_r["lora_alpha"], 32)

            # Repeatability helper
            orig = root / "orig.json"
            rows = [
                {"pair_id": "p0", "mode": "greedy", "success": True, "action_tokens_sha256": "aaa"},
                {"pair_id": "p1", "mode": "greedy", "success": False, "action_tokens_sha256": "bbb"},
            ]
            orig.write_text(json.dumps({"rows": rows}))
            rep = unified._repeatability_vs_original(rows, str(orig), kind="accerl")
            self.assertEqual(rep["exact_greedy_token_matches"], 2)
            self.assertEqual(rep["original_greedy_wins"], 1)
            self.assertEqual(rep["unified_greedy_wins"], 1)

            # Custom inline arm specs with explicit milestone support
            m960 = root / "exp_accerl" / "formal_v3" / "training" / "action_milestones" / "960000"
            m960.mkdir(parents=True)
            (m960 / "measurement.json").write_text(json.dumps({"policy_step": 820, "known_action_steps": 960000}))
            (m960 / "latest_weights.pt").write_bytes(b"stub960")
            parsed = unified.parse_arms(
                "p0_public_sft,a960=accerl:exp_accerl@960000,r480=rlinf:exp_rlinf",
                experiments_root=root,
            )
            self.assertEqual([p["name"] for p in parsed], ["p0_public_sft", "a960", "r480"])
            self.assertEqual(parsed[1]["policy_step"], 820)
            self.assertEqual(parsed[2]["policy_step"], 101)


if __name__ == "__main__":
    unittest.main()
