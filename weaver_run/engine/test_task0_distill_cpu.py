import unittest

import torch

from task0_distill import (
    MasterAdam, changed_policy_tensors, combine_inputs, effective_grad_scale, masked_reverse_kl_sum,
)


class DistillationTests(unittest.TestCase):
    def test_cached_rollout_features_require_same_encoder_and_preserve_training_order(self):
        from task0_distill import audit_vision_replay, pack_chunks

        class Student(torch.nn.Module):
            def forward(self, batch, *, vision_features=None):
                x = batch["pixel_values"] + 1 if vision_features is None else vision_features
                return x.repeat(1, 56, 1), None

        chunks = []
        for j in range(3):
            pixels = torch.tensor([[[j, -j]]], dtype=torch.float32)
            chunks.append(({"pixel_values": pixels}, j + 1, None, pixels + 1))
        reports = list(pack_chunks(chunks, 2))
        self.assertEqual([r[1] for r in reports], [[1, 2], [3]])
        for raw, _, features in reports:
            torch.testing.assert_close(features, raw["pixel_values"] + 1, atol=0, rtol=0)
        metrics = audit_vision_replay(Student(), chunks, 2)
        self.assertEqual(metrics["max_abs_logit_diff"], 0)
        self.assertEqual(metrics["native_to_cached_kl"], 0)
        self.assertEqual(metrics["action_token_count"], 3 * 56)
        chunks[1][3].add_(1)
        with self.assertRaisesRegex(RuntimeError, "logits differ"):
            audit_vision_replay(Student(), chunks, 2)

    def test_exact_reverse_direction_terminal_prefix_and_teacher_detach(self):
        student = torch.zeros(1, 56, 2, requires_grad=True)
        teacher = torch.tensor([3., -1.]).repeat(1, 56, 1).requires_grad_()
        numerator, count = masked_reverse_kl_sum(student, teacher, [3])
        p = torch.distributions.Categorical(logits=student.detach()[0, 0])
        q = torch.distributions.Categorical(logits=teacher.detach()[0, 0])
        self.assertEqual(count, 21)
        torch.testing.assert_close(numerator / count, torch.distributions.kl_divergence(p, q))
        numerator.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(student.grad[:, :21].abs().sum() > 0)
        self.assertEqual(student.grad[:, 21:].abs().sum(), 0)

    def test_ddp_token_weighting_when_ranks_have_different_prefixes(self):
        teach = torch.randn(2, 56, 3)
        logits = torch.randn(2, 56, 3, requires_grad=True)
        total, n = masked_reverse_kl_sum(logits, teach, [1, 8])
        pieces = [masked_reverse_kl_sum(logits[i:i+1], teach[i:i+1], [k])[0]
                  for i, k in enumerate((1, 8))]
        world_size = 2
        mean_across_ranks = sum(pieces) * effective_grad_scale(world_size, n) / world_size
        torch.testing.assert_close(torch.autograd.grad(mean_across_ranks, logits)[0],
                                   torch.autograd.grad(total / n, logits)[0])

    def test_invalid_lengths_and_inference_mode_input(self):
        x = torch.zeros(1, 56, 3)
        for n in (0, 9):
            with self.assertRaises(ValueError):
                masked_reverse_kl_sum(x, x, [n])
        with torch.inference_mode():
            item = {"pixel_values": torch.ones(1, 8), "proprio": None}
        batch = combine_inputs([item, item])
        self.assertEqual(batch["pixel_values"].shape, (2, 8))
        self.assertFalse(batch["pixel_values"].is_inference())
        self.assertIsNone(batch["proprio"])

    def test_master_accumulates_sub_bfloat16_updates(self):
        p = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        opt = MasterAdam([p], 0.0005)
        for _ in range(12):
            p.grad = torch.ones_like(p)
            opt.step(1.0)
        self.assertLess(float(p.detach()[0]), 1.)
        self.assertIsNone(p.grad)

    def test_exported_drift_uses_only_trainable_actor(self):
        old = {"head": torch.ones(3), "value": torch.ones(2)}
        new = {"head": old["head"], "value": torch.zeros(2)}
        self.assertEqual(changed_policy_tensors(old, new, ["head"]), 0)
        self.assertEqual(changed_policy_tensors(old, new, ["head", "value"]), 1)

    def test_frozen_checkpoint_audit_compares_exported_bytes(self):
        from task0_distill import verify_frozen_vision
        name = "vla.vision_backbone.featurizer.weight"
        initial = {name: torch.tensor([0.], dtype=torch.bfloat16), "lm_head.weight": torch.zeros(1)}
        final = {name: initial[name].clone(), "lm_head.weight": torch.ones(1)}
        self.assertEqual(verify_frozen_vision(initial, final, {name}), 0)
        final[name].neg_()  # Signed zero compares numerically equal.
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            verify_frozen_vision(initial, final, {name})


if __name__ == "__main__":
    unittest.main()
