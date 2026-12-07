"""CPU checks for Task 0 rollouts and paired evaluation receipts."""
import unittest
from types import SimpleNamespace

from weaver_run.engine.task0_distill_runtime import apply_chunk, student_parameters, verify_recipes, verify_pool
from weaver_run.engine.task0_distill_eval import combine_shards


class RuntimeTests(unittest.TestCase):
    def test_historical_p0_has_no_embedded_pool(self):
        pool = {"count": 50, "shape": [50, 92], "sha256": "d6c90cf807e9ed78cab49de59fe56ade565b000e0c1dbd7d85e0b7d8a448204e"}
        verify_pool(pool, None)
        with self.assertRaises(ValueError):
            verify_pool(dict(pool, sha256="other"), None)
        with self.assertRaises(ValueError):
            verify_pool(pool, dict(pool, shape=[50, 91]))

    def test_sampler_stops_on_first_success_or_timeout(self):
        for success in (True, False):
            obs = [0]
            def step(action):
                obs[0] += 1
                return obs[0], float(success), success and obs[0] == 3, not success and obs[0] == 3, {"is_success": success}
            self.assertEqual(apply_chunk(SimpleNamespace(step=step), range(8)), (3, 3, success))
            self.assertEqual(obs[0], 3)

    def test_sampler_yields_incomplete_chunk_without_resetting(self):
        env = SimpleNamespace(step=lambda action: (action, 0, False, False, {}))
        self.assertEqual(apply_chunk(env, range(8)), (7, 8, None))

    def test_teacher_must_be_distinct_and_same_recipe(self):
        args = {"benchmark": "libero_spatial", "num_images_in_input": 2, "use_proprio": False}
        def receipt(sha, args):
            return {"sha256": sha, "metadata": {"args": args, "trainable_names_sha256": "names"}}
        a = receipt("a", args)
        verify_recipes(a, receipt("b", args))
        with self.assertRaises(ValueError):
            verify_recipes(a, a)
        with self.assertRaises(ValueError):
            verify_recipes(a, receipt("b", dict(args, checkpoint2="other")))

    def test_only_actor_parameters_are_updated(self):
        names = ["vla.lora_A", "vla.lm_head.weight", "value_head.0.bias", "attn_pool.0.weight", "proprio_projector.weight"]
        self.assertEqual(student_parameters(names, False), set(names[:2]))

    def test_frozen_vision_matches_only_the_named_backbone(self):
        vision = "vla.base_model.model.vision_backbone.featurizer.lora_A.weight"
        remaining = {"vla.projector.0.weight", "vla.vision_backbone_adapter.weight", "vla.language_model.weight"}
        names = [vision, *remaining, "value_head.0.weight"]
        self.assertEqual(student_parameters(names, False, freeze_student_vision=True), remaining)
        self.assertEqual(student_parameters(names, False), remaining | {vision})
        with self.assertRaisesRegex(ValueError, "vision_backbone"):
            student_parameters(remaining, False, freeze_student_vision=True)

    def test_complete_disjoint_greedy_state_coverage(self):
        def shard(rank):
            return {"weights_sha256": "x", "seed": 41, "rank": rank, "rows": [
                {"initial_state_id": i, "initial_state_hash": str(i), "success": bool(i % 2),
                 "mode": "greedy"} for i in range(rank, 50, 4)]}
        shards = [shard(rank) for rank in range(4)]
        report = combine_shards(shards)
        self.assertEqual((report["successes"], report["episodes"]), (25, 50))
        shards[0]["rows"][0]["initial_state_id"] = 1
        with self.assertRaises(ValueError):
            combine_shards(shards)


if __name__ == "__main__":
    unittest.main()
