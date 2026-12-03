import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "engine")]
import rlinf_task0_native_eval as native


class NativeTask0Tests(unittest.TestCase):
    def test_inherited_device_ordinals_and_uuid_list(self):
        self.assertEqual(native.select_eval_device("0", 0), "0")
        self.assertEqual(native.select_eval_device("GPU-a,GPU-b,GPU-c,GPU-d", 2), "GPU-c")
        for mask, index in (("", 0), ("GPU-a,GPU-a", 0), ("GPU-a", 1), ("0", -1)):
            with self.assertRaises(ValueError):
                native.select_eval_device(mask, index)

    def test_formal_case_order_and_modes(self):
        from periodic_fixed_eval import fixed_plan
        cases = native.reference_cases(["greedy", "stochastic"])
        self.assertEqual([c for c in cases if c["mode"] == "greedy"], fixed_plan()["cases"])
        self.assertEqual(len(cases), 100)
        for greedy, sampled in zip(cases[::2], cases[1::2]):
            for key in ["initial_state_id", "env_seed", "action_seed"]:
                self.assertEqual(greedy[key], sampled[key])

    @unittest.skipUnless(importlib.util.find_spec("rlinf") and importlib.util.find_spec("torch"),
                         "requires the pinned RLinf runtime")
    def test_native_pixels_and_strict_actions(self):
        import numpy as np
        import torch
        from rlinf.envs.sim.libero.libero_env import LiberoEnv
        from test_periodic_fixed_eval_cpu import TinyEnv
        raw = {"agentview_image": np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3),
               "robot0_eef_pos": np.arange(3, dtype=float), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
               "robot0_gripper_qpos": np.array([0.1, 0.2])}
        raw["robot0_eye_in_hand_image"] = raw["agentview_image"] + np.uint8(11)
        obs = native.native_observation(raw)
        rlinf_env = LiberoEnv.__new__(LiberoEnv)
        rlinf_env.is_libero_mem, rlinf_env.task_descriptions = False, ["pick bowl"]
        expected = rlinf_env._wrap_obs([raw])
        for key, array in obs.items():
            result = torch.from_numpy(array).unsqueeze(0)
            self.assertEqual(result.dtype, expected[key].dtype)
            self.assertTrue(torch.equal(result, expected[key]))

        class Env(TinyEnv):
            def reset(self, seed=None):
                _, info = super().reset(seed=seed)
                return obs, info

            def step(self, action):
                _, reward, done, truncated, info = super().step(action)
                return obs, reward, done, truncated, info

        class Policy:
            def predict_action_batch(self, env_obs, do_sample, temperature, top_k, **kwargs):
                assert env_obs["main_images"].shape == (1, 256, 256, 3)
                assert env_obs["task_descriptions"] == ["pick bowl"] and temperature == 1 and top_k == 0
                tokens = torch.randint(100, 200, (1, 8, 7)) if do_sample else torch.full((1, 8, 7), 127)
                return torch.zeros((1, 8, 7)), {"forward_inputs": {"action_tokens": tokens}}

        model = Policy()
        cases = native.reference_cases(["greedy", "stochastic"])
        for case in cases:
            success = bool(case["initial_state_id"] % 2)
            env = Env(success_at=3 if success else None)
            row = native.run_case(env, model, case, time.monotonic() + 10, device="cpu")
            self.assertEqual((row["steps"], row["success"], row["action_chunks"]),
                             (3, True, 1) if success else (220, False, 28))
            self.assertEqual((env.seeds, env.ids), ([case["env_seed"]], [case["initial_state_id"]]))
            self.assertEqual(row["reset_env_steps"], 10)
        samples = [native.run_case(Env(success_at=3), model, cases[1], time.monotonic() + 10, device="cpu")
                   for _ in range(2)]
        self.assertEqual(samples[0]["action_tokens_sha256"], samples[1]["action_tokens_sha256"])
        env = Env(success_at=None, broken_horizon=True)
        with self.assertRaisesRegex(ValueError, "action 220"):
            native.run_case(env, model, cases[0], time.monotonic() + 10, device="cpu")
        self.assertEqual(env.steps, 220)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    unittest.main()
