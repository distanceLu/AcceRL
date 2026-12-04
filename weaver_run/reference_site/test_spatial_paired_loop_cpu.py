import importlib.util
from pathlib import Path
import sys
import time
import unittest


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "engine")]
from rlinf_spatial_eval import reference_cases, run_case


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the evaluator's CPU PyTorch")
class PairedEpisodeTests(unittest.TestCase):
    def test_early_success_timeout_and_state_hash(self):
        import numpy as np
        from test_periodic_fixed_eval_cpu import TinyEnv

        def chunk(model, obs, description, case):
            return np.zeros((8, 7)), np.arange(56)

        case = reference_cases(["greedy"], all_spatial_tasks=True)[0]
        for success_at, steps, chunks in [(37, 37, 5), (None, 220, 28)]:
            with self.subTest(success_at=success_at):
                env = TinyEnv(success_at=success_at)
                row = run_case(env, None, case, time.monotonic() + 120, device="cpu", action_fn=chunk)
                self.assertEqual((row["steps"], row["action_chunks"], row["success"]), (steps, chunks, bool(success_at)))
                self.assertEqual((env.seeds, env.ids), ([case["env_seed"]], [case["initial_state_id"]]))
        with self.assertRaisesRegex(ValueError, "Reset differs"):
            run_case(TinyEnv(success_at=1), None, case, time.monotonic() + 10, device="cpu",
                     action_fn=chunk, expected_state_hash="wrong")


if __name__ == "__main__":
    unittest.main()
