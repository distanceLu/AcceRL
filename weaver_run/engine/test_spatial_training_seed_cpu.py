from pathlib import Path
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch import effective_pipeline
from training_topology import SPLIT_LAYOUT, ray_init_options
from initial_state_scheduler import InitialStateScheduler
from frozen_policy_eval import make_plan
import capture_hooks


class SpatialTrainingSeedTests(unittest.TestCase):
    def test_root_seed_reaches_task_order_ray_replay_and_learner_without_changing_eval(self):
        def collect(seed):
            pipeline = effective_pipeline(True, real_workers=12, all_spatial_tasks=True,
                                          spatial_comparison=True, training_seed=seed)
            self.assertEqual(pipeline["initial_state_seed"], seed)
            scheduler = InitialStateScheduler(state_count=500, seed=pipeline["initial_state_seed"])
            leases = [scheduler.acquire(str(i), max_action_steps=220, reset_steps=10) for i in range(4)]
            dummy = [dict(name=n, path=n, metadata={}, sha256="a"*64) for n in ("baseline", "final")]
            with patch.dict(os.environ, {"ACCERL_SPATIAL_TRAINING_SEED": str(seed)}, clear=True):
                workers = ray_init_options([], SPLIT_LAYOUT, active_kinds=("policy",))["runtime_env"]["env_vars"]
            self.assertEqual(workers["ACCERL_SPATIAL_TRAINING_SEED"], str(seed))
            with patch.dict(os.environ, workers, clear=True):
                capture_hooks._seed("trainer", 1)
                initial_weights = torch.rand(4).tolist()
                capture_hooks.seed_training_rng("policy_replay", 0)
                replay = random.sample(range(100), 8)
                capture_hooks.seed_training_rng("trainer", 1)
                learner = torch.rand(4).tolist()
                capture_hooks.seed_training_rng("policy_infer", 1)
                rollout = (np.random.rand(), torch.rand(4).tolist())
                eval_cases = make_plan(dummy, all_spatial_tasks=True)["cases"]
            return ([(row['initial_state_id'],row['env_seed']) for row in leases], replay, learner, rollout,
                    (initial_weights, eval_cases))
        a, repeated, b = collect(1234), collect(1234), collect(1235)
        self.assertEqual(a, repeated)
        self.assertTrue(all(x != y for x,y in zip(a[:-1],b[:-1])))
        self.assertEqual(a[-1],b[-1])
        legacy = effective_pipeline(True, real_workers=12, all_spatial_tasks=True, spatial_comparison=True)
        self.assertEqual(legacy["initial_state_seed"], 20261026)

    def test_train_seed_only_accepts_31bit_integer_in_the_formal_spatial_comparison(self):
        for seed in (True,-1,2**31):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "training.seed|Training seed"):
                effective_pipeline(True, all_spatial_tasks=True, spatial_comparison=True, training_seed=seed)
        with self.assertRaisesRegex(ValueError, "Spatial comparison"):
            effective_pipeline(True, all_spatial_tasks=True, training_seed=1)

    def test_real_replay_constructor_is_seeded_for_training_after_initialization(self):
        class Actor:
            def __init__(self, actor_id):
                self.starting_value = torch.rand(()).item()
                self.telemetry = Mock()
        Actor.__init__ = capture_hooks._init_wrapper(Actor.__init__, "policy_replay")
        def stream(seed):
            with patch.dict(os.environ, {"ACCERL_SPATIAL_TRAINING_SEED": str(seed)}, clear=True), patch.object(
                    capture_hooks, "_placement", side_effect=lambda *_: random.random()):
                replay = Actor(3)
                return replay.starting_value, random.sample(range(40), 5)
        value, first = stream(42)
        self.assertEqual((value, first), stream(42))
        other_value, second = stream(43)
        self.assertEqual(value, other_value)
        self.assertNotEqual(first, second)

    def test_formal_training_environment_propagates_only_the_recorded_root(self):
        from test_manual_controller_cpu import load
        safe = SimpleNamespace(cpu_helper_environment=load("gpu47_safety.py", "cpu_helper_environment", {"os": os}))
        formal_environment = load("runner.py", "formal_environment",
                                  {"os": os, "Path": Path, "ROOT": Path("/repo"), "safe": safe,
                                   "cost_scheduler_environment_configuration": lambda *_: {}})
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            state = dict(run_id="cpu", started_ns=1, model_free=True, experiment_root=temp,
                         spatial_comparison=True, training_seed=43)
            pre = dict(cards=[], mps_pipe="/tmp/unused", mps_log="/tmp/unused")
            with patch("spatial_action_comparison.engine_overlay", return_value=folder), patch.dict(
                    os.environ, {"ACCERL_SPATIAL_TRAINING_SEED":"99"}, clear=True):
                self.assertEqual(formal_environment(state, folder, pre)["ACCERL_SPATIAL_TRAINING_SEED"], "43")
                del state["training_seed"]
                self.assertNotIn("ACCERL_SPATIAL_TRAINING_SEED", formal_environment(state, folder, pre))
