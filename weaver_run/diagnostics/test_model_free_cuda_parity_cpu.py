import tempfile
import unittest
from pathlib import Path

import torch

from weaver_run.diagnostics.model_free_cuda_parity import compare, diagnostic_plan


class DiagnosticTests(unittest.TestCase):
    def test_zero_reference_and_nonfinite_do_not_hide_errors(self):
        z = torch.zeros(4)
        self.assertTrue(compare(z, z)["within_tolerance"])
        self.assertFalse(compare(z, torch.ones(4))["within_tolerance"])
        with self.assertRaises(ValueError):
            compare(z, torch.full_like(z, float("nan")))

    def test_reversed_gradient_and_mismatched_inventory_fail(self):
        x = torch.tensor([-1., 1.])
        self.assertLess(compare(x, -x)["cosine"], 0.)
        self.assertFalse(compare(x, -x)["within_tolerance"])
        with self.assertRaises(ValueError):
            compare(x, x.double())

    def test_plan_pins_historical_data_and_time_cap(self):
        with tempfile.TemporaryDirectory() as d:
            plan = diagnostic_plan("sha", Path(d), Path(d)/"out", "job")
            self.assertEqual(plan["queue_seconds"], 600)
            self.assertEqual(plan["panel_indices"], [0, 20, 40, 60])
            self.assertIn("fp8-kl-causal-20261202-a", plan["panel"])
