import unittest

from weaver_run.diagnostics.model_free_inference_abba import choose_rows, contrast_schedule, drift


class InferenceProbeTests(unittest.TestCase):
    def test_unique_inputs_single_static_shape(self):
        rows = [dict(panel_index=i, prompt_length=l, input_sha256=h) for i,(l,h) in
                enumerate([(10,"x"),(10,"x"),(9,"r"),(10,"y"),(10,"z"),(10,"q"),(9,"s")])]
        self.assertEqual([row["panel_index"] for row in choose_rows(rows)], [0,3,4,5])
        with self.assertRaises(ValueError):
            choose_rows(rows[:4])

    def test_abba_has_balanced_positions(self):
        self.assertEqual(contrast_schedule(2), list("ABBAABBA"))

    def test_drift_reports_token_distribution_changes(self):
        import torch
        a = (torch.tensor([[[3., 1.], [1., 2.]]]), torch.tensor([.2]))
        b = (a[0].flip(-1), a[1])
        self.assertEqual(drift(a,a)["kl_nats_per_token"], 0.)
        self.assertEqual(drift(a,b)["top1_flip_fraction"], 1.)
        self.assertGreater(drift(a,b)["kl_nats_per_token"], 0)
