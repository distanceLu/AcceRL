"""Known distributions and paths for fixed-input policy replay."""
import math
import unittest

import torch

from . import probe_metrics as probe


def fixture(steps=5, rows=1):
    # Two uniform groups of 128 bins each. Adding log(3) to one half gives
    # masses 3/4 versus 1/4 there, independent of offsets on all logits.
    return (torch.zeros(steps, rows, 8, 7, 256, dtype=torch.float64),
            torch.zeros(rows, 8, 7, dtype=torch.long),
            torch.ones(rows, 8, dtype=torch.bool))


class ProbeMetrics(unittest.TestCase):
    def test_forward_kl_is_not_sampled_kl_or_reverse_kl(self):
        z, actions, mask = fixture(6)
        z[1:, 0, 3, 5, 128:] = math.log(3.)
        behavior = z[1].clone()
        old = torch.full_like(actions, -math.log(256.), dtype=torch.float64)
        m = probe.summarize(z.requires_grad_(), actions, mask, old, behavior)
        forward = .5 * math.log(4 / 3)
        reverse = .75 * math.log(1.5) + .25 * math.log(.5)
        self.assertAlmostEqual(m['kl_start'][1, 3, 5].item(), forward)
        self.assertAlmostEqual(m['kl_behavior'][0, 3, 5].item(), reverse)
        self.assertAlmostEqual(m['k1_start'][1, 3, 5].item(), math.log(2.))
        # The original sampled logprob remains distinct from the full behavior replay.
        self.assertAlmostEqual(m['k1_behavior'][1, 3, 5].item(), math.log(2.))
        self.assertAlmostEqual(m['kl_behavior'][1, 3, 5].item(), 0.)
        self.assertAlmostEqual(m['k1_prev'][2].sum().item(), 0.)
        self.assertAlmostEqual(m['kl_lag2'][2].sum().item(), forward)
        self.assertAlmostEqual(m['kl_lag4'][4].sum().item(), forward)
        self.assertAlmostEqual(m['kl_lag4'][5].sum().item(), 0.)
        self.assertAlmostEqual(m['kl_prev'].sum().item(), forward)
        self.assertAlmostEqual(m['tv_start'][1].sum().item(), .25)
        self.assertAlmostEqual(m['entropy'][0, 3, 5].item(), math.log(256.))
        self.assertAlmostEqual(m['mean_bin'][1, 3, 5].item(), 159.5)
        self.assertEqual(m['flip_prev'].sum().item(), 1.)
        self.assertAlmostEqual(m['max_p'][1, 3, 5].item(), .75 / 128)
        for value in m.values():
            self.assertEqual(value.shape, (6, 8, 7))
            self.assertEqual(value.dtype, torch.float64)
            self.assertFalse(value.requires_grad)

    def test_centered_reversals_and_overshoot(self):
        z, a, mask = fixture()
        # At one position: +1, -1 back to start, +1, -3 past the prior origin.
        z[:, 0, 2, 0, :128] = torch.tensor([0., 1., 0., 1., -2.])[:, None]
        z += torch.tensor([0., 50., 30., 5., -50.]).view(5, 1, 1, 1, 1)
        m = probe.summarize(z, a, mask)
        for prefix in ('', 'p_'):
            self.assertEqual(m[prefix + 'turn_n'].sum().item(), 3.)
            self.assertEqual(m[prefix + 'reverse'].sum().item(), 3.)
            self.assertAlmostEqual(m[prefix + 'cos_sum'].sum().item(), -3.)
            self.assertEqual(m[prefix + 'overshoot'][:, 2, 0].tolist(), [0., 0., 0., 0., 1.])
            self.assertEqual(m[prefix + 'backtrack'][:, 2, 0].tolist(), [0., 0., 1., 1., 0.])
            self.assertAlmostEqual(m[prefix + 'net_norm'][2].sum().item(), 0.)
        self.assertAlmostEqual(m['step_sq'][1].sum().item(), 64.)
        self.assertAlmostEqual(m['dot'][2].sum().item(), -64.)
        self.assertAlmostEqual(m['two_norm'][4].sum().item(), 16.)
        self.assertAlmostEqual(m['path_norm'][4].sum().item(), 48.)
        self.assertAlmostEqual(m['net_norm'][4].sum().item(), 16.)

    def test_monotone_motion_and_stationary_slots(self):
        z, a, mask = fixture()
        z[:, 0, 0, 0, 128:] = torch.arange(5)[:, None]
        m = probe.summarize(z, a, mask)
        for prefix in ('', 'p_'):
            self.assertEqual(m[prefix + 'turn_n'].sum().item(), 3.)
            self.assertAlmostEqual(m[prefix + 'cos_sum'].sum().item(), 3.)
            self.assertEqual(m[prefix + 'reverse'].sum().item(), 0.)
            self.assertEqual(m[prefix + 'backtrack'].sum().item(), 0.)
            torch.testing.assert_close(m[prefix + 'path_norm'], m[prefix + 'net_norm'])
        self.assertNotIn('kl_behavior', m)
        self.assertNotIn('k1_behavior', m)

    def test_masked_padding_flattening_and_rank_sums(self):
        z, a, mask = fixture(3, 3)
        mask[0, 1:] = False
        mask[2] = False
        z[:, ~mask] = float('nan')
        a[~mask] = -1
        z[1, 0, 0, 4, 0] = 1.
        z[2, 1, 5, 6, 0] = -1.
        a[1, 5, 6] = 255
        old = torch.full_like(a, -math.log(256.), dtype=torch.float64)
        old[~mask] = float('nan')
        m = probe.summarize(z.flatten(2, 3), a.flatten(1), mask, old.flatten(1), z[0].flatten(1, 2))
        partial = [probe.summarize(z[:, i:i+1], a[i:i+1], mask[i:i+1], old[i:i+1], z[0, i:i+1])
                   for i in range(3)]
        self.assertEqual(m['n'][0, :, 4].tolist(), [2., 1., 1., 1., 1., 1., 1., 1.])
        self.assertLess(m['k1_start'][2, 5, 6].item(), 0.)
        for key, value in m.items():
            self.assertEqual(partial[2][key].abs().sum().item(), 0.)
            torch.testing.assert_close(value, sum(p[key] for p in partial))

    def test_rejects_invalid_logits_masks_and_action_buckets(self):
        z, a, mask = fixture()
        for args in [(z[:2], a, mask), (z[..., :255], a, mask), (z, a, mask.long()),
                     (z, a.float(), mask), (z, a + 256, mask), (z, a - 1, mask),
                     (z, a, mask, None, z[:1]), (z, a, mask, a.float() + 1)]:
            with self.assertRaises(ValueError):
                probe.summarize(*args)
        z[1, 0, 0, 0, 255] = float('nan')
        with self.assertRaises(ValueError):
            probe.summarize(z, a, mask)
