"""Real pinned GRPO function, analytic gate derivative and native batch normalization."""
import ast
import math
import os
from pathlib import Path
import unittest

import torch

from . import variants as v
from .test_compact_cpu import pinned_api


def patched_api(root, sigma=0.5):
    from . import gipo
    ns, _, _ = pinned_api(root)
    raw = (root / gipo.LOSS).read_bytes()
    ast_root = ast.parse(gipo.patch(raw, sigma))
    nodes = [n for n in ast_root.body if isinstance(n, ast.FunctionDef) and
             n.name in ('compute_ppo_actor_loss', 'gipo_weight')]
    assert len(nodes) == 2
    exec(compile(ast.Module(nodes, []), gipo.LOSS, 'exec',
                 flags=__import__('__future__').annotations.compiler_flag), ns)
    return ns


class Scope(unittest.TestCase):
    def test_registered_modes_are_isolated(self):
        self.assertTrue(hasattr(v, 'GIPO'), 'no opt-in GIPO variants')
        for base, mode in [(v.SPAN_REACTIVE, v.GIPO_REACTIVE), (v.SPAN_REACTIVE, v.GIPO_ORIGINAL),
                           (v.SPAN_FRESH, v.GIPO_FRESH),
                           (v.SPAN_SFT_DELAY, v.GIPO_SFT_DELAY)]:
            self.assertNotIn(base, v.GIPO)
            self.assertIn(mode, set(v.GIPO) & v.SPAN)
            self.assertEqual(v.protocol(base), v.protocol(mode))
            self.assertEqual(v.sharding(base), v.sharding(mode))
            self.assertEqual(v.EXPERIMENTS[base], v.EXPERIMENTS[mode])
            self.assertEqual(mode in v.SPAN_DYNAMIC, base in v.SPAN_DYNAMIC)
        self.assertFalse(set(v.GIPO) & v.SPAN_OBSERVED)

    def test_reject_unverified_source(self):
        from . import gipo
        with self.assertRaisesRegex(ValueError, 'unverified'):
            gipo.patch(b'pass', .5)

    def test_metrics_use_live_tokens_and_reject_missing_observations(self):
        from . import gipo
        rows = [dict(valid_actions=n, clip_fraction=0., gipo_gate=gate,
                     gipo_multiplier=gate, ppo_shadow_clip=0.1, gipo_gate_lt_half=0.)
                for n, gate in [(1, 1.), (3, .5)]]
        self.assertEqual(gipo.pool(rows, .5)['gipo_gate'], .625)
        rows[0].pop('gipo_gate')
        with self.assertRaises((KeyError, ValueError)):
            gipo.pool(rows, .5)

    def test_legacy_engine_keeps_sigma_one_and_supports_shared_gate(self):
        from weaver_run.engine.jit_gae import gipo_weight
        x = torch.tensor([-30., -2., 0., 1., 3., 100.], requires_grad=True)
        legacy = (x - .5 * x.detach().clamp_min(math.log(1.e-9)).square()).exp()
        self.assertTrue(torch.equal(gipo_weight(x), legacy))
        self.assertTrue(hasattr(v, 'GIPO_ORIGINAL'), 'missing sigma=1.0 run')
        self.assertEqual(v.GIPO[v.GIPO_ORIGINAL], 1.)
        for sigma in (.5, 1.):
            coef, gate = gipo_weight(x, sigma=sigma, return_gate=True)
            self.assertFalse(gate.requires_grad)
            self.assertTrue(torch.equal(coef, torch.autograd.grad(coef.sum(),x)[0]))
            self.assertAlmostEqual(float(gate[3]), math.exp(-.5/sigma**2), places=6)


@unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'), 'requires pinned RLinf')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = patched_api(Path(os.environ['RLINF_UPSTREAM_ROOT']))

    def test_legacy_libero_gradient_at_sigma_one(self):
        fn = patched_api(Path(os.environ['RLINF_UPSTREAM_ROOT']), 1.)['compute_grpo_actor_loss_fn']
        z = torch.linspace(-5., 4., 112).view(2,8,7).requires_grad_()
        a = torch.tensor([1., -1.])[:,None,None].expand(2,8,1)
        loss, m = fn(logprobs=z, old_logprobs=torch.zeros_like(z), clip_ratio_low=.2,
                     clip_ratio_high=.28, advantages=a, loss_mask=torch.ones_like(a,dtype=torch.bool),
                     loss_mask_ratio=torch.ones_like(a))
        # rl/ds_libero_ppo_discrete.py:1706-1712, where sigma is hard-coded to 1.
        r = z.exp()
        w = torch.exp(-.5 * r.detach().clamp_min(1.e-9).log().square())
        ref = -(r*a*w).mean()
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.autograd.grad(ref,z)[0])
        self.assertAlmostEqual(float(m['actor/gipo_gate']),float(w.mean()),places=6)

    def test_both_signs_give_detached_gaussian_gradient_and_no_hard_clip(self):
        r = torch.tensor([.10, .5, .81, 1., 1.25, 1.4, 2., 15.]).view(1, 8, 1).expand(2, 8, 7)
        adv = torch.tensor([1., -1.])[:, None, None].expand(2, 8, 1)
        old = torch.full_like(r, -6.)
        x = (old + r.log()).requires_grad_()
        mask = torch.ones_like(adv, dtype=torch.bool)
        loss, m = self.api['compute_grpo_actor_loss_fn'](
            logprobs=x, old_logprobs=old, clip_ratio_low=.2, clip_ratio_high=.28,
            advantages=adv, loss_mask=mask, loss_mask_ratio=torch.ones_like(adv))
        gate = torch.exp(-2 * r.log().square())
        want = -adv * gate * r
        torch.testing.assert_close(loss, want.mean())
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0] * r.numel(), want, rtol=2.e-6, atol=2.e-6)
        self.assertEqual(float(m['actor/clip_fraction']), 0.)
        self.assertAlmostEqual(float(m['actor/ppo_shadow_clip']), 5/16, places=6)
        self.assertAlmostEqual(float(m['actor/gipo_gate']), float(gate.mean()), places=6)
        self.assertAlmostEqual(float(m['actor/approx_kl']), float(-r.log().mean()), places=6)

    def test_mask_tail_and_empty_loss_paths(self):
        fn = self.api['compute_grpo_actor_loss_fn']
        g = torch.Generator().manual_seed(401)
        x = torch.randn(32, 8, 7, generator=g)
        x[0, 0, :2] = torch.tensor([-110., 110.])
        mask = torch.rand(32, 8, 1, generator=g) > .4
        mask[0] = True
        weight = .01 + torch.rand(32, 8, 1, generator=g)
        a = torch.randn(32, 8, 1, generator=g)
        x.requires_grad_()
        for fast, empty in [(False, False), (False, True), (True, True)]:
            valid = torch.zeros_like(mask) if empty else mask
            loss, m = fn(logprobs=x, old_logprobs=torch.zeros_like(x), clip_ratio_low=.2,
                         clip_ratio_high=.28, advantages=a, loss_mask=valid, loss_mask_ratio=weight,
                         fast_path_zero_loss_mask=fast)
            t = x.detach().double()
            expect = -a.double()*t.exp()*torch.exp(-2*t.square())*valid/weight/x.numel()
            torch.testing.assert_close(loss.double(), expect.sum(), atol=1.e-6, rtol=1.e-5)
            torch.testing.assert_close(torch.autograd.grad(loss, x)[0].double(), expect, atol=1.e-7, rtol=1.e-5)
            self.assertTrue(all(math.isfinite(float(v)) for v in m.values()))
            if empty:
                self.assertEqual(float(m['actor/gipo_gate']), 0.)
