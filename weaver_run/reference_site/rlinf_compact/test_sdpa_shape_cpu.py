"""Masked K/V shape ablation, including backward and accounting invariants."""
from copy import deepcopy
import os
from unittest import TestCase,skipUnless
import torch
from . import sdpa_shape as s,oft_window as w,variants as v


class Attention(TestCase):
    def setUp(self):
        item=deepcopy(w.TALLY)
        self.addCleanup(lambda:(w.TALLY.clear(),w.TALLY.update(item)))
        w.TALLY.clear()

    def test_full_position_values_and_gradients(self):
        torch.manual_seed(107)
        for dtype in (torch.float64,torch.float32):
            ref=[torch.randn(2,3,440,8,dtype=dtype,requires_grad=True)for _ in range(3)]
            mask=torch.zeros(2,1,440,dtype=dtype)
            mask[0,:,257:350]=torch.finfo(dtype).min
            mask[1,:,257:349]=torch.finfo(dtype).min
            compact=torch.cat((mask[:,:,:257],mask[:,:,345:]),dim=-1).unsqueeze(2).expand(-1,-1,352,-1)
            whole=mask.unsqueeze(2).expand(-1,-1,440,-1)
            self.assertTrue(torch.equal(s.restore_mask(compact,2),whole))
            self.assertEqual(s.restore_mask(compact,2).stride(),whole.stride())
            def call(inputs,mask):
                return s.attention(*inputs,attn_mask=mask,dropout_p=0.,is_causal=False)
            stock=s.compact(call(ref,whole))
            alt=call([s.compact(x)for x in ref],compact)
            torch.testing.assert_close(alt,stock,rtol=0,atol=0)
            prior=torch.autograd.grad(stock.square().sum(),ref)
            changed=torch.autograd.grad(alt.square().sum(),ref)
            for base,new in zip(prior,changed):
                torch.testing.assert_close(new,base,rtol=1.e-6,atol=1.e-6)
                self.assertEqual(int(torch.count_nonzero(new[:,:,257:345])),0)
        self.assertEqual(w.TALLY,dict(original_sdpa=2,restored_sdpa=2,restored_rows=4))

    def test_recomputation_and_shadows(self):
        from torch.utils.checkpoint import checkpoint
        q=torch.randn(2,4,352,16,requires_grad=True)
        mask=torch.zeros(2,1,1,352).expand(-1,-1,352,-1)
        def forward(q):
            return s.attention(q,q,q,attn_mask=mask,dropout_p=0.,is_causal=False)
        z=checkpoint(forward,q,use_reentrant=False)
        z.square().sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertGreaterEqual(w.TALLY['restored_sdpa'],1)
        bad=torch.ones(2,1,352,352)
        with self.assertRaises(ValueError):s.restore_mask(bad,2)
        for p,causal in [(0.,True),(.1,False)]:
            with self.assertRaises(ValueError):s.attention(q,q,q,attn_mask=mask,dropout_p=p,is_causal=causal)
        with self.assertRaises(ValueError):s.attention(q,q,q,attn_mask=None,dropout_p=0.,is_causal=False)

    def test_only_approved_variant(self):
        self.assertEqual(v.WINDOWS,{v.WINDOW,v.RESTORE_ATTN,v.DISPLACED_ATTN})
        self.assertEqual(v.RESTORE_MODES,{v.RESTORE_ATTN,v.DISPLACED_ATTN})
        self.assertEqual(v.EXPORT[v.WINDOW],v.EXPORT[v.RESTORE_ATTN])
        self.assertNotIn(v.RESTORE_ATTN,v.MPS|v.PACED)
        self.assertEqual(v.protocol(v.RESTORE_ATTN),v.DELAY)
        with self.assertRaises(ValueError):s.patch(b'wrong release')

    def test_probes_and_strict_coverage(self):
        sample=dict(calls=1007,rows=7112)
        w.validate_count(sample,'worker',1000,7000,7,16,False)
        rebuilt=dict(sample,restored_sdpa=32*1007,restored_rows=32*7112,original_sdpa=512)
        w.validate_count(rebuilt,'worker',1000,7000,7,16,True)
        for row in (dict(sample,calls=1006),dict(sample,rows=7111),dict(sample,fallback_rows=1)):
            with self.assertRaises(ValueError):w.validate_count(row,'worker',1000,7000,7,16,False)
        with self.assertRaises(ValueError):w.validate_count(rebuilt,'worker',1000,7000,7,15,True)
        for active in (32,64):
            log=dict(calls=143,rows=4576,restored_sdpa=143*active,restored_rows=4576*active)
            w.validate_count(log,'actor',143,4576,0,0,True)
        with self.assertRaises(ValueError):w.validate_count(dict(log,restored_sdpa=0),'actor',143,4576,0,0,True)

    @skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires the pinned model')
    def test_pinned(self):
        original=w.HF.read_bytes()
        z=s.patch(original)
        self.assertEqual(z.count(b'attn_output = _weaver_oft_attention('),1)
        self.assertEqual(original,w.HF.read_bytes())
        with self.assertRaises(ValueError):s.patch(z)
