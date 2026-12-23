"""Projection-window safety checks with a nontrivial gradient and caller labels."""
import os
from pathlib import Path
from types import SimpleNamespace as S
from unittest import TestCase,skipUnless
import torch
from . import oft_window as w, seeded_rollout as seeded, variants


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config=S(pretraining_tp=1)
        self.lm_head=torch.nn.Linear(32,64,bias=False).double()

    def forward(self,**kw):
        return S(logits=self.lm_head(kw['inputs_embeds']))


class Tests(TestCase):
    def test_masked_only(self):
        obj=S(action_dim=7,num_action_chunks=8)
        ids=torch.arange(128)[None,:].expand(3,-1)
        mask=torch.zeros_like(ids)
        mask[:,0]=1
        for row,k in enumerate((30,34,39)):mask[row,-k:]=1
        a,b,used=w.shorten(obj,ids,mask,True)
        self.assertTrue(used)
        self.assertEqual(a.shape,(3,40))
        self.assertTrue(torch.equal(ids[mask.bool()],a[b.bool()]))
        self.assertTrue(torch.equal(mask.cumsum(1)[mask.bool()],b.cumsum(1)[b.bool()]))
        self.assertEqual(ids.shape,(3,128))
        mask[0,88]=1
        self.assertIs(w.shorten(obj,ids,mask,True)[0],ids)
        mask[0,88]=0
        obj._weaver_full_reference=True
        self.assertFalse(w.shorten(obj,ids,mask,True)[2])
        del obj._weaver_full_reference
        self.assertFalse(w.shorten(obj,ids,mask,False)[2])

    def test_forward_gradients_and_cleanup(self):
        lang=Decoder()
        inp=torch.randn(3,352,32,dtype=torch.float64,requires_grad=True)
        kw=dict(inputs_embeds=inp,past_key_values=None,labels=None,use_cache=False)
        original=lang(**kw).logits[:,-57:-1]
        expected=torch.autograd.grad(original.square().sum(),(inp,lang.lm_head.weight))
        actual=w.project(lang,True,**kw).logits
        got=torch.autograd.grad(actual.square().sum(),(inp,lang.lm_head.weight))
        torch.testing.assert_close(actual,original,rtol=1e-12,atol=1e-12)
        for x,y in zip(got,expected):torch.testing.assert_close(x,y,rtol=1e-12,atol=1e-12)
        self.assertEqual(len(lang.lm_head._forward_pre_hooks),0)
        self.assertEqual(w.project(lang,False,**kw).logits.shape,(3,352,64))
        with self.assertRaises(ValueError):w.project(lang,True,**dict(kw,labels=inp))
        lang.forward=lambda **kw: (_ for _ in ()).throw(RuntimeError('test'))
        with self.assertRaises(RuntimeError):w.project(lang,True,**kw)
        self.assertEqual(len(lang.lm_head._forward_pre_hooks),0)

    def test_no_implicit_change(self):
        self.assertEqual(variants.protocol(variants.WINDOW),variants.DELAY)
        self.assertIn(variants.WINDOW,variants.BALANCE&variants.LIVE&variants.EXPORT.keys())
        self.assertNotIn(variants.WINDOW,variants.MPS|variants.REPLAYS)
        self.assertNotIn(variants.WINDOW,variants.SERIES)

    @skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires pinned model stack')
    def test_pinned_source(self):
        payload=w.patch((Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded.MODEL).read_bytes()).decode()
        self.assertEqual(payload.count('outputs = _project('),2)
        self.assertEqual(payload.count('if _short else outputs.logits['),2)
        self.assertLess(payload.index('forward_inputs = {'),payload.index('_shorten(self,'))
        self.assertNotIn('outputs = self.language_model(',payload)
