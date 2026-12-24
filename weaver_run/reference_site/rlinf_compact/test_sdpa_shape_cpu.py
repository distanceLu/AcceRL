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
        self.assertEqual(v.WINDOWS,{v.WINDOW,v.RESTORE_ATTN,v.DISPLACED_ATTN,v.FULL_SINGLETON})
        self.assertEqual(v.RESTORE_MODES,{v.RESTORE_ATTN,v.DISPLACED_ATTN,v.FULL_SINGLETON})
        self.assertEqual(v.REDIRECT[v.FULL_SINGLETON],v.RESTORE_ATTN)
        self.assertEqual(v.EXPORT[v.FULL_SINGLETON],v.EXPORT[v.DISPLACED_ATTN])
        self.assertNotIn(v.FULL_SINGLETON,v.MPS|v.PACED|v.INTERLEAVE.keys())
        self.assertEqual(v.EXPORT[v.WINDOW],v.EXPORT[v.RESTORE_ATTN])
        self.assertNotIn(v.RESTORE_ATTN,v.MPS|v.PACED)
        self.assertEqual(v.protocol(v.RESTORE_ATTN),v.DELAY)
        with self.assertRaises(ValueError):s.patch(b'wrong release')

    def test_singleton_uses_logical_live_vector_before_compaction(self):
        from types import SimpleNamespace as NS
        model=NS(action_dim=7,num_action_chunks=8)
        ids=torch.arange(128).expand(16,-1)
        mask=torch.zeros_like(ids)
        mask[:,0]=1
        mask[:,-33:]=1
        model._weaver_live_frame=w.live.Frame([9],previous=object())
        # The old experiment must still crop this request.
        self.assertTrue(w.shorten(model,ids,mask,True)[2])
        model._weaver_full_singleton=True
        kept,valid,short=w.shorten(model,ids,mask,True)
        self.assertFalse(short)
        self.assertIs(kept,ids); self.assertIs(valid,mask)
        self.assertEqual(model._weaver_live_frame.select(kept,valid,ids)[0].shape,(1,128))
        for width in (0,2,3,7,15,16):
            model._weaver_live_frame=w.live.Frame(list(range(width)),previous=object())
            self.assertTrue(w.shorten(model,ids,mask,True)[2])
        model._weaver_live_frame=w.live.Frame([5],previous=object())
        model._weaver_full_reference=True
        self.assertFalse(w.shorten(model,ids,mask,True)[2])
        del model._weaver_full_reference
        del model._weaver_live_frame
        # Actor and terminal probes have no live frame and still take the short path.
        self.assertTrue(w.shorten(model,ids,mask,True)[2])
        self.assertEqual(dict(w.TALLY),{'single_full':1})

    def test_full_singleton_counts_original_sdpa_and_probes_separately(self):
        # Four active calls at sizes 1, 2, 1, 16. Add one unkeyed B16
        # terminal probe and one original B16 shadow.
        log=dict(calls=3,rows=34,restored_sdpa=96,restored_rows=1088,
                 original_sdpa=96,single_full=2)
        w.validate_count(log,'worker',4,20,1,1,True,singles=2)
        for key in log:
            bad=dict(log);bad[key]-=1
            with self.assertRaises(ValueError):
                w.validate_count(bad,'worker',4,20,1,1,True,singles=2)
        for role,restored,n in [('worker',False,2),('actor',True,2),('worker',True,0),('worker',True,1)]:
            with self.assertRaises(ValueError):
                w.validate_count(log,role,4,20,1,1,restored,singles=n)
        with self.assertRaises(ValueError):
            w.validate_count(dict(log,fallback_rows=1),'worker',4,20,1,1,True,singles=2)

    def test_cached_lanes_and_keyed_receipt(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        model=NS(action_dim=7,num_action_chunks=8,_weaver_full_singleton=True)
        worker=NS(hf_model=model)
        ids=torch.arange(128).expand(16,-1)
        inputs=torch.zeros_like(ids)
        trace={'seed':401,'step':8}
        lengths=[]
        def invoke():
            frame=model._weaver_live_frame
            seq,mask,_=w.shorten(model,ids,inputs,True)
            scores=None
            if frame.take:
                kept,_,_=frame.select(seq,mask,inputs)
                lengths.append(tuple(kept.shape))
                scores=torch.full((len(kept),56,3),float(len(lengths)))
            return frame.restore(scores,0,3)
        done=torch.ones(16,8,dtype=torch.bool)
        done[9]=False
        with patch(w.live.__package__+'.terminal.eligible',return_value=True):
            rows=[]
            for i,boundary in enumerate((None,done,torch.ones_like(done))):
                result,record=w.live.predict(worker,NS(dones=boundary),trace,0,0,i,invoke)
                rows.append(record)
                self.assertFalse(hasattr(model,'_weaver_live_frame'))
                self.assertTrue((result[0]==1).all())
                self.assertTrue((result[9]==(2 if i else 1)).all())
        self.assertEqual(lengths,[(16,40),(1,128)])
        self.assertEqual([r.get('single_full',False)for r in rows],[False,True,False])

    def test_singleton_evidence_checks_every_logical_request(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        traced=dict(lag_trace={'cycles':[{'updates':[{'micro_batches_per_rank':1}]}]*2})
        with TemporaryDirectory()as d:
            root=Path(d).resolve()
            a=root/'oft_window';a.mkdir()
            b=root/'seeded_rollout';b.mkdir()
            row=dict(unkeyed=1,terminal=dict(requests=2,probes=1,skipped=1),
                     draws=[{'live':dict(physical=n,single_full=n==1)}for n in (16,1,0,2)])
            for r in range(4):
                for step in (8,9):
                    actor=dict(calls=1,rows=32,restored_sdpa=32,restored_rows=1024)
                    worker=dict(calls=3,rows=34,restored_sdpa=96,restored_rows=1088,
                                original_sdpa=32,single_full=1)
                    for name,record in [('actor',actor),('worker',worker)]:
                        (a/f'{name}-{r}-{step}.json').write_text(json.dumps(record))
                file=b/f'rank{r}.jsonl'
                file.write_text((json.dumps(row)+'\n')*2)
            report=w.evidence(root,traced,restored=True,singleton=True)
            self.assertEqual((report['worker_rows'],report['single_full'],report['probe_calls']),(152,8,8))
            self.assertEqual(report['single_action_slice'],[383,439])
            with self.assertRaises(ValueError):w.evidence(root,traced,restored=True)
            row['draws'][1]['live']['single_full']=False
            row['draws'][3]['live']['single_full']=True
            file.write_text((json.dumps(row)+'\n')*2)
            with self.assertRaises(ValueError):w.evidence(root,traced,restored=True,singleton=True)

    @skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires the pinned model')
    def test_singleton_patch_opt_in(self):
        from pathlib import Path
        raw=(Path(os.environ['RLINF_UPSTREAM_ROOT'])/w.seeded_rollout.MODEL).read_bytes()
        before=w.patch(raw)
        after=w.patch(raw,singleton=True)
        self.assertNotIn(b'_weaver_full_singleton',before)
        self.assertTrue(after.startswith(before))
        self.assertEqual(after.count(b'_weaver_full_singleton=True'),1)
        self.assertLess(after.index(b'_shorten(self,'),after.index(b'_weaver_live.select('))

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
