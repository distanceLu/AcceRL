from pathlib import Path
from types import SimpleNamespace as NS
import os, unittest, torch
from . import live, seeded_rollout


class Requests(unittest.TestCase):
    def test_previous_done_is_sticky(self):
        pending={}
        no=torch.zeros(16,8,dtype=torch.bool)
        past=no.clone()
        past[3,6]=True
        self.assertEqual(live.advance(pending,2,5,0,past),list(range(16)))
        self.assertNotIn(3,live.advance(pending,2,5,1,past))
        self.assertNotIn(3,live.advance(pending,2,5,2,no))
        self.assertEqual(live.advance(pending,3,5,0,None),list(range(16)))
        self.assertEqual(live.advance(pending,2,5,3,~no),[])
        self.assertEqual(live.advance(pending,2,6,0,None),list(range(16)))
        for c,bad in [(1,torch.ones(16)),(1,None),(2,no)]:
            with self.assertRaises(ValueError):live.advance(pending,2,6,c,bad)

    def test_keep_positions_and_sampling_stream(self):
        ids=torch.arange(16)[:,None]
        obs=ids.repeat(1,3)
        logits=torch.randn(16,56,17,generator=torch.Generator().manual_seed(174))
        for which in [[],[12],[3,6,11],list(range(2,16)),list(range(16))]:
            old=logits-1.
            frame=live.Frame(which,(17,0,17,old.clone()))
            thin=frame.select(ids,obs,obs)[0][:,0].tolist() if which else []
            self.assertEqual(thin,which)
            expanded=frame.restore(logits[thin] if thin else None,0,17)
            self.assertTrue(torch.equal(expanded[which],logits[which]))
            dead=sorted(set(range(16))-set(which))
            self.assertTrue(torch.equal(expanded[dead],old[dead]))
            def draw(values):
                torch.manual_seed(401)
                sample=torch.multinomial(values.flatten(0,1).softmax(-1),1,replacement=True)
                return sample.reshape(16,56)[which],torch.random.get_rng_state()
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(draw(logits),draw(expanded))))
            with self.assertRaises(ValueError):frame.restore(logits[thin],0,17)
        with self.assertRaises(ValueError):live.Frame([2,2])
        with self.assertRaises(ValueError):live.Frame([])

    def test_active_only_shadow(self):
        def result():
            tok=torch.zeros((16,8,7),dtype=torch.long)
            return {'forward_inputs':{'action_tokens':tok},'prev_logprobs':tok.float().reshape(16,56)}
        x,y=result(),result()
        y['forward_inputs']['action_tokens'][0]=1
        y['prev_logprobs'][0]=1
        y['forward_inputs']['action_tokens'][5,0,1]=7
        y['prev_logprobs'][5,0]=-.25
        stats=live.compare(x,y,[1,3,5])
        self.assertEqual((stats['tokens'],stats['flips'],stats['max_abs_logp_same']),(168,1,.25))

    def test_pinned_model_patch(self):
        if 'RLINF_UPSTREAM_ROOT' not in os.environ:self.skipTest('original site only')
        p=Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded_rollout.MODEL
        raw=p.read_bytes()
        edited=live.patch(raw)
        self.assertIn(b'_weaver_live.select(',edited)
        self.assertIn(b'_weaver_live.restore(',edited)
        compile(edited,str(p),'exec')
        self.assertEqual(edited.split(b'def default_forward(')[-1],raw.split(b'def default_forward(')[-1])
        with self.assertRaises(ValueError):live.patch(edited)

    def test_no_lookahead(self):
        ends=[0,1,8,9,15,16,17,512]*2
        self.assertEqual(live.expected(ends,0),list(range(16)))
        self.assertEqual(live.expected(ends,1),[0,3,4,5,6,7,8,11,12,13,14,15])
        self.assertEqual(live.expected(ends,63),[0,7,8,15])

    @unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'original site only')
    def test_original_sampler_and_empty_wave(self):
        import ast
        import numpy as np
        from typing import Any
        raw=(Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded_rollout.MODEL).read_bytes()
        def extract(blob):
            method=next(node for node in ast.walk(ast.parse(blob)) if isinstance(node,ast.FunctionDef)
                        and node.name=='predict_action_batch')
            ns=dict(torch=torch,np=np,Any=Any,F=torch.nn.functional,STOP_INDEX=2,
                    compute_logprobs_from_logits=lambda logits,target:
                    logits.log_softmax(-1).gather(-1,target.unsqueeze(-1)).squeeze(-1))
            exec(compile(ast.Module(body=[method],type_ignores=[]),'OFT','exec'),ns)
            return ns['predict_action_batch']
        original,patched=extract(raw),extract(live.patch(raw))
        actual=[]
        def forward(inputs_embeds,**kw):
            actual.append(len(inputs_embeds))
            return NS(hidden_states=[inputs_embeds],logits=inputs_embeds.cos())
        model=NS(unnorm_key='spatial',vocab_size=35,config=NS(n_action_bins=16),bin_centers=np.arange(16),
                 vision_backbone=NS(get_num_patches=lambda:1,get_num_images_in_input=lambda:1),
                 action_dim=7,num_action_chunks=8,language_model=forward,
                 _build_embedding=lambda ids,mask,pix:(pix,mask),
                 _prepare_input_for_action_prediction=lambda ids,mask:(
                     torch.cat([ids,torch.ones(len(ids),56).long(),torch.full((len(ids),1),2)],1),
                     torch.ones(len(ids),59).bool()),_unnormalize_actions=lambda a,k:a)
        cache=None
        for step,idx in enumerate([list(range(16)),[1,8,13],[8],[]]):
            pixels=torch.randn((16,59,40),generator=torch.Generator().manual_seed(503+step))
            kw=dict(input_ids=torch.tensor([1,29871]).repeat(16,1),attention_mask=torch.ones(16,2).bool(),
                    pixel_values=pixels,temperature=1.6,top_k=-1,do_sample=True)
            torch.manual_seed(999+step)
            full_act,full=original(model,**kw)
            pre=torch.random.get_rng_state()
            torch.manual_seed(999+step)
            model._weaver_live_frame=f=live.Frame(idx,cache)
            actual.clear()
            act,out=patched(model,**kw)
            cache=f.cache
            self.assertEqual(actual,[len(idx)] if idx else [])
            self.assertTrue(torch.equal(torch.random.get_rng_state(),pre))
            self.assertTrue(torch.equal(act[idx],full_act[idx]))
            self.assertTrue(torch.equal(out['prev_logprobs'][idx],full['prev_logprobs'][idx]))
            self.assertTrue(torch.equal(out['forward_inputs']['pixel_values'],pixels))
            self.assertTrue(torch.isfinite(out['prev_logprobs']).all())
