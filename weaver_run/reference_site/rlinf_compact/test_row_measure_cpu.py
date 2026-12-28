"""Per-row audit, tested with the pinned RLinf loss and mask preprocessing."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import row_measure as obs, variants as v


def install_pinned_probe(root,modified):
    patched=obs.patch((root/obs.LOSS).read_bytes())
    assert b'_weaver_row_sink' not in (root/obs.LOSS).read_bytes()
    tree=ast.parse(patched,obs.LOSS)
    code=[n for n in tree.body if (isinstance(n,ast.FunctionDef)and n.name=='compute_ppo_actor_loss')
          or (isinstance(n,ast.ImportFrom)and n.module=='contextvars')
          or (isinstance(n,ast.Assign)and getattr(n.targets[0],'id',None)=='_weaver_row_sink')]
    assert len(code)==3
    exec(compile(ast.Module(code,[]),obs.LOSS,'exec',flags=__import__('__future__').annotations.compiler_flag),modified)
    alg=ModuleType('rlinf.algorithms')
    alg.losses=ModuleType('rlinf.algorithms.losses')
    vars(alg.losses).update(modified)
    return alg


class RowObservation(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(v.SPAN_OBSERVED,{v.SPAN_ADAPTIVE_ROWS,v.SPAN_REACTIVE_ROWS})
        self.assertEqual(v.ADAPTIVE_SPANS,{v.SPAN_ADAPTIVE,v.SPAN_ADAPTIVE_ROWS})
        for base,measured in ((v.SPAN_REACTIVE,v.SPAN_REACTIVE_ROWS),(v.SPAN_ADAPTIVE,v.SPAN_ADAPTIVE_ROWS)):
            self.assertNotIn(base,v.SPAN_OBSERVED)
            self.assertEqual(v.EXPERIMENTS[base],v.EXPERIMENTS[measured])
            self.assertEqual(v.protocol(base),v.protocol(measured))
            self.assertEqual(v.sharding(base),v.sharding(measured))
            self.assertEqual(v.SHARE[base],v.SHARE[measured])
        with self.assertRaisesRegex(ValueError,'unverified'):obs.patch(b'other')

    def test_row_totals_and_missing_capture(self):
        mask=np.zeros((32,8),dtype=bool)
        empty=dict(valid_actions=0,clip_fraction=0.,approx_kl=0.)
        self.assertEqual(sum(obs.summarize([],mask,empty)['actions']),0)
        mask[:3,:5]=True
        clip=torch.ones((32,8,7),dtype=torch.bool)
        clip[1:]=False
        lr=torch.ones(32,8,7)
        lr[2]*=-1.
        active=torch.tensor(mask).unsqueeze(2).expand_as(lr)
        m=dict(valid_actions=15,clip_fraction=1./3,approx_kl=-1./3)
        with self.assertRaisesRegex(ValueError,'missing'):obs.summarize([],mask,m)
        with self.assertRaisesRegex(ValueError,'duplicate'):obs.summarize([None,None],mask,m)
        with self.assertRaisesRegex(ValueError,'dtype'):obs.summarize([(clip,~active,lr)],mask,m)
        r=obs.summarize([(clip,active,lr)],mask,m)
        self.assertEqual(r['clipped'],[35]+[0]*31)
        self.assertEqual(r['negative_log_ratio'][:4],[-35.,-35.,35.,0.])
        self.assertEqual(r['absolute_log_ratio'][:4],[35.,35.,35.,0.])
        with self.assertRaisesRegex(ValueError,'clip count'):
            obs.validate(r,dict(m,clip_fraction=0.))
        with self.assertRaisesRegex(ValueError,'log ratio'):
            obs.validate(r,dict(m,approx_kl=0.))
        r['absolute_log_ratio'][-1]=1.
        with self.assertRaisesRegex(ValueError,'padding'):obs.validate(r,m)

    def test_replay_rejects_partial_or_extra_rows(self):
        trace=dict(valid=True,log_sha256={},cycles=[dict(step=8,updates=[
            dict(valid_tokens=112,micro_batches_per_rank=1,clip_fraction=.5) for _ in range(4)])])
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp).resolve()
            (root/'lag').mkdir()
            def write(rank,bad=None):
                series=[]
                for u in range(4):
                    micro=dict(valid_actions=4,clip_fraction=.5,approx_kl=0.)
                    if (u in obs.UPDATES)^(u==bad):
                        micro['rows']=dict(actions=[4]+[0]*31,clipped=[14]+[0]*31,
                             negative_log_ratio=[0.]*32,absolute_log_ratio=[0.]*32,read_ns=1)
                    series.append(dict(event='update',step=8,index=u,micro=[micro]))
                p=root/f'lag/actor{rank}.jsonl'
                p.write_bytes(('\n'.join(json.dumps(r)for r in series)+'\n').encode())
                trace['log_sha256']['lag/'+p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
            for i in range(4):write(i)
            result=obs.evidence(root,trace)
            self.assertEqual(result['total_rank_read_ns'],8)
            self.assertEqual([r['clipped']for r in result['updates']],[56,56])
            for k in range(4):
                write(3,k)
                with self.assertRaisesRegex(ValueError,'scope'):obs.evidence(root,trace)
            write(3)
            (root/'lag/actor3.jsonl').write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'changed log'):obs.evidence(root,trace)

    @unittest.skipUnless(os.getenv('RLINF_UPSTREAM_ROOT'),'pinned source required')
    def test_pinned_loss_and_gradients_are_bitwise_unchanged(self):
        from .test_compact_cpu import pinned_api
        root=Path(os.environ['RLINF_UPSTREAM_ROOT'])
        original,_,_=pinned_api(root)
        modified,_,_=pinned_api(root)
        alg=install_pinned_probe(root,modified)
        def run(ns,valid):
            z=torch.linspace(-2.,1.,32*56).reshape(32,56).requires_grad_()
            adv=(torch.arange(32*8)%3-1).view(32,8).float()
            old=torch.full_like(z,-.5)
            kwargs=dict(logprobs=z,old_logprobs=old,advantages=adv,loss_type='actor',
                        loss_mask=valid.clone(),loss_mask_ratio=torch.full((32,8),.5),logprob_type='token_level',
                        reward_type='action_level',single_action_dim=7,clip_ratio_low=.2,clip_ratio_high=.28,
                        task_type='embodied',logprob_mask=None,critic_warmup=False)
            result,metrics=ns['policy_loss'](**kwargs)
            result.backward()
            return result.detach(),z.grad,{k:float(v)for k,v in metrics.items()}
        with patch.dict(sys.modules,{'rlinf.algorithms':alg,'rlinf.algorithms.losses':alg.losses}):
            for n in (1,5,8,0):
                mask=torch.arange(8)[None,:].repeat(32,1)<n
                mask[27:]=False
                a,da,stats=run(original,mask)
                with obs.capture() as sink:
                    with self.assertRaisesRegex(ValueError,'nested'):
                        with obs.capture():pass
                    b,db,other=run(modified,mask)
                self.assertTrue(torch.equal(a,b) and torch.equal(da,db))
                self.assertEqual(stats,other)
                m=dict(valid_actions=int(mask.sum()),clip_fraction=other['actor/clip_fraction'],
                       approx_kl=other['actor/approx_kl'])
                r=obs.summarize(sink,mask.numpy(),m)
                self.assertEqual(r['actions'],mask.sum(1).tolist())
                self.assertEqual(sum(r['clipped']),round(m['clip_fraction']*7*int(mask.sum())))
                self.assertIsNone(alg.losses._weaver_row_sink.get())
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with obs.capture():raise RuntimeError('interrupted')
            self.assertIsNone(alg.losses._weaver_row_sink.get())
