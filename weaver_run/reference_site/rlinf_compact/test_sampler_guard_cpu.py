"""Numeric rejection must precede the first sampling operation and leave no fallback action."""
import json,os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as S
from unittest import TestCase,skipUnless
from unittest.mock import patch

import torch
from . import sampler_guard as g,variants,seeded_rollout


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config=S(n_action_bins=8)
        self.vocab_size=24
        self._weaver_guard=True
        self.linear=torch.nn.Linear(3,4)
        self.draws=0
        self.tag='normal'
        self.fields=dict(input_ids=torch.zeros(16,128),attention_mask=torch.ones(16,128),
                         pixel_values=torch.ones(16,3))
    def predict_action_batch(self,**kwargs):
        self.linear(self.fields['pixel_values'])
        logits=torch.zeros(16,56,28)
        p=torch.zeros(896,28);p[:,16:24]=.125
        if self.tag=='fail':p[3,22]=float('nan')
        self._weaver_sampler_probe.observe(self,self.fields,logits,p,1.6,-1)
        self.draws+=1
        return 1


class Guard(TestCase):
    def test_modes(self):
        for m,caps in variants.GUARDED.items():
            self.assertIn(m,variants.SHARE.keys() & variants.EXPORT.keys())
            self.assertEqual(caps[0],100)
            self.assertIn(caps[1],(60,75))
            self.assertNotIn(m,variants.TRACES|variants.PACED)
            self.assertEqual(variants.protocol(m),variants.PREFETCH)

    def test_reject(self):
        p=torch.zeros(16,42)
        p[:,22:32]=.1
        before=p.clone()
        self.assertTrue(g.statistics(p,22,32,True)['valid'])
        self.assertTrue(torch.equal(before,p))
        for v in (float('nan'),float('inf'),-.5,0.,.8):
            q=p.clone()
            q[11,24]=v
            o=g.statistics(q,22,32,False)
            self.assertFalse(o['valid'])
            self.assertEqual(o['first_bad_row'],11)
        q=p.clone()
        q[1,0]=float('nan')
        self.assertFalse(g.statistics(q,22,32,True)['valid'])

    def test_no_draw_on_failure(self):
        class Worker:
            def _predict_rollout_actions(self,request,mode='train'):
                if mode=='train':return self.hf_model.predict_action_batch()
                return -1
        mode=next(x for x,v in variants.GUARDED.items()if v==(100,60))
        g.install(Worker,mode)
        worker=Worker()
        worker._rank=0
        model=worker.hf_model=Model()
        key=S(epoch_id=0,chunk_id=0,env_rank=0,step_id=7)
        req=S(sources=[S(key=key)])
        with (TemporaryDirectory()as path,
              patch.dict(os.environ,{'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE':'60'}),
              patch.object(torch.cuda,'current_device',return_value=0),
              patch.object(torch.cuda,'get_device_properties',return_value=S(multi_processor_count=46))):
            root=Path(path).resolve()
            folder=root/'timeline';folder.mkdir()
            worker.cfg=S(runner=S(logger=S(log_path=str(root/'results'))))
            self.assertEqual(worker._predict_rollout_actions(req,mode='eval'),-1)
            self.assertEqual(worker._predict_rollout_actions(req),1)
            good=json.loads(next(folder.glob('*ok.json')).read_bytes())
            self.assertTrue(good['distribution']['valid'])
            model.tag='fail'
            with torch.no_grad():model.linear.weight[0,0]=float('nan')
            with self.assertRaises(g.InvalidDistribution):worker._predict_rollout_actions(req)
            self.assertEqual(model.draws,1)
            self.assertFalse(hasattr(model,'_weaver_sampler_probe'))
            self.assertFalse(model.linear._forward_hooks)
            bad=json.loads(next(folder.glob('*bad.json')).read_bytes())
            debug=json.loads(next(folder.glob('*replay.json')).read_bytes())['replay']
            self.assertEqual(bad['distribution']['nan'],1)
            self.assertEqual(bad['input'],good['input'])
            self.assertEqual(debug['first_bad']['module'],'linear')
            self.assertFalse(debug['first_bad']['weight_finite'])
            self.assertTrue(debug['stopped_before_draw'])

    def test_first_invalid_dot(self):
        x=torch.ones(1,3)
        layer=torch.nn.Linear(3,10)
        y=layer(x)
        y[0,2]=float('nan')
        state=dict(visited=0)
        g.inspect_first(layer,'projection',(x,),y,state)
        self.assertTrue(state['first_bad']['reference_finite'])
        self.assertEqual(state['first_bad']['first_index'],2)
        g.inspect_first(layer,'later',(x,),y,state)
        self.assertEqual(state['first_bad']['module'],'projection')

    @skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'pinned upstream required')
    def test_placement(self):
        src=g.patch((Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded_rollout.MODEL).read_bytes()).decode()
        self.assertLess(src.index('_guard.observe('),src.index('sample_flat = torch.multinomial('))
        self.assertEqual(src.count('_guard.observe('),1)
