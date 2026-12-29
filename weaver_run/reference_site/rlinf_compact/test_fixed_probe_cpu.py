"""Fixed-input panels must follow behavior, preserve model state, and never enter loss."""
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch
from .test_compact_cpu import sample


def inputs():
    p = sample(16384)
    fi = p['forward_inputs']
    fi['attention_mask'] = torch.ones(16384, 2, dtype=torch.long)
    p['loss_mask'].view(64,256,8)[:10,:16] = True
    p['loss_mask'].view(64,256,8)[10,:16,:3] = True
    p['loss_mask_ratio'].view(64,256,8)[:,:16] = 83/512
    ids = torch.arange(0,16384,8)
    active = torch.ones(64,32,dtype=torch.bool)
    active[11:,:2] = False
    logits = torch.zeros(2048,8,7,256)
    p['prev_logprobs'].fill_(-5.54517744)
    b = dict(ids=ids, active=active.flatten(), actions=fi['action_tokens'][ids]-31744,
             left=31744, logp=p['prev_logprobs'][ids].view(-1,8,7), logits=logits)
    return p,b


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(2.))
        self.register_buffer('steps',torch.tensor(0))

    def forward(self, forward_inputs, compute_logprobs, use_cache, **kw):
        assert compute_logprobs and not use_cache and kw['temperature']==1.6
        assert kw['_weaver_action_bins'] and not torch.is_grad_enabled()
        self.steps += 1
        torch.rand(1)
        x=forward_inputs['pixel_values'].view(32,56,1)
        forward_inputs.clear()
        t=(self.p*x).expand(-1,-1,256)
        return dict(probe_logits=t,logprobs=torch.full((32,56),-5.54517744))


class Fixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)

    def test_export(self):
        self.assertIsNotNone(importlib.util.find_spec(__package__+'.fixed_probe'),
                             'no fixed replay observer')

    def test_unfiltered_reset_and_terminal_partial_mask(self):
        from . import fixed_probe as fp
        p,b=inputs()
        rng=torch.get_rng_state()
        pan=fp.select(p,b,401)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(pan['ids'][:32].tolist(),list(range(0,256,8)))
        self.assertEqual(int(pan['mask'][:32].sum()),256)
        self.assertEqual(int(pan['mask'][32:].sum()),166)
        self.assertEqual(pan['ids'][32:54].unique().numel(),22)
        self.assertFalse(pan['mask'][54:].any())
        p['forward_inputs']['pixel_values'].zero_()
        self.assertTrue(pan['inputs']['pixel_values'].abs().sum()>0)
        b['actions'][2,0,0]=0
        with self.assertRaisesRegex(ValueError,'action'):
            fp.select(p,b,401)

    def test_empty_mixed_panel_still_uses_real_reset_inputs(self):
        from . import fixed_probe as fp
        p,b=inputs()
        p['loss_mask'].zero_()
        q=fp.select(p,b,402)
        self.assertFalse(q['mask'][32:].any())
        self.assertTrue(q['mask'][:32].all())
        self.assertEqual(len(q['actions']),160)
        b['logp'][0,0,1]=-1.
        with self.assertRaisesRegex(ValueError,'probabilit'):fp.select(p,b,402)

    def test_replay_restores_buffers_rng_inputs_grads_and_keeps_true_logits(self):
        from . import fixed_probe as fp
        panel=fp.select(*inputs(),401)
        actor=NS(device='cpu',amp_context=nullcontext(),model=Toy())
        actor.model.p.grad=torch.tensor(1.5)
        saved=torch.get_rng_state()
        x=fp.score(actor,panel['inputs'])
        self.assertEqual(tuple(x.shape),(160,8,7,256))
        self.assertTrue(torch.equal(saved,torch.get_rng_state()))
        self.assertEqual(float(actor.model.p.grad),1.5)
        self.assertEqual(int(actor.model.steps),0)
        self.assertTrue(actor.model.training)
        torch.testing.assert_close(x[...,0],2*panel['inputs']['pixel_values'])
        with torch.no_grad():actor.model.p.add_(1.)
        y=fp.score(actor,panel['inputs'])
        torch.testing.assert_close(y[...,2],3*panel['inputs']['pixel_values'])

    def test_masked_log_ratio_is_signed_and_has_seven_dimensions(self):
        from . import fixed_probe as fp
        mask=torch.zeros(32,8,dtype=torch.bool)
        mask[0,:3]=True
        mask[2,0]=True
        z=torch.zeros(32,8,7)
        z[0,:3,1]=-2.
        z[2,0,4]=1.
        clip=z>0
        m=dict(valid_actions=4,approx_kl=5/28,clip_fraction=1/28)
        rec=fp.loss_rows([(clip,mask[...,None].expand_as(z),z)],mask,torch.ones(32,8),m)
        self.assertEqual(float(rec['log_ratio'].sum()),-5.)
        self.assertEqual(int(rec['clip'].sum()),1)
        with self.assertRaises(ValueError):
            fp.loss_rows([(clip,mask[...,None].expand_as(z),z)],mask,torch.ones(32,8),dict(m,approx_kl=1.))

    @unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires upstream')
    def test_mount_and_real_default_forward(self):
        from . import fixed_probe as fp, live, probe_rollout, seeded_rollout
        p=Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded_rollout.MODEL
        if not p.is_file():self.skipTest('model source required')
        import ast
        source=fp.patch(probe_rollout.patch(live.patch(p.read_bytes())))
        method,=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='default_forward']
        ns={'torch':torch,'compute_logprobs_from_logits':lambda logits,target:
            logits.log_softmax(-1).gather(-1,target[...,None]).squeeze(-1)}
        exec(compile(ast.Module([method],[]),'oft','exec',
                     flags=__import__('__future__').annotations.compiler_flag),ns)
        ids=torch.tensor([[1,29871]])
        inp=dict(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=ids,
                 action_tokens=torch.full((1,56),258))
        full=torch.randn(1,64,270)
        def extend(idx,mask):
            return torch.cat([idx,torch.zeros(1,57,dtype=torch.long)],1),torch.ones(1,59,dtype=torch.long)
        ns['STOP_INDEX']=0
        model=NS(vocab_size=259,config=NS(n_action_bins=256),action_dim=7,num_action_chunks=8,
                 preprocess_for_train=lambda f:f,_prepare_input_for_action_prediction=extend,
                 _build_embedding=lambda x,y,z:(x,y),language_model=lambda **kw:NS(logits=full))
        def call(flag):
            return ns['default_forward'](model,forward_inputs=inp,compute_logprobs=True,temperature=1.6,
                                         top_k=-1,_weaver_action_bins=flag)
        original, probe = call(False),call(True)
        self.assertNotIn('probe_logits',original)
        self.assertTrue(torch.equal(original['logprobs'],probe['logprobs']))
        torch.testing.assert_close(probe['probe_logits'],full[:,-57:-1,3:259]/1.6)
