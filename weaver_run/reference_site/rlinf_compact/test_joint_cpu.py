"""Integration against the exact upstream loss, shuffle, microbatch and Adam loop."""
import json, os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
import torch
import torch.distributed as dist

from . import compact as c, joint_mps, variants
from .test_compact_cpu import Config, sample, ToyModel, modules_for_test, pinned_api


def compare_updates(rank,path):
    dist.init_process_group('gloo',init_method=path,rank=rank,world_size=4)
    torch.set_num_threads(1)
    try:
        ns,platform,names=pinned_api(Path(os.environ['RLINF_UPSTREAM_ROOT']))
        nested=ModuleType('rlinf.utils.nested_dict_process')
        nested.__dict__.update(ns)
        def execute(balance):
            cls=type('EmbodiedFSDPActor',(),{n:ns[n] for n in names})
            actor=cls()
            actor._world_size,actor._rank,actor._training_round=4,rank,0
            actor._dp_group=dist.group.WORLD
            actor.enable_sft_co_train=actor.is_weight_offloaded=actor.is_optimizer_offloaded=False
            actor.critic_warmup_steps=actor.optimizer_steps=0
            actor.device,actor.amp_context,actor.torch_platform='cpu',nullcontext(),platform
            actor.cfg=Config(
                runner=Config(task_type='embodied'),
                rollout=Config(sampling_params=Config(temperature_train=1.6,top_k=-1)),
                actor=Config(global_batch_size=16384,micro_batch_size=32,training_backend='fsdp',seed=401,
                             model=Config(model_type='openvla_oft',action_dim=7,num_action_chunks=8,add_value_head=False)),
                algorithm=Config(adv_type='grpo',loss_type='actor',reward_type='action_level',logprob_type='token_level',
                                 entropy_bonus=0,kl_beta=0,group_size=8,clip_ratio_low=.2,clip_ratio_high=.28,
                                 filter_rewards=True))
            pool=sample(16384)
            pool['versions']=torch.full_like(pool['prev_logprobs'],7.)
            # One entirely empty source rank, skewed durations and partial last chunks.
            dur=8+rank*7
            live=pool['loss_mask'].view(64,32,8,8)
            groups=(29,2,0,11)[rank]
            live[:dur,:groups]=True
            live[dur,:groups,:,:rank+1]=True
            pool['loss_mask_ratio'].fill_((8*dur+rank+1)/512.)
            pool['advantages'].mul_(rank+1)
            pool['forward_inputs']['pixel_values'].add_(.05*rank)
            actor.rollout_batches=[pool]
            actor.model=ToyModel()
            actor.optimizer=torch.optim.AdamW(actor.model.parameters(),lr=.001)
            actor.lr_scheduler=Config(step=lambda:None)
            actor.grad_scaler=Config(scale=lambda loss:loss)
            reports,grads,weights=[],[],[]
            actor.before_micro_batch=lambda model,is_last_micro_batch:nullcontext()
            def step():
                dist.all_reduce(actor.model.p.grad)
                actor.model.p.grad.div_(4)
                grads.append(actor.model.p.grad.detach().clone())
                actor.optimizer.step()
                weights.append(actor.model.p.detach().clone())
                return grads[-1].norm().item(),[.001]
            actor.optimizer_step=step
            with modules_for_test({nested.__name__:nested}):
                c.install(cls,'compact',reports.append,balance_rows=balance)
                actor.run_training()
            assert actor.optimizer.state[actor.model.p]['step'].item()==4
            return torch.stack(grads),torch.stack(weights),reports
        a,p,x=execute(False)
        b,q,y=execute(True)
        assert len(x)==len(y)==4
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-8)
        torch.testing.assert_close(p,q,rtol=1e-5,atol=1e-7)
        assert all(l['micro_batches']>r['micro_batches'] for l,r in zip(x,y))
        if rank==0:
            print('Matched upstream gradient max abs',float((a-b).abs().max()),
                  'Adam weight max abs',float((p-q).abs().max()),
                  'microbatches',[r['micro_batches']for r in x],[r['micro_batches']for r in y],flush=True)
    finally:dist.destroy_process_group()


class JointTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT') and dist.is_gloo_available(),
                         'requires upstream and four Gloo ranks')
    def test_upstream_replay(self):
        with TemporaryDirectory() as folder:
            torch.multiprocessing.spawn(compare_updates,args=((Path(folder).resolve()/'init').as_uri(),),nprocs=4)

    def test_modes_and_protocol_boundaries(self):
        from . import lag_runner as run, terminal, lag_trace, matched
        from .. import rlinf_compact_control as controls
        self.assertEqual(set(matched.LAG),set(controls.LAG))
        for name in variants.LAG:
            base=variants.protocol(name)
            self.assertIn(base,run.MODES)
            self.assertIn(base,lag_trace.MODES)
            self.assertEqual(controls.SEEDED[name],'fixed4')
            self.assertTrue(controls.valid_cycles(name,2))
            self.assertFalse(controls.valid_cycles(name,1))
            self.assertTrue(terminal.applies(name))
            self.assertEqual(base==run.FRESH,'-fresh4' in name)
            self.assertEqual(name in variants.MPS,'-mps' in name)
            self.assertEqual(name in variants.LIVE,'-live' in name)
            self.assertEqual(name in variants.BALANCE,'-balance' in name)
            if name in variants.MPS:self.assertEqual(base,run.PREFETCH)

    def test_snapshot_has_to_be_inside_real_workers(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            f=root/'joint_clients';f.mkdir()
            (root/'lag_runner').mkdir()
            workers=[]
            for i,(role,r) in enumerate(joint_mps.PARTIES):
                v=dict(role=role,rank=r,pid=i+2)
                workers.append(v)
                (f/f'{role}-{r}.ready').write_text(json.dumps(dict(v,start_ns=150)))
                name,step=('actor',8) if role=='actor' else ('worker',9)
                (root/'lag_runner'/f'{name}-{r}-{step}.json').write_text(
                    json.dumps(dict(role=name,rank=r,step=step,version=7,start_ns=100,end_ns=500)))
            proof=dict(early=dict(workers=workers,start_ns=200,end_ns=201),
                       late=dict(workers=workers,start_ns=300,end_ns=310))
            joint_mps._verify(f,proof)
            proof['late']['end_ns']=501
            with self.assertRaises(ValueError):joint_mps._verify(f,proof)
