"""Integration against the exact upstream loss, shuffle, microbatch and Adam loop."""
import json, os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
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
        def execute(balance,trace=False,observed=False,gipo_sigma=None,fixed=False):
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
            pool['forward_inputs']['attention_mask']=torch.ones(16384,2,dtype=torch.long)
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
            modules={nested.__name__:nested}
            if trace:
                from . import lag_trace
                actor.version=7
                cls.sync_model_to_rollout=lambda self: None
                cls.optimizer_step=lambda self: step()
                p=actor.model.p
                actor.optimizer.state[p]=dict(step=torch.tensor(28.),exp_avg=torch.zeros_like(p),
                                             exp_avg_sq=torch.zeros_like(p))
            else:actor.optimizer_step=step
            if observed or fixed:
                from .test_row_measure_cpu import install_pinned_probe
                alg=install_pinned_probe(Path(os.environ['RLINF_UPSTREAM_ROOT']),ns)
                modules.update({'rlinf.algorithms':alg,'rlinf.algorithms.losses':alg.losses})
            with modules_for_test(modules),TemporaryDirectory() as tmp:
                work=Path(tmp).resolve()
                actor.cfg.runner.logger=Config(log_path=str(work/'results'))
                c.install(cls,'compact',reports.append,balance_rows=balance)
                if trace:lag_trace.install_actor(cls,variants.PREFETCH,observe_rows=observed,gipo_sigma=gipo_sigma)
                if fixed:
                    from . import fixed_probe
                    folder=work/'fixed_probe'
                    folder.mkdir()
                    panel=dict(ids=torch.arange(0,16384,8),left=31744,
                               active=torch.ones(2048,dtype=torch.bool),
                               logits=torch.zeros(2048,8,7,256),
                               actions=pool['forward_inputs']['action_tokens'][::8].clone()-31744,
                               logp=pool['prev_logprobs'][::8].clone().view(-1,8,7))
                    torch.save(dict(step=8,source=rank,panel=panel),folder/f'rollout-8-{rank}.pt')
                    actual=actor.model.forward
                    def scoring(*,forward_inputs,**kw):
                        out=actual(forward_inputs=forward_inputs,**kw)
                        if kw.get('_weaver_action_bins'):
                            out['probe_logits']=out['logprobs'][...,None].expand(-1,-1,256)
                        return out
                    actor.model.forward=scoring
                    fixed_probe.install(cls,variants.SPAN_PROBE)
                actor.run_training()
                if fixed:
                    ledger=[json.loads(x) for x in (folder/f'actor-{rank}.jsonl').read_text().splitlines()]
                    assert [e['adam'] for e in ledger]==[28,29,30,31,32]
                    assert len({e['anchor_sha256']for e in ledger})==1
                    obs=torch.load(folder/f'panel-8-{rank}.pt',weights_only=True)
                    for k in range(5):
                        logit=torch.load(folder/f'score-8-{rank}-{k}.pt',weights_only=True)['logits']
                        assert torch.equal(logit[:96],logit[96:192])
                        if k:
                            want=torch.nn.functional.logsigmoid(obs['inputs']['pixel_values']*weights[k-1])
                            torch.testing.assert_close(logit[96:,...,0],want)
                            trained=torch.load(folder/f'train-8-{rank}-{k}.pt',weights_only=True)
                            assert int(trained['mask'].sum())==reports[k-1]['valid_actions']
                if trace:
                    out=[json.loads(v)for v in (work/'lag'/f'actor{rank}.jsonl').read_bytes().splitlines()]
                    assert [v['adam_after']for v in out]==[29,30,31,32]
                    for v in out:
                        assert v['actor_version']==v['behavior_version']==7
                        for item in v['micro']:
                            if gipo_sigma is not None:
                                assert item['clip_fraction']==0 and 0<=item['gipo_gate']<=1
                                assert 0<=item['gipo_multiplier']<=1.649
                                assert 0<=item['ppo_shadow_clip']<=1
                            assert ('rows' in item)==(observed and v['index']in (0,3))
                            if 'rows'in item:
                                assert sum(item['rows']['actions'])==item['valid_actions']
            assert actor.optimizer.state[actor.model.p]['step'].item()==(32 if trace else 4)
            return torch.stack(grads),torch.stack(weights),reports
        a,p,x=execute(False)
        b,q,y=execute(True)
        assert len(x)==len(y)==4
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-8)
        torch.testing.assert_close(p,q,rtol=1e-5,atol=1e-7)
        assert all(l['micro_batches']>r['micro_batches'] for l,r in zip(x,y))
        ref_g,ref_w,_=execute(True,trace=True)
        obs_g,obs_w,_=execute(True,trace=True,observed=True)
        assert torch.equal(ref_g,obs_g) and torch.equal(ref_w,obs_w)
        fixed_g,fixed_w,_=execute(True,trace=True,fixed=True)
        assert torch.equal(ref_g,fixed_g) and torch.equal(ref_w,fixed_w)
        if rank==0:
            print('Fixed replay scores match all four post-Adam weights; gradients and weights unchanged',flush=True)
        from .test_gipo_cpu import patched_api
        for sigma in (1., .5):
            ns=patched_api(Path(os.environ['RLINF_UPSTREAM_ROOT']),sigma)
            plain,wp,_=execute(False,trace=True,gipo_sigma=sigma)
            packed,wq,_=execute(True,trace=True,gipo_sigma=sigma)
            torch.testing.assert_close(plain,packed,rtol=1e-5,atol=1e-8)
            torch.testing.assert_close(wp,wq,rtol=1e-5,atol=1e-7)
            assert not torch.equal(packed,ref_g)
            if rank==0:
                print('GIPO',sigma,'four-rank gradient max abs',float((plain-packed).abs().max()),
                      'Adam weight max abs',float((wp-wq).abs().max()),flush=True)
        if rank==0:
            print('Row-observed GRPO four-rank gradients and Adam steps 29-32 match bitwise',flush=True)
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
            self.assertEqual(base in (run.FRESH,run.SFT_FRESH),
                             '-fresh4' in name or '-sftfresh4' in name)
            self.assertEqual(run.origin(base)==0,name in variants.SFT_PAIR)
            self.assertEqual(name in variants.MPS,'-mps' in name)
            self.assertEqual(name in variants.LIVE,'-live' in name)
            self.assertEqual(name in variants.BALANCE,'-balance' in name)
            if name in variants.MPS:
                self.assertEqual(base,{variants.SPAN_REFRESH3:run.REFRESH3,
                                       variants.SPAN_ADAPTIVE:run.ADAPTIVE,
                                       variants.SPAN_ADAPTIVE_ROWS:run.ADAPTIVE}.get(name,run.PREFETCH))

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

    def test_mps_witness_in_each_overlap(self):
        with TemporaryDirectory()as tmp:
            root=Path(tmp).resolve()
            store=root/'joint_clients';store.mkdir()
            (root/'lag_runner').mkdir()
            proof={}
            for s in range(9,14):
                prefix='' if s==9 else f'd{s}-'
                base=1000*s
                members=[]
                for i,(role,r)in enumerate(joint_mps.PARTIES):
                    info=dict(role=role,rank=r,pid=i+2)
                    members.append(info)
                    (store/f'{prefix}{role}-{r}.ready').write_text(json.dumps(dict(info,start_ns=base+5)))
                    key,k=('actor',s-1)if role=='actor'else('worker',s)
                    (root/'lag_runner'/f'{key}-{r}-{k}.json').write_text(json.dumps(
                        dict(role=key,rank=r,step=k,version=s-2,start_ns=base,end_ns=base+500)))
                proof[prefix+'early']=dict(workers=members,start_ns=base+7,end_ns=base+8)
                proof[prefix+'late']=dict(workers=members,start_ns=base+30,end_ns=base+35)
            joint_mps._verify(store,proof,target=13)
            process=Mock(pid=999,returncode=0)
            process.poll.side_effect=[None]*10+[0]
            with (patch.object(joint_mps,'_snapshot',side_effect=list(proof.values()))as get,
                  patch.object(joint_mps.time,'monotonic_ns',return_value=10**17)):
                observed=joint_mps.monitor(process,store,None,None,[],1e20,target=13)
                self.assertEqual(observed,proof)
                self.assertEqual(get.call_count,10)
            with self.assertRaises(ValueError):joint_mps._verify(store,proof,target=11)
            stale=proof['d12-late']
            proof['d12-late']=proof['late']
            with self.assertRaises(ValueError):joint_mps._verify(store,proof,target=13)
            proof['d12-late']=stale
            proof.pop('d11-early')
            with self.assertRaises(ValueError):joint_mps._verify(store,proof,target=13)
