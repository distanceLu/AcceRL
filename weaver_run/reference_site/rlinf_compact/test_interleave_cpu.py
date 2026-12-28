"""Pairing and order checks for the opt-in Spatial producer schedule."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,mock
import random
import tempfile

import numpy as np
import torch
from . import interleave as p,live,variants as v,matched


def item(e,c,rank=0,step=7):
    k=NS(env_rank=rank,step_id=step,epoch_id=e,chunk_id=c,stage_id=0)
    return NS(key=k,requires_inference=True,sources=[NS(key=k,size=16)])


class Interleave(TestCase):
    def test_only_explicit_controls(self):
        for mode in v.LAG:
            self.assertEqual('coordinator'in matched.targets(mode),mode in v.INTERLEAVE)
        for mode,ref in v.INTERLEAVE.items():
            self.assertEqual(mode in v.MPS,mode in v.PAIR_MPS)
            if mode in v.PAIR_MPS:
                self.assertEqual(v.SHARE[mode],(100,100))
                self.assertNotIn(mode,v.REDIRECT)
            if mode in v.SFT_PAIR:
                self.assertEqual(v.origin(v.protocol(mode)),0)
                self.assertEqual(v.protocol(ref),v.FRESH if mode==v.SPAN_SFT_FRESH else v.DELAY)
            elif mode in v.ADAPTIVE_SPANS:
                self.assertEqual((v.protocol(mode),v.protocol(ref)),(v.ADAPTIVE,v.PREFETCH))
            elif mode==v.SPAN_REFRESH3:
                self.assertEqual((v.protocol(mode),v.protocol(ref)),(v.REFRESH3,v.PREFETCH))
            else:
                self.assertEqual(v.protocol(mode),v.protocol(ref))
            self.assertTrue(mode in v.EXPORT and mode in v.LIVE and mode in v.BALANCE)

    def test_reorder_before_original_accumulator(self):
        class Collector:
            def emit(self,a):yield a.key
        p.install('source',Collector)
        joined=Collector()
        seen={}
        for step in (7,8):
            calls=[item(e,c,r,step)for e,c in p.plan() for r in range(4)]
            rng=random.Random(73+step)
            for i in range(0,len(calls),26):
                block=calls[i:i+26]
                rng.shuffle(block)
                for a in block:
                    for k in joined.emit(a):
                        key=k.step_id,k.env_rank
                        seen.setdefault(key,[]).append(k.epoch_id*64+k.chunk_id)
            for r in range(4):
                self.assertEqual(seen[step,r],list(range(1024)))
                self.assertEqual(joined._weaver_queue[step,r],[1024,{}])
            with self.assertRaisesRegex(ValueError,'duplicate'):list(joined.emit(item(0,5,step=step)))
        with self.assertRaises(ValueError):list(joined.emit(item(16,0)))

    def test_routing(self):
        class Model:
            _rank=0
            global_step=7
            def _serve_policy_inputs(self,requests,output_channel,actor_channel,stage_id):
                self._weaver_draws['draws'].append(requests[0].key)
                self._send_actions(output_channel,requests[0].key,stage_id,None,peer_ranks=[0])
            def _send_actions(self,channel,actions,stage_id,*args,**kwargs):
                channel.append((actions.epoch_id,stage_id,kwargs['peer_ranks']))
        p.install('worker',Model)
        inst=Model()
        inst._weaver_draws={'draws':[]}
        events=[]
        with self.assertRaisesRegex(ValueError,'order'):inst._serve_policy_inputs([item(1,0)],events,None,0)
        for e,c in p.plan():
            inst._serve_policy_inputs([item(e,c)],events,None,0)
        self.assertEqual(events,[(e,e%2,[0])for e,c in p.plan()])
        with self.assertRaises(ValueError):inst._serve_policy_inputs([item(0,0)],events,None,0)

    def test_cache_isolation(self):
        w=NS(hf_model=NS(),_weaver_interleave=True)
        trace=dict(step=8,seed=401)
        dones=torch.zeros((16,8),dtype=torch.bool)
        with mock.patch(__package__+'.terminal.eligible',return_value=True):
            for e,c in p.plan()[:6]:
                flags=dones.clone()
                if c==1:flags[e,0]=True
                def call():
                    f=w.hf_model._weaver_live_frame
                    x=torch.arange(16)
                    f.select(x,x,x)
                    return f.restore(torch.full((len(f.take),56,2),e*10+c,dtype=torch.float32),0,2)
                answer,row=live.predict(w,NS(dones=flags),trace,0,e,c,call)
                self.assertEqual(answer[e,0,0].item(),e*10)
                self.assertEqual(answer[1-e,0,0].item(),e*10+c)
                self.assertEqual(row['bank'],e)
        self.assertEqual(len(w._weaver_last_logits),2)
        json.dumps(trace)

    def test_environment_sequence(self):
        class LiberoEnv:
            _weaver_group_trace=use_fixed_reset_state_ids=True
            cfg=NS(task_suite_name='libero_spatial',video_cfg=NS(save_video=False))
            ignore_terminations=is_eval=auto_reset=False
            seed=401
            seed_offset=0
            total_num_processes=4
            def __init__(self):
                self.reset_state_ids=np.zeros(16,dtype=np.int64)
            def update_reset_state_ids(self):
                self.reset_state_ids+=1
        class Env:
            stage_num=1
            _rank=0
            _world_size=4
            _trajectory_step=7
            n_train_chunk_steps=train_batch_size=64
            rollout_epoch=train_num_envs_per_stage=16
            enable_train=True
            train_enable_offload=enable_online_lerobot=enable_prefix=use_reward_model=False
            history_reward_assign=use_training_pipeline=env_decoupled_mode=False
            _prefetched_train_bootstrap=None
            smooth_intervene=NS(enabled=False,is_active=lambda k:False,remember_actions=lambda *x:None)
            timer=staticmethod(lambda tag:lambda fn:fn)
            train_assignment=NS(scoped=lambda data:{})
            def _setup_env_and_wrappers(self,*a,**kw):return [LiberoEnv()]
            def _init_env(self):pass
            def _run_interact_once(self):pass
            def _bootstrap_and_send_train(self,target,step,e):
                env=self.env_list[0]
                got=int(env.reset_state_ids[0])
                target.append((step,e,got,env._weaver_group_wave))
                return [e]
            def _build_env_transition(self,x):return x
            async def _recv_actions(self,channel,bank):return bank
            def _consume_action_payload(self,x,env):return x
            def env_interact_step(self,x,i):return x,x,None
            def _publish_step(self,target,out,initial,rm,aux,e,c,stage):
                events.append((out,initial,e,c,stage))
            def record_env_metrics(self,m,x):m['v'].append(torch.tensor([x]))
            def store_last_obs_and_intervened_info(self,x):pass
            def finish_rollout(self):self.env_list[0].update_reset_state_ids()
        with tempfile.TemporaryDirectory()as temp:
            root=Path(temp).resolve()
            p.install('coordinator',Env)
            w=Env()
            w.cfg=NS(env={},runner=NS(logger=NS(log_path=str(root/'results'))))
            w.env_list=[LiberoEnv()]
            w._init_env()
            calls=[]
            for i in (7,8):
                events=[]
                m=asyncio.run(w._run_interact_once(None,calls,None,cooperative_yield=False))
                self.assertEqual(events,[(e%2,e,e,c,0)for e,c in p.plan()])
                self.assertEqual(m['v'].tolist(),[0,1]*8)
                self.assertEqual(len(json.loads((root/'interleave'/f'env-0-{i+1}.json').read_text())['entries']),1024)
            self.assertEqual(calls,[(i,e,(i-7)*16+e,(i-7)*16+e)for i in (7,8)for e in range(16)])
            with self.assertRaises(ValueError):
                asyncio.run(w._run_interact_once(None,calls,None,cooperative_yield=False))

    def test_measure(self):
        trace=dict(step=8,rank=3,complete=True,draws=[])
        env=dict(step=8,rank=3,entries=[],start_ns=0,end_ns=30000)
        for i,(e,c)in enumerate(p.plan()):
            t=i*20+16
            env['entries'].append((e,c,t-4,t,t+1,t+10,t+12))
            trace['draws'].append(dict(epoch=e,chunk=c,source=3,
                live=dict(bank=e%2,predict_start_ns=max(0,t-18),predict_ns=6)))
        z=p.analyze(env,trace)
        self.assertEqual(z['overlap_pairs'],1023)
        self.assertAlmostEqual(z['overlap_s'],1023*6/1e9,places=11)
        trace['draws'][2]['live']['predict_start_ns']=60
        with self.assertRaises(ValueError):p.analyze(env,trace)
