"""Check opportunity and evidence, and exercise hooks on real CPU backward."""
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase,skipUnless
from unittest.mock import patch
import torch
import torch.distributed as dist
from . import actor_lane as a,slack,pace,variants as v


def fsdp_trial(rank,path):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,ShardingStrategy
    from contextlib import nullcontext
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=path,world_size=4,rank=rank,timeout=timedelta(seconds=100))
    try:
        torch.manual_seed(823)
        inner=torch.nn.Sequential(torch.nn.Linear(16,48),torch.nn.GELU(),torch.nn.Linear(48,30))
        root=FSDP(inner,device_id=torch.device('cpu'),sharding_strategy=ShardingStrategy.SHARD_GRAD_OP)
        data=torch.randn(4,32,16,generator=torch.Generator().manual_seed(1201+rank))
        def update(observe):
            root.zero_grad(set_to_none=True)
            for i,z in enumerate(data):
                last=i==len(data)-1
                def run():
                    # Same control scope as the pinned RLinf micro-batch.
                    ctx=nullcontext()if last else root.no_sync()
                    loss=root(z).float().square().mean()
                    with ctx:loss.backward()
                    return loss.detach().item()
                if observe:
                    loss,check=a.witness(inner[-1],root,run,lambda:True)
                    assert loss>0
                    assert check==dict(forward=[True],backward=[True],sync_gradients=[last]),check
                else:run()
            return [q.grad.detach().clone()for q in root.parameters()]
        u=update(False);w=update(True)
        assert len(u)==len(w)>0
        for x,y in zip(u,w):torch.testing.assert_close(x,y,atol=0,rtol=0)
        if rank==0:print('SGO hook match: four ranks, no_sync and last backward gradients identical',flush=True)
    finally:dist.destroy_process_group()


class TestLane(TestCase):
    def test_variants(self):
        for k in v.ACTOR_FEEDBACK:
            self.assertTrue(k in v.PACED and k in v.RESIDENT and k in v.FORECAST and k in v.EXPORT)
            self.assertNotIn(k,v.TRACES)
            self.assertEqual(v.sharding(k),'shard_grad_op')
            self.assertEqual(v.protocol(k),v.PREFETCH)
        self.assertEqual(set(v.ACTOR_FEEDBACK),{v.SHADOW_SGO,v.TWO_WAY,v.DISPLACED_SHADOW,v.DISPLACED_TURN,v.PAIR_SHADOW,v.PAIR_TURN,v.PAIR_RECLAIM,v.PAIR_SKEW})
        self.assertEqual(v.ACTIVE_FEEDBACK,{v.TWO_WAY,v.DISPLACED_TURN,v.PAIR_TURN,v.PAIR_RECLAIM,v.PAIR_SKEW})

    def test_hysteresis_and_release(self):
        curves=[[1024-i for i in range(1025)]]*4
        def x(i=10,seq=32,prior=False,step=8,age=0,apply=True):
            peer=dict(seq=seq,stamp=0)if seq else None
            return a.decide(step,0,i,32,prior,curves,1,peer,age,apply)
        self.assertEqual(x()['selected'],56)
        self.assertFalse(x(i=0)['request'])
        self.assertFalse(x(i=31)['request'])
        self.assertEqual(x(step=9)['selected'],78)
        self.assertEqual(x(seq=72)['selected'],78)
        self.assertEqual(x(seq=72,prior=True)['selected'],56)
        self.assertEqual(x(seq=80,prior=True)['selected'],78)
        self.assertEqual(x(seq=None)['selected'],78)
        self.assertEqual(x(age=pace.MAX_AGE+1)['selected'],78)
        self.assertFalse(x(apply=False)['selected']==56)
        self.assertTrue(x(apply=False)['request'])
        with self.assertRaises(ValueError):x(age=-1)

    def test_inference_release(self):
        curves=[[1024-i for i in range(1025)]]*4
        for bound,expected in [(56,78),(78,24)]:
            decision,record=slack.assess(curves,dict(average_s=1024),0,512,1,24,
                      dict(n=32,actor_sms=bound),[None,None,dict(seq=1,stamp=1)],2,pace.MAX_AGE)
            self.assertEqual(decision,expected)
            self.assertEqual(record['training_limited'],bound==56)
        rec=NS(index=0,output=Path('t'),rank=0)
        with patch.object(pace,'_emit'):
            for i in (0,31,32):
                with self.assertRaisesRegex(ValueError,'boundary'):pace.actor(rec,3,i,32,lane=56)
            msg=pace.actor(rec,1,15,32,lane=56)
            self.assertEqual(msg['actor_sms'],56)

    def test_witness(self):
        m=torch.nn.Linear(10,5)
        x=torch.randn(7,10)
        def run():
            m.zero_grad()
            v=m(x)
            v.square().mean().backward()
            return m.weight.grad.clone()
        baseline=run()
        ref=NS(_sync_gradients=False)
        grad,z=a.witness(m,ref,run,lambda:True)
        torch.testing.assert_close(grad,baseline,atol=0,rtol=0)
        self.assertEqual(z,dict(forward=[True],backward=[True],sync_gradients=[False]))
        self.assertFalse(m._forward_hooks)
        with self.assertRaises(ZeroDivisionError):a.witness(m,ref,lambda:1/0,lambda:True)
        self.assertFalse(m._forward_hooks)

    def test_replay_and_mutation(self):
        for enabled in (False,True):
            rows={}
            curves=[[1024-i for i in range(1025)]]*4
            for r in range(4):
                recs=rows[f'actor{r}.jsonl']=[]
                rows[f'infer{r}.jsonl']=[dict(end_ns=2)]*2048
                last=False
                for j in range(64):
                    step=8+j//32;u=(j%32)//8;i=j%8
                    peer=dict(stamp=2,seq=2)if step==8 and 0<i<7 else None
                    request=a.decide(step,u,i,8,last,curves,r,peer,100*j+10,enabled)
                    last=request['request']
                    current=request['selected']
                    tag=dict(rule=request,model_key='demo',preparation_ns=10 if j==0 else 0,lookup_ns=1,observed=dict(
                       forward=[True],backward=[True],sync_gradients=[i==7]),bound=current,restored=True,
                       allocated_bytes=200,reserved_bytes=250)
                    recs.append(dict(seq=j,step=step,update=u,micro=i,last=i==7,actor_lane=tag,
                            start_ns=100*j+15,end_ns=100*j+40,publish=dict(stamp=100*j+11,actor_sms=current)))
            with patch.object(slack,'confirm',return_value=(curves,{'curves_sha256':'demo'},[])):
                read=lambda path:rows[path.name]
                report=a.verify(Path('/demo'),read,enabled)
                self.assertTrue(report['valid'])
                self.assertEqual(report['ranks'][0]['limited']>0,enabled)
                rows['actor3.jsonl'][11]['actor_lane']['observed']['backward']=[False]
                with self.assertRaisesRegex(ValueError,'unverified'):a.verify(Path('/demo'),read,enabled)

    @skipUnless(os.getenv('WEAVER_ALIGN_TEST_FSDP')=='1','original-site FSDP1 check')
    def test_four_ranks(self):
        with tempfile.TemporaryDirectory()as d:
            torch.multiprocessing.spawn(fsdp_trial,args=((Path(d).resolve()/'init').as_uri(),),nprocs=4)
