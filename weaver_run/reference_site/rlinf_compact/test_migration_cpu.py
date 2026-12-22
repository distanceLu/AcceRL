"""Four BF16 FSDP ranks, unequal source sizes, matched logits and actual Adam."""
import os, tempfile, unittest
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from . import align, balance, compact, migration, variants, terminal
from .test_align_cpu import ToyActor


def batch(rank,n):
    generator=torch.Generator().manual_seed(rank+612)
    rows=128
    ids=torch.arange(rows)
    return dict(loss_mask=(ids[:,None]<n)&(torch.arange(8)[None,:]<=ids[:,None]%8),
                loss_mask_ratio=torch.ones(rows,8),versions=torch.ones(rows,56)*7,
                advantages=torch.rand(rows,8,generator=generator),
                prev_logprobs=torch.rand(rows,56,generator=generator),
                forward_inputs=dict(pixel_values=torch.randn(rows,5,generator=generator).bfloat16(),
                                    tokens=torch.arange(rows*56).view(-1,8,7)))


def run_rank(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=path,rank=rank,world_size=4,timeout=timedelta(seconds=90))
    try:
        actor=ToyActor(torch.bfloat16,distributed=True)
        actor.device='cpu'
        actor._dp_group=dist.group.WORLD
        counts=[109,41,13,0]
        a=batch(rank,counts[rank])
        idx=torch.arange(counts[rank])
        x,_=compact.pack(a,idx,counts)
        y,_=balance.pack(actor,a,idx,counts)
        def split(z):
            return [compact._select(z,torch.arange(i,i+32),len(z['loss_mask']))
                    for i in range(0,len(z['loss_mask']),32)]
        before,after=split(x),split(y)
        events=[]
        align.probe(actor,before,after,events.append,actor.train,None,migration=migration.Layout(counts))
        report=events[-1]
        assert report['passed'] and report['ab']['logprobs']['differing']==0
        assert report['unbalanced']['micro_batches']==4 and report['balanced']['micro_batches']==2
        assert all(size==4096 for size,last in actor.traces)
        actor.optimizer.zero_grad(set_to_none=True)
        for i,z in enumerate(after):
            actor.train(micro_batch=align._containers(z),metrics={},is_last=i==1,global_batch_rows=4096)
        actor.clip(actor.model)
        actor.optimizer.step()
        assert events[-1]['event']=='alignment_actual' and events[-1]['passed']
        assert events[-1]['packed_to_real']['differing']==0
        if not rank:print('balanced FSDP',report['ab']['gradient'],flush=True)
        if rank==3:after[0]['forward_inputs']['pixel_values'][0,0]+=1
        try:align.probe(actor,before,after,events.append,actor.train,None,migration=migration.Layout(counts))
        except RuntimeError:pass
        else:raise AssertionError('corrupt incoming image accepted')
    finally:dist.destroy_process_group()


class Migration(unittest.TestCase):
    def test_transient_mode(self):
        from .. import rlinf_compact_control as cc
        name=variants.CALIBRATE
        self.assertIn(name,cc.PROFILE)
        self.assertIn(name,variants.BALANCE)
        self.assertNotIn(name,variants.LAG)
        self.assertTrue(terminal.applies(name))
        self.assertTrue(cc.valid_cycles(name,1))
        self.assertFalse(cc.valid_cycles(name,2))

    @unittest.skipUnless(os.environ.get('WEAVER_ALIGN_TEST_FSDP')=='1','original Linux site')
    def test_switch(self):
        with tempfile.TemporaryDirectory()as tmp:
            torch.multiprocessing.spawn(run_rank,args=((Path(tmp).resolve()/'test').as_uri(),),nprocs=4)
