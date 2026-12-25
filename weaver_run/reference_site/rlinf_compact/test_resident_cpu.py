"""Same balanced rows and no_sync boundaries on both four-rank CPU FSDP1 strategies."""
from datetime import timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import torch
import torch.distributed as dist
from . import align,balance,compact,variants
from .test_align_cpu import ToyActor
from .test_migration_cpu import batch


def run(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=path,world_size=4,rank=rank,timeout=timedelta(seconds=100))
    try:
        shots=[]
        for strategy in ('FULL_SHARD','SHARD_GRAD_OP'):
            actor=ToyActor(torch.bfloat16,distributed=True,strategy=strategy)
            actor._dp_group=dist.group.WORLD
            actor.device='cpu'
            assert actor.model.sharding_strategy.name==strategy
            results=[]
            for counts in ([105,41,13,0],[0,39,17,94]):
                z,_=balance.pack(actor,batch(rank,counts[rank]),torch.arange(counts[rank]),counts)
                n=len(z['loss_mask'])
                assert n==64
                actor.optimizer.zero_grad(set_to_none=True)
                for i in range(0,n,32):
                    x=compact._select(z,torch.arange(i,i+32),n)
                    actor.train(micro_batch=align._containers(x),metrics={},is_last=i+32==n,global_batch_rows=4096)
                norm=actor.clip(actor.model)
                grad=[t.grad.detach().clone()for t in actor.model.parameters()]
                actor.optimizer.step()
                param=[t.detach().clone()for t in actor.model.parameters()]
                results.append((norm,grad,param))
            assert actor.traces==[(4096,False),(4096,True)]*2
            assert all(int(z['step'])==3 for z in actor.optimizer.state.values())
            shots.append(results)
        for lhs,rhs in zip(*shots):
            assert lhs[0]==rhs[0]
            for g,h in zip(lhs[1]+lhs[2],rhs[1]+rhs[2]):
                torch.testing.assert_close(g,h,rtol=0,atol=0)
        if rank==0:print('FSDP1 balanced four-rank CPU control: two AdamW updates, both strategies matched',flush=True)
    finally:
        dist.destroy_process_group()


class Resident(TestCase):
    def test_only_explicit_modes(self):
        from .. import rlinf_compact_control as control
        self.assertEqual(set(variants.RESIDENT),{m for m in variants.LAG if m.endswith('-sgo-export')})
        for m in variants.LAG:
            change=m in variants.RESIDENT
            self.assertEqual(control.MODES[m][1]=='shard_grad_op',change)
            if change:
                ref=variants.RESIDENT[m]
                self.assertIn(m,variants.EXPORT)
                self.assertEqual(m in variants.SERIES,m in variants.SPAN)
                self.assertEqual(variants.EXPERIMENTS[ref],variants.EXPERIMENTS[m])
                self.assertEqual(variants.SHARE.get(m),variants.SHARE.get(ref))
                self.assertEqual(m in variants.TRACES,ref in variants.TRACES)
                self.assertEqual(m in variants.PACED,ref in variants.PACED)
                self.assertEqual(control.valid_cycles(m,2),True)
                self.assertEqual(control.valid_cycles(m,4),m in variants.SPAN)
                self.assertEqual(control.valid_cycles(m,6),m in variants.SPAN)

    @skipUnless(os.environ.get('WEAVER_ALIGN_TEST_FSDP')=='1','opt-in original-site CPU FSDP test')
    def test_two_updates(self):
        with TemporaryDirectory()as tmp:
            torch.multiprocessing.spawn(run,args=((Path(tmp).resolve()/'init').as_uri(),),nprocs=4)
