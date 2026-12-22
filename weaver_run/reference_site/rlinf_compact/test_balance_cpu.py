"""CPU reference for the same-Adam four-rank compactor."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import os

import torch
import torch.distributed as dist
from . import balance as b
from .compact import _select


def fixture(rank, n, rows=128):
    ids=torch.arange(rows) + 10000*rank
    mask=(torch.arange(rows)[:,None]<n) & (torch.arange(8)[None,:] <= ids[:,None]%8)
    return dict(loss_mask=mask,loss_mask_ratio=torch.ones(rows,8)*(rank+1),
                advantages=ids[:,None].repeat(1,8).float(),
                prev_logprobs=ids[:,None].repeat(1,56).float(),
                versions=torch.full((rows,56),7.),
                forward_inputs={'ids':ids,'pix':ids[:,None,None].repeat(1,7,3).bfloat16(),
                                'bool':mask[:,:3],'half':ids.half()},
                ignored=None)


def run_rank(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=path,rank=rank,world_size=4)
    who=SimpleNamespace(_rank=rank,_dp_group=dist.group.WORLD,device='cpu')
    try:
        for counts in ([128,42,31,2],[101,101,16,1],[42,16,13,8],[112,112,112,0],
                       [30,33,40,34],[17,31,12,9],[0]*4,[0,0,0,120]):
            batch=fixture(rank,counts[rank])
            sel=torch.arange(counts[rank])
            packed,info=b.pack(who,batch,sel,counts)
            width,moves=b.plan(counts)
            assert len(packed['advantages'])==32*width
            ids=packed['forward_inputs']['ids']
            live=packed['loss_mask'].any(-1)
            assert not packed['advantages'][~live].any()
            assert (packed['loss_mask_ratio'][~live]==1.).all()
            assert torch.equal(ids[live],packed['advantages'][live,0].long())
            assert torch.equal(ids[live],packed['prev_logprobs'][live,0].long())
            assert torch.equal(ids[live].bfloat16(),packed['forward_inputs']['pix'][live,0,1])
            assert torch.equal(packed['loss_mask'][live,:3],packed['forward_inputs']['bool'][live])
            orig=[r*10000+j for r,n in enumerate(counts)for j in range(n)]
            owners=[None]*4
            dist.all_gather_object(owners,(ids[live].tolist(),info))
            assert sorted(v for entries,_ in owners for v in entries)==orig
            recs=[r for _,r in owners]
            b.verify(recs,counts,32*width)
            if moves:
                src,dst,num=moves[0]
                recs[dst]['received'][0]['sha256']='bad'
                try:b.verify(recs,counts,32*width)
                except ValueError:pass
                else:raise AssertionError('missed a tampered transfer')
    finally:
        dist.destroy_process_group()


class Balance(TestCase):
    def test_plan(self):
        for counts in product((0,1,31,32,33,63,160,4096),repeat=4):
            width,moves=b.plan(counts)
            self.assertEqual(width,max(1,(sum(counts)+127)//128))
            target=list(counts)
            for src,dst,n in moves:
                self.assertNotEqual(src,dst)
                self.assertGreater(n,0)
                target[src]-=n
                target[dst]+=n
            self.assertLessEqual(max(target),32*width)
            self.assertGreaterEqual(min(target),0)
            self.assertEqual(sum(n for _,_,n in moves),sum(max(0,x-32*width) for x in counts))
        for invalid in ([0],[-1,2,3,4],[4097]*4,[True,2,3,4]):
            with self.assertRaises(ValueError):b.plan(invalid)

    def test_wire_and_offset(self):
        fixture_in=fixture(1,96)
        dest=fixture(2,0)
        chosen=torch.tensor([9,11,32,47,57,62,64])
        block=b.encode(fixture_in,chosen)
        dirty=torch.zeros(len(block)+3,dtype=torch.uint8)
        dirty[3:]=block
        self.assertEqual(len(block),7*b.schema(fixture_in)[0])
        b.decode(dest,31,7,dirty[3:])
        result=b.encode(dest,torch.arange(31,38))
        self.assertTrue(torch.equal(block,result))
        self.assertNotEqual(b.schema(_select(fixture_in,chosen,128))[0],0)
        with self.assertRaises(ValueError):b.decode(dest,30,7,block[:-1])
        with self.assertRaises(ValueError):b.schema(dict(fixture_in,bad='text'))

    def test_migration_preserves_objective(self):
        counts=[101,118,1,16]
        width,moves=b.plan(counts)
        batches=[fixture(i,c)for i,c in enumerate(counts)]
        def gradient(items):
            p=torch.tensor(0.,requires_grad=True,dtype=torch.float64)
            for x in items:
                y=x['advantages'].double()*x['loss_mask']/x['loss_mask_ratio']
                (y.sum()*p/(4096*4*8)).backward()
            return p.grad
        base=gradient(batches)
        routed=[fixture(i,0) for i in range(4)]
        for j,x in enumerate(batches):
            n=min(counts[j],32*width)
            b.decode(routed[j],0,n,b.encode(x,torch.arange(n)))
        for src,dst,start,stop,receive in b.routes(counts):
            b.decode(routed[dst],receive,stop-start,b.encode(batches[src],torch.arange(start,stop)))
        self.assertTrue(torch.allclose(gradient(routed),base,rtol=1e-12,atol=1e-12))

    def test_four_gloo(self):
        if not dist.is_gloo_available() or os.name=='nt' and not os.getenv('WEAVER_BALANCE_GLOO'):
            self.skipTest('distributed integration runs on the original Linux host')
        with TemporaryDirectory() as folder:
            torch.multiprocessing.spawn(run_rank,args=((Path(folder).resolve()/'dist').as_uri(),),nprocs=4)
