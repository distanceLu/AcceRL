"""No-GPU tests for the disposable backward repeatability diagnostic."""
import json
import os
from datetime import timedelta
from tempfile import TemporaryDirectory
import unittest
import torch
import torch.distributed as dist
from torch.nn import functional as F
from . import repeat
from .test_align_cpu import ToyActor, _batches
from . import variants, terminal
from .. import rlinf_compact_control as control


def _worker(rank,path):
    torch.set_num_threads(1)
    store=dist.FileStore(path,4)
    dist.init_process_group('gloo',store=store,rank=rank,world_size=4,timeout=timedelta(seconds=100))
    try:
        actor=ToyActor(torch.bfloat16,distributed=True)
        _,packed,_=_batches(torch.bfloat16,rank)
        events=[]
        repeat.probe(actor,packed,actor.train,events.append,rows=16)
        item=events[-1]
        assert item['restored'] and item['rank']==rank
        assert all(x['gradient']['differing']==0 for x in item['pairs'].values())
        assert item['pairs']['aa']['logprobs']['count']==7*item['phases']['a1']['valid_actions']
        assert all(v['step'].item()==1 for v in actor.optimizer.state.values())
        # The strict variant must replay a full update, including one rank with
        # no effective rows and a real all-gather/reduce-scatter path.
        dense,_,_=_batches(torch.bfloat16,rank)
        strict=[]
        repeat.probe(actor,dense,actor.train,strict.append,rows=16,strict_update=True)
        assert strict[-1]['pairs']['bb']['gradient']['differing']==0
        assert strict[-1]['pairs']['bb']['update']['differing']==0
        assert strict[-1]['phases']['b1']['micro_batches']==4
        actor.real_step(packed)
        assert all(v['step'].item()==2 for v in actor.optimizer.state.values())
    finally:
        dist.destroy_process_group()


class Repeat(unittest.TestCase):
    def setUp(self):
        n=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,n)
        torch.set_num_threads(1)

    def test_real_output_and_gradient_not_modified(self):
        gen=torch.Generator().manual_seed(22)
        tensors=[torch.randn(1,32,4,128,generator=gen,requires_grad=True)for _ in range(3)]
        mask=torch.ones(1,1,4,4,dtype=torch.bool).tril()
        dy=torch.randn(1,32,4,128,generator=gen)
        source=F.scaled_dot_product_attention
        ref=source(*tensors,attn_mask=mask)
        expected=torch.autograd.grad(ref,tensors,dy)
        trace=repeat.Attention(True)
        with trace.watch():
            v=F.scaled_dot_product_attention(*tensors,attn_mask=mask)
            grad=torch.autograd.grad(v,tensors,dy)
        self.assertIs(F.scaled_dot_product_attention,source)
        self.assertTrue(torch.equal(v,ref))
        self.assertTrue(all(torch.equal(x,y)for x,y in zip(grad,expected)))
        info=trace.isolated()
        self.assertEqual(set(info),{'language'})
        self.assertEqual(info['language']['native']['output']['differing'],0)
        self.assertEqual(info['language']['native']['versus_capture']['differing'],0)
        self.assertEqual(info['language']['native']['dq']['differing'],0)
        self.assertIn('strict',info['language'])
        self.assertIn('math',info['language'])
        self.assertFalse(trace.saved)
        json.dumps(info,allow_nan=False)

    def test_restore_flags_and_inputs(self):
        a=ToyActor()
        _,packed,_=_batches(torch.float32)
        old=repeat.flags()
        params=[p.detach().clone()for p in a.model.parameters()]
        rng=torch.get_rng_state()
        out=[]
        repeat.probe(a,packed,a.train,out.append,rows=16)
        self.assertEqual(repeat.flags(),old)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(p.grad is None and torch.equal(p,q) for p,q in zip(a.model.parameters(),params)))
        self.assertEqual(a.model.calls.item(),0)
        self.assertTrue(all(v['forward_inputs']['tokens'].ndim==3 for v in packed))
        record=out[-1]
        self.assertEqual(record['event'],'backward_repeat')
        self.assertEqual(set(record['pairs']),{'aa','bb','ab','return'})
        self.assertEqual(len(record['phases']),5)
        for v in record['pairs'].values():
            self.assertEqual(v['gradient']['differing'],0)
            self.assertEqual(v['logprobs']['differing'],0)
        self.assertTrue(all(v['step']==1 for v in a.optimizer.state.values()))
        self.assertTrue(record['restored'])
        self.assertTrue(all(t[0]==16 for t in a.traces))
        json.dumps(record,allow_nan=False)
        # Exercise the production reader with its full layout and S7 counters.
        events=json.loads(json.dumps(out))
        rec=events[-1]
        rec['optimizer_before']=rec['optimizer_after']=[28]*36
        for v in rec['pairs'].values():v['gradient']['count']=7541237184
        control.verify_repeat(events,variants.REPEAT)
        with self.assertRaises(ValueError):control.verify_repeat(events,variants.FRESH)
        rec['optimizer_after']=[29]*36
        with self.assertRaises(ValueError):control.verify_repeat(events,variants.REPEAT)

    def test_failure_restores_process(self):
        a=ToyActor()
        _,packed,_=_batches(torch.float32)
        source=F.scaled_dot_product_attention
        old=repeat.flags()
        def fail(**kw):
            if len(a.traces)==4:raise RuntimeError('injected')
            a.train(**kw)
        with self.assertRaisesRegex(RuntimeError,'injected'):
            repeat.probe(a,packed,fail,lambda event:None,rows=16)
        self.assertEqual(old,repeat.flags())
        self.assertIs(source,F.scaled_dot_product_attention)
        self.assertEqual(a.model.calls.item(),0)
        self.assertTrue(all(p.grad is None for p in a.model.parameters()))

    def test_diagnostic_is_transient_and_isolated(self):
        m=variants.REPEAT
        self.assertIn(m,control.PROFILE)
        self.assertIn(m,variants.END_FRAME)
        self.assertTrue(terminal.applies(m))
        self.assertNotIn(m,variants.LAG)
        self.assertNotIn(m,variants.BALANCE)
        self.assertFalse(control.valid_cycles(m,2))
        self.assertTrue(control.valid_cycles(m,1))

    def test_strict_update_covers_all_microbatches_and_rounded_adam(self):
        m=variants.STRICT
        self.assertIn(m,control.PROFILE)
        self.assertIn(m,variants.END_FRAME)
        self.assertTrue(terminal.applies(m))
        self.assertNotIn(m,variants.LAG)
        self.assertNotIn(m,variants.BALANCE)
        a=ToyActor(torch.bfloat16)
        dense,_,_=_batches(torch.bfloat16)
        events=[]
        initial=repeat.flags()
        before=[p.detach().clone()for p in a.model.parameters()]
        repeat.probe(a,dense,a.train,events.append,rows=16,strict_update=True)
        self.assertEqual(repeat.flags(),initial)
        record=events[-1]
        self.assertEqual(record['scope'],'strict_update')
        self.assertEqual(len(a.traces),5*len(dense))
        self.assertTrue(all(x['micro_batches']==len(dense)for x in record['phases'].values()))
        self.assertEqual(record['phases']['b1']['flags'],(True,False))
        self.assertEqual(record['phases']['a3']['flags'],initial)
        self.assertEqual(record['pairs']['bb']['update']['differing'],0)
        self.assertEqual(record['pairs']['return']['gradient']['differing'],0)
        self.assertTrue(all(torch.equal(p,q)for p,q in zip(before,a.model.parameters())))
        self.assertTrue(all(v['step'].item()==1 for v in a.optimizer.state.values()))
        self.assertTrue(all(p.grad is None for p in a.model.parameters()))
        json.dumps(record,allow_nan=False)
        sample=json.loads(json.dumps(events))
        payload=sample[-1]
        payload.update(optimizer_before=[28]*36,optimizer_after=[28]*36,workspace=':4096:8')
        for v in payload['pairs'].values():
            v['gradient']['count']=v['update']['count']=7541237184
        sample.insert(0,dict(event='batch',index=0,micro_batches=4))
        control.verify_repeat(sample,variants.STRICT)
        with self.assertRaises(ValueError):control.verify_repeat(sample,variants.REPEAT)
        sample[0]['micro_batches']=37
        with self.assertRaises(ValueError):control.verify_repeat(sample,variants.STRICT)
        a.real_step(dense)
        self.assertTrue(all(v['step'].item()==2 for v in a.optimizer.state.values()))

    @unittest.skipUnless(os.environ.get('WEAVER_ALIGN_TEST_FSDP')=='1','four-rank CPU test')
    def test_four_rank_replay(self):
        with TemporaryDirectory()as tmp:
            torch.multiprocessing.start_processes(_worker,args=(os.path.join(tmp,'replay-store'),),
                    nprocs=4,start_method='fork'if os.name=='posix'else 'spawn')

if __name__=='__main__':
    unittest.main()
