"""Fixed actor width during overlap, independent of the D8 cost estimate."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as S
import json
import os
import unittest
from unittest.mock import patch
from . import actor_lane as lane,coexist,pace,slack,variants as v


class FixedWidth(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name).resolve()/'train1'
        self.path=self.root/'timeline'
        self.path.mkdir(parents=True)
        (self.root/'lag_runner').mkdir()

    def test_fixed_is_not_forecast_or_infer_pacing(self):
        mode='spatial10-seed-prefetch4-mps-live-balance-fixed56-sgo-export'
        self.assertEqual(v.FIXED56,mode)
        self.assertIn(mode,v.SHARE.keys()&v.BALANCE&v.LIVE&v.MPS&v.EXPORT.keys())
        self.assertNotIn(mode,v.PACED|v.FORECAST|set(v.ACTOR_FEEDBACK)|v.TRACES|v.PAIR_MPS|set(v.REDIRECT))
        self.assertIn(mode,v.ACTOR_LANES)
        self.assertEqual(v.ACTOR_LANES-set(v.ACTOR_FEEDBACK),{mode})
        self.assertEqual(v.SHARE[mode],(100,100))
        self.assertEqual(v.protocol(mode),v.PREFETCH)
        self.assertEqual(v.sharding(mode),'shard_grad_op')
        worker=S(_rank=0,cfg=S(runner=S(logger=S(log_path=str(self.root/'results')))))
        with patch.dict(os.environ,{'WEAVER_SHARE_ROOT':str(self.path),coexist.CAP:'100'}),\
             patch.object(lane,'Control')as control:
            x=coexist.Recorder(worker,'infer',mode)
            self.assertIsNone(x.control)
            self.assertIsNone(x.actor_control)
            x=coexist.Recorder(worker,'actor',mode)
            control.assert_called_once_with(worker,self.path,0,True,paired=False,reclaim=False,fixed=True,skew=False)
            self.assertIs(x.actor_control,control.return_value)

    def test_only_inner_micros_and_never_after_local_completion(self):
        for step in (8,9):
            for done in (False,True):
                for n in (2,3,32,128):
                    for idx in range(n):
                        eligible=step==8 and 0<idx<n-1
                        rec=lane.fixed_rule(step,3,idx,n,done if eligible else False,510)
                        self.assertEqual(rec['selected'],56 if eligible and not done else 78)
                        self.assertEqual(rec['inner'],eligible)
                        self.assertEqual(rec['peer'],None)
        for bad in ((8,2,32,32,False),(8,0,0,32,True),(9,0,1,32,True),(8,4,2,32,False),(8,0,1,32,'yes')):
            with self.assertRaises(ValueError):lane.fixed_rule(*bad,1)

    def test_only_read_marker_existence_and_never_parse_partial_file(self):
        c=object.__new__(lane.Control)
        c.root=self.path;c.rank=2;c.fixed=True;c.prior=False
        c.model_key=None;c.preparation_ns=18
        with patch.object(pace,'_get',side_effect=AssertionError),\
             patch.object(slack,'load',side_effect=AssertionError):
            self.assertEqual(c.choose(8,0,0,9)['rule']['selected'],78)
            self.assertEqual(c.choose(8,0,1,9)['rule']['selected'],56)
            (self.root/'lag_runner'/'worker-3-9.json').write_text('{')
            self.assertEqual(c.choose(8,0,2,9)['rule']['selected'],56)
            (self.root/'lag_runner'/'worker-2-9.json').write_text('{')
            self.assertEqual(c.choose(8,0,3,9)['rule']['selected'],78)
            self.assertEqual(c.choose(9,0,1,9)['rule']['selected'],78)
        for kw in (dict(apply=False),dict(apply=True,paired=True),dict(apply=True,reclaim=True)):
            with self.assertRaises(ValueError):lane.Control(None,None,0,fixed=True,**kw)

    def make_receipts(self):
        rows={}
        for r in range(4):
            p=self.root/'lag_runner'/f'worker-{r}-9.json'
            p.write_text(json.dumps(dict(step=9,rank=r,role='worker',end_ns=1750)),encoding='utf8')
            rr=rows[f'actor{r}.jsonl']=[]
            rows[f'infer{r}.jsonl']=[dict(step=8+j//1024,source=r,end_ns=j//2+1)for j in range(2048)]
            for j in range(64):
                step=8+j//32;u=j//8%4;i=j%8;stamp=100*j+10
                rec=lane.fixed_rule(step,u,i,8,step==8 and 0<i<7 and stamp>=1750,stamp)
                tag=dict(rule=rec,bound=rec['selected'],model_key=None,preparation_ns=12 if not j else 0,
                        lookup_ns=2,observed=dict(forward=[True],backward=[True],sync_gradients=[i==7]),
                        restored=True,allocated_bytes=4,reserved_bytes=6)
                rr.append(dict(seq=j,step=step,update=u,micro=i,last=i==7,actor_lane=tag,
                               start_ns=stamp+2,end_ns=stamp+10))
        return rows

    def test_independent_replay_rejects_fake_timing_and_dynamic_intervention(self):
        rows=self.make_receipts()
        def verify():
            with patch.object(slack,'confirm',side_effect=AssertionError):
                return lane.verify(self.path,lambda p:rows[p.name],True,fixed=True)
        report=verify()
        self.assertEqual(report['policy'],'fixed56_until_local_D9_end')
        self.assertEqual([r['limited']for r in report['ranks']],[13]*4)
        for bad in ('early','reentry','infer','publish','width','late','model'):
            rows=self.make_receipts()
            a=rows['actor2.jsonl']
            if bad in ('early','reentry'):
                j=1 if bad=='early'else 21
                t=a[j]['actor_lane']
                t['rule']=lane.fixed_rule(8,j//8,j%8,8,bad=='early',j*100+10)
                t['bound']=t['rule']['selected']
            if bad=='infer':rows['infer2.jsonl'][1030]['gate']={}
            if bad=='publish':a[1]['publish']={}
            if bad=='width':a[8]['actor_lane']['bound']=56
            if bad=='late':(self.root/'lag_runner'/'worker-2-9.json').write_text(json.dumps(
                    dict(step=9,rank=2,role='worker',end_ns=5000)))
            if bad=='model':a[3]['actor_lane']['model_key']='other'
            with self.subTest(bad=bad),self.assertRaises(ValueError):verify()
