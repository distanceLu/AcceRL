"""No future outcomes, GPU clocks, or test-set labels required by the guard."""
import copy
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
from . import slack as s,pace as p,variants as v


def write(path,rows):
    path.parent.mkdir(exist_ok=True)
    with path.open('w',encoding='ascii')as f:
        for x in rows:f.write(json.dumps(x)+'\n')


def fixture(root,seed):
    plan=s.route(seed)
    paths=[]
    for rank,z in enumerate(plan):
        draws=[dict(cycle=i//32+1,rank=rank,wave=(i//2)%16,group=i%2,task_id=q//50,trial_id=q%50,
                    first_success=[8*(1+(i+rank)%64)]*8)for i,q in enumerate(z)]
        paths.append(draws)
        write(root.parent/'groups'/f'env{rank}.jsonl',draws)
        write(root.parent/'lag_runner'/f'worker-{rank}-8.json',[
              dict(start_ns=0,end_ns=1024000000000,rank=rank,step=8,version=7)])
        write(root/f'infer{rank}.jsonl',[dict(step=8,seq=i,source=rank,active=8,predict_ns=400000000,
              start_ns=1000000000*i,end_ns=1000000000*i+999999999)for i in range(1024)])
        write(root.parent/'seeded_rollout'/f'rank{rank}.jsonl',[dict(seed=seed)])
    return plan,paths


class Slack(TestCase):
    def test_independent_seed(self):
        self.assertIn(v.GUARDED_PACE,v.PACED)
        self.assertNotIn(v.GUARDED_PACE,v.TRACES)
        self.assertNotIn(v.GUARDED_PACE,v.RESIDENT)
        np.random.seed(501)
        before=np.random.get_state()
        self.assertEqual(s.route(401)[0][:4],[214,346,104,192])
        for a,b in zip(before,np.random.get_state()):np.testing.assert_equal(a,b)
        self.assertEqual(s.survival([0,8,9,16,17,512,1,2])[:4],[8,5,3,2])

    def test_no_future_results(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()/'timeline'
            plan,draws=fixture(root,503)
            old=s.load(root,plan)
            # Even a malformed future log suffix cannot affect the outcome.
            w=root.parent/'groups/env0.jsonl'
            write(w,draws[0][:32])
            with w.open('a')as f:f.write('future record not yet available')
            self.assertEqual(old,s.load(root,plan))
            fresh=copy.deepcopy(draws[0])
            for x in fresh[32:]:x['first_success']=[0]*8
            write(w,fresh)
            self.assertEqual(old,s.load(root,plan))
            fresh[0]['trial_id']+=1
            write(w,fresh)
            with self.assertRaisesRegex(ValueError,'plan'):s.load(root,plan)
            self.assertEqual(old[1]['fixed_s'],.6)
            self.assertEqual(old[1]['row_s'],.05)
            for curve in old[0]:
                self.assertEqual(len(curve),1025)
                self.assertEqual(curve[-1],0)
                self.assertTrue(all(x>y for x,y in zip(curve,curve[1:])))

    def test_protect_last_rank_and_stale_peers(self):
        curve=[[float(1024-i)for i in range(1025)]for _ in range(4)]
        def choose(idx=180,seq=102,t=10,n=32,base=24):
            return s.assess(curve,dict(average_s=1024),1,idx,2,base,dict(n=n),
                           [None,dict(stamp=0,seq=seq),None],int(t*1e9),p.MAX_AGE)
        self.assertEqual(choose()[0],24)
        self.assertEqual(choose(t=46)[0],78)
        self.assertEqual(choose(idx=120)[0],78)
        self.assertEqual(choose(idx=121)[0],24)
        self.assertEqual(choose(idx=99)[0],78)
        self.assertEqual(choose(base=78),(78,None))

    def test_d8_seal_and_timing(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()/'timeline'
            plan,draws=fixture(root,607)
            workers=[]
            for r in range(4):
                z=s.Protect(root,r,607)
                with self.assertRaisesRegex(ValueError,'late'):z.prepare(1)
                with patch.object(s.time,'monotonic_ns',side_effect=[100,115]):
                    z.prepare(0)
                z.prepare(1)
                workers.append([{}]*1024+[dict(start_ns=99,gate={'stamp':130})])
            curves,model,times=s.confirm(root,workers)
            self.assertEqual((curves,model),s.load(root,plan))
            self.assertEqual(times,[15/1e9]*4)
            workers[1][-1]['gate']['stamp']=105
            with self.assertRaisesRegex(ValueError,'too late'):s.confirm(root,workers)
            workers[1][-1]['gate']['stamp']=130
            draws[2][-1]['trial_id']+=1
            write(root.parent/'groups/env2.jsonl',draws[2])
            with self.assertRaisesRegex(ValueError,'forecast'):s.confirm(root,workers)

    def test_all_decisions_and_auditable_vetoes(self):
        self._check_decisions(False)

    def test_two_bank_replay_rejects_swapped_requests(self):
        self._check_decisions(True)

    def _check_decisions(self,paired):
        from . import interleave
        order=interleave.plan() if paired else [divmod(i,64)for i in range(1024)]
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()/'timeline'
            fixture(root,401)
            data={};workers=[];marks={};recs=[]
            for r in range(4):
                v=p.Feedback(root,r,paired=paired);v.protector=s.Protect(root,r,401,paired=paired)
                v.lanes=NS(run=lambda k,f:(f(),k))
                data[f'actor{r}.jsonl']=[]
                rows=data[f'infer{r}.jsonl']=s.prefix(root/f'infer{r}.jsonl',1024)
                for j,x in enumerate(rows):
                    x.update(wave=order[j][0],chunk=order[j][1])
                    v.finish(x)
                workers.append(v)
                recs.append(NS(output=root/'tmp',rank=r,index=0))
            def put(root,role,r,v):marks[role,r]=v
            def get(root,role,r):return marks.get((role,r))
            now=1024*10**9
            def timer():
                nonlocal now
                now+=10000
                return now
            with patch.object(p,'_emit',put),patch.object(p,'_get',get),patch.object(p.time,'monotonic_ns',timer):
                starts=list(range(0,768,12))+list(range(768,1024,4))
                for i in range(1024):
                    if i in starts:
                        j=starts.index(i)
                        for rec in recs:
                            rec.index=j
                            msg=p.actor(rec,j//32,j%32,32)
                            data[f'actor{rec.rank}.jsonl'].append(dict(step=8,seq=rec.index,publish=msg,
                              update=j//32,micro=j%32,start_ns=timer()))
                    for r,v in enumerate(workers):
                        begin=timer()
                        _,g=v.run(*order[i],2,lambda:2)
                        end=timer()
                        row=dict(step=9,seq=1024+i,source=r,wave=order[i][0],chunk=order[i][1],start_ns=begin,
                                 end_ns=end,gate=g,active=2,predict_ns=end-begin)
                        data[f'infer{r}.jsonl'].append(row)
                        v.finish(row)
            read=lambda path:data[path.name]
            report=p.verify(root,read,protect=True,paired=paired)
            self.assertTrue(report['valid'])
            self.assertEqual(report['forecast']['groups'],128)
            if paired:
                self.assertTrue(report['forecast']['interleaved'])
                row=data['infer0.jsonl'][1]
                row.update(wave=0,chunk=1)
                with self.assertRaisesRegex(ValueError,'bank ordering'):
                    p.verify(root,read,protect=True,paired=True)
                row.update(wave=1,chunk=0)
            rec=next(y['gate']for z in data.values()for y in z if y.get('gate',{}).get('screen'))
            rec['screen']['slack_s']+=1
            with self.assertRaisesRegex(ValueError,'slack decision'):p.verify(root,read,protect=True,paired=paired)

    def test_live_reader(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()/'timeline'
            fixture(root,401)
            w=p.Feedback(root,1)
            w.protector=s.Protect(root,1,401)
            w.price=p.prices(list(range(1024)))
            w.lanes=NS(run=lambda k,f:(f(),k))
            def snapshot(root,role,r):
                if role=='actor':return dict(n=32,progress=0,stamp=1)
                return dict(seq=180,progress=.01,stamp=1)
            with patch.object(p,'_get',snapshot),patch.object(p.time,'monotonic_ns',side_effect=range(20,1000)):
                w.run(0,0,4,lambda:0)
                _,denied=w.run(1,0,3,lambda:111)
                out,go=w.run(12,0,3,lambda:999)
                self.assertEqual((out,go['bound'],denied['bound']),(999,24,78))
                self.assertEqual(denied['screen']['proposed'],24)
                self.assertFalse(denied['screen']['allowed'])
                self.assertTrue(go['screen']['allowed'])
