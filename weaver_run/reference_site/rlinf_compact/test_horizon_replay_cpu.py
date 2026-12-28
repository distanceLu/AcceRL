"""A bounded CPU-only contract test, with a logical clock and stub streams.

The real RNG routing, progress selectors, cohort seals and replay all run.
No inference or training times are estimated by this test.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch

from . import horizon as h,interleave,pace


class FakeStreams:
    streams={24:None,48:None}
    def run(self,sm,call):return call(),sm


class Clock:
    def __init__(self):self.ns=10**12
    def __call__(self):
        self.ns+=1000
        return self.ns


def encoded(z):
    return json.dumps(z,allow_nan=False,separators=(',',':'))+'\n'


def simulate(w,enabled,seed=401,end=13,*,refresh=False,windows=None):
    def alone(s):
        return (refresh and s==11) or (windows is not None and s not in windows)
    t=w/'timeline'
    for name in ('timeline','groups','seeded_rollout','lag_runner'):(w/name).mkdir()
    log={};messages={};clock=Clock()
    def emit(folder,role,r,x):messages[folder,role,r]=x
    def get(folder,role,r):return messages.get((folder,role,r))
    def save(k,data):(w/k).write_text(''.join(map(encoded,data)),encoding='utf8')
    def span(key,r,s,start,stop):
        x=dict(role=key,rank=r,step=s,start_ns=start,end_ns=stop,version=s-1 if key=='actor'or alone(s)else max(7,s-2))
        (w/f'lag_runner/{key}-{r}-{s}.json').write_text(encoded(x))
    def complete(s):
        for r in range(4):
            plan=h.plan(seed,max(9,s))[r][0:32 if s==8 else 64][-32:]
            groups=[dict(cycle=s-7,rank=r,wave=g//2,group=g%2,task_id=idx//50,trial_id=idx%50,
                         first_success=[(32+((idx+r+k)*11)%350)if (k+g)%4 else 0 for k in range(8)])
                    for g,idx in enumerate(plan)]
            with (w/f'groups/env{r}.jsonl').open('a',encoding='utf8')as f:f.writelines(map(encoded,groups))
            with (w/f'seeded_rollout/rank{r}.jsonl').open('a',encoding='utf8')as f:f.write(encoded(dict(step=s,seed=seed)))
            for role in ('actor','infer'):save(f'timeline/{role}{r}.jsonl',log[f'{role}{r}.jsonl'])
    order=interleave.plan()
    with ExitStack()as stack:
        stack.enter_context(patch.object(h.time,'monotonic_ns',clock))
        stack.enter_context(patch.object(pace,'Streams',FakeStreams))
        stack.enter_context(patch.object(pace,'_emit',emit))
        stack.enter_context(patch.object(pace,'_get',get))
        act=[];inf=[]
        for r in range(4):
            log[f'infer{r}.jsonl']=[];log[f'actor{r}.jsonl']=[]
            a=object.__new__(h.Actor)
            a.root=t;a.rank=r;a.end=end;a.current=7;a.seed=seed;a.enabled=enabled
            a.previous_width=78;a.preparation_ns=1;a.refresh=refresh;a.adaptive=windows is not None
            act.append(a)
            inf.append(h.Rollout(t,r,seed,end,refresh=refresh,adaptive=windows is not None))

        def infer(s,r,j):
            seq=(s-8)*1024+j
            wave,chunk=order[j]
            z=dict(seq=seq,source=r,step=s,wave=wave,chunk=chunk,active=max(1,16-chunk//4),start_ns=clock())
            if s>8:
                _,gate=inf[r].run(wave,chunk,z['active'],lambda:None)
                if gate is not None:z['gate']=gate
            z['end_ns']=clock()
            z['predict_ns']=z['end_ns']-z['start_ns']
            inf[r].finish(z)
            log[f'infer{r}.jsonl'].append(z)

        def actor(s,r,k,n):
            u,i=divmod(k,n)
            rows=log[f'actor{r}.jsonl'];seq=len(rows);a=act[r]
            rec=Box(rank=r,index=seq)
            note=a.choose(s,u,i,n)
            sm=note['rule']['selected']
            last=i==n-1
            z=dict(seq=seq,step=s,update=u,micro=i,last=last,actor_lane=note)
            if a.rules is not None:z['publish']=a.publish(rec,u,i,n,sm)
            z['start_ns']=clock()
            c=None
            if sm!=a.previous_width:
                c=dict(previous=a.previous_width,selected=sm,reserved=20,allocated=10,free=40,reclaimed=False,
                       after_reserved=20,after_allocated=10,elapsed_ns=1)
            a.previous_width=sm
            note.update(cache=c,bound=sm,restored=True,allocated_bytes=10,reserved_bytes=20,
                        observed=dict(forward=[True],backward=[True],sync_gradients=[last]))
            clock.ns+=(50000 if sm==56 else 20000)
            z['end_ns']=clock()
            rows.append(z)
            if a.rules is not None and u==3 and last:
                rec.index+=1
                a.publish(rec,3,n,n)

        start=clock()
        for j in range(1024):
            clock.ns+=10**6
            for r in range(4):infer(8,r,j)
        for r in range(4):span('worker',r,8,start,clock())
        complete(8)
        for s in range(8,end):
            n={8:25,9:24,10:31,11:18,12:26}[s]
            start=clock()
            if alone(s+1):
                for k in range(4*n):
                    for r in range(4):actor(s,r,k,n)
                for r in range(4):span('actor',r,s,start,clock())
                start=clock()
                for j in range(1024):
                    clock.ns+=10**6
                    for r in range(4):infer(s+1,r,j)
                for r in range(4):span('worker',r,s+1,start,clock())
                complete(s+1)
                continue
            for j in range(1024):
                clock.ns+=10**6
                for r in range(4):infer(s+1,r,j)
                for r in range(4):
                    if j%(7+r//2)==0 and j//(7+r//2)<4*n:
                        actor(s,r,j//(7+r//2),n)
            for r in range(4):
                span('actor',r,s,start,clock())
                span('worker',r,s+1,start,clock())
            complete(s+1)
        for k in range(84):
            for r in range(4):actor(end,r,k,21)
        for r in range(4):save(f'timeline/actor{r}.jsonl',log[f'actor{r}.jsonl'])
    return log


class MultiWindow(unittest.TestCase):
    @unittest.skipUnless(os.getenv('WEAVER_SPAN_REPLAY')=='1','bounded original-site replay')
    def test_six_rewards_and_replay_with_tampering(self):
        for enabled in (False,True):
            with TemporaryDirectory()as td:
                w=Path(td).resolve()
                logs=simulate(w,enabled)
                def read(p):
                    if p.parent==w/'timeline':return logs[p.name]
                    return [json.loads(t)for t in p.read_bytes().splitlines()]
                def verify():return h.evidence(w/'timeline',read,enabled)
                report=verify()
                self.assertEqual([r['data_step']for r in report['windows']],[9,10,11,12,13])
                self.assertTrue(all(a['limited']==0 for a in report['drain']))
                self.assertEqual(any(r['actor']['controlled'] for win in report['windows']for r in win['ranks']),enabled)
                first=logs['actor2.jsonl'][100]
                self.assertEqual(first['step'],9)
                self.assertIsNotNone(first['actor_lane']['estimate'])
                first['actor_lane']['estimate']['fraction']=-1.
                with self.assertRaisesRegex(ValueError,'training decision replay'):verify()
