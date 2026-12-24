"""Protect the predicted last rollout rank. Headless fixed-route Spatial only.

Use only D8 training observations and the recipe's independent reset plan.
D9 completions supply a position and timestamp, never a future outcome.
The guard may veto an existing Green Context restriction, never force one.
"""
from collections import defaultdict
from itertools import islice
import hashlib
import json
import math
import time

FULL=78


def check(ok,why):
    if not ok:raise ValueError('rollout slack: '+why)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def route(seed):
    """The upstream PCG64 plan uses one private generator per rank."""
    import numpy as np
    check(type(seed)is int and 0<seed<=1_000_000,'seed')
    return [np.random.default_rng(seed+r).integers(0,500,64).tolist()for r in range(4)]


def prefix(path,n):
    check(path.is_file()and path.resolve()==path,'unexpected input path')
    with path.open('rb')as f:rows=[json.loads(line)for line in islice(f,n)]
    check(len(rows)==n,'D8 is not complete')
    return rows


def add(x,y):
    return [a+b for a,b in zip(x,y,strict=True)]


def average(items,prior=None):
    total=[0]*64
    for a in items:total=add(total,a)
    if prior is not None:total=add(total,prior)
    return [x/(len(items)+int(prior is not None))for x in total]


def survival(first):
    check(len(first)==8 and all(type(t)is int and 0<=t<=512 for t in first),'first-success path')
    return [sum(t==0 or t>8*k for t in first)for k in range(64)]


def fit(earlier,plan,fixed,slope,*,paired=False):
    """One pseudo-observation per level. Prices in seconds of isolated D8."""
    check(len(earlier)==len(plan)==4 and all(len(r)==32 for r in earlier)
          and all(len(r)==64 and all(type(v)is int and 0<=v<500 for v in r)for r in plan)
          and math.isfinite(fixed+slope)and min(fixed,slope)>0,'schema or cost')
    by_task=defaultdict(list)
    by_case=defaultdict(list)
    all_groups=[]
    for r in range(4):
        for k,first in enumerate(earlier[r]):
            code=plan[r][k]
            z=survival(first)
            by_task[code//50].append(z)
            by_case[code].append(z)
            all_groups.append(z)
    global_cost=average(all_groups)
    tasks=[average(by_task[t],global_cost)for t in range(10)]
    curves=[];totals=[]
    for ids in plan:
        forecast=[average(by_case[i],tasks[i//50])for i in ids[32:]]
        rows=[x for a,b in zip(forecast[::2],forecast[1::2],strict=True)for x in add(a,b)]
        totals.append(sum(rows))
        if paired:
            # Histories are keyed by logical wave. Consume estimates in the
            # order in which the single policy process actually sees requests.
            from .interleave import plan as order
            rows=[rows[w*64+c]for w,c in order()]
        value=[0.]
        for x in reversed(rows):value.append(value[-1]+fixed+x*slope)
        curves.append(value[::-1])
    return curves,totals


def load(root,plan,*,paired=False):
    work=root.parent
    paths=[];elapsed=rows=predict=0
    for r in range(4):
        entries=prefix(work/'groups'/f'env{r}.jsonl',32)
        check(all((e['cycle'],e['rank'],e['wave'],e['group'])==(1,r,i//2,i%2)
                  and 50*e['task_id']+e['trial_id']==plan[r][i]for i,e in enumerate(entries)),
              'reset plan mismatch in D8')
        paths.append([e['first_success']for e in entries])
        span,=prefix(work/'lag_runner'/f'worker-{r}-8.json',1)
        events=prefix(root/f'infer{r}.jsonl',1024)
        check(span['rank']==r and span['step']==8 and span['version']==7
              and span['start_ns']<=events[0]['start_ns']<events[-1]['end_ns']<=span['end_ns'],
              'invalid worker timing')
        check(all(x['step']==8 and x['source']==r and x['seq']==i and x['predict_ns']>0
                  and 0<=x['active']<=16 for i,x in enumerate(events)),'invalid history')
        elapsed+=span['end_ns']-span['start_ns']
        rows+=sum(e['active']for e in events)
        predict+=sum(e['predict_ns']for e in events)
    check(rows>0 and 0<predict<elapsed,'invalid isolated price')
    fixed=(elapsed-predict)/4096e9
    slope=predict/(rows*1e9)
    curves,totals=fit(paths,plan,fixed,slope,paired=paired)
    model=dict(schedule_sha256=digest(plan),input_sha256=digest(paths),curves_sha256=digest(curves),
               rows=totals,fixed_s=fixed,row_s=slope,average_s=elapsed/4e9,step=8,groups=128)
    if paired:model["interleaved"]=True
    return curves,model


class Protect:
    def __init__(self,root,rank,seed,*,paired=False):
        self.paired=paired
        self.root,self.rank,self.seed=root,rank,seed
        self.curves=None

    def prepare(self,index):
        if self.curves is not None:return
        check(index==0,'late forecast')
        start=time.monotonic_ns()
        self.curves,self.model=load(self.root,route(self.seed),paired=self.paired)
        payload=dict(rank=self.rank,seed=self.seed,created_ns=time.monotonic_ns(),begin_ns=start,model=self.model)
        with (self.root/f'forecast{self.rank}.json').open('x',encoding='ascii')as f:
            json.dump(payload,f,allow_nan=False)


def assess(curves,model,rank,index,active,base,actor,peers,stamp,max_age):
    if base==FULL:return FULL,None
    check(base in (24,48)and actor['n']>0 and 0<active<=16 and rank in range(4)
          and 0<=index<1024,'invalid provisional decision')
    threshold=model['average_s']*(1 if active<=3 else 2)/(4*actor['n'])
    credit=[]
    for peer,q in zip((r for r in range(4)if r!=rank),peers,strict=True):
        if q and 0<=stamp-q['stamp']<=max_age:
            check(1<=q['seq']<=1024,'peer outside route')
            credit.append(max(0.,curves[peer][q['seq']]-(stamp-q['stamp'])/1e9))
    slack=max(credit,default=0.)-curves[rank][index]
    training_limited=actor.get('actor_sms',FULL)<FULL
    allow=slack>threshold and not training_limited
    row=dict(proposed=base,allowed=allow,slack_s=slack,threshold_s=threshold)
    if 'actor_sms'in actor:row['training_limited']=training_limited
    return base if allow else FULL,row


def confirm(root,workers,*,paired=False):
    # Offline only. Regenerate the same forecast using just D8 and the
    # realized task *identifiers*. Check that pre-run plan hashes match.
    plan=[]
    for r in range(4):
        entries=prefix(root.parent/'groups'/f'env{r}.jsonl',64)
        check(all((e['cycle'],e['rank'],e['wave'],e['group'])==(1+i//32,r,(i//2)%16,i%2)
                  for i,e in enumerate(entries)),'record order')
        plan.append([e['task_id']*50+e['trial_id']for e in entries])
    curves,model=load(root,plan,paired=paired)
    timings=[]
    for r in range(4):
        z,=prefix(root/f'forecast{r}.json',1)
        first=workers[r][1024]
        check(z['rank']==r and z['model']==model and first['start_ns']<=z['begin_ns']<=z['created_ns']
              <=first['gate']['stamp'],'forecast changed or produced too late')
        check(z['seed']==prefix(root.parent/'seeded_rollout'/f'rank{r}.jsonl',1)[0]['seed'],'seed changed')
        timings.append((z['created_ns']-z['begin_ns'])/1e9)
    return curves,model,timings
