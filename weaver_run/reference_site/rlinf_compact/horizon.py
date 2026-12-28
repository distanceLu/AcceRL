"""Finite, full-render paired GRPO. New progress files for each crossing.

At A_k only D_8 through D_k exist. Predict D_(k+1) with the most recent
completed groups and the uncontended D8 unit costs. A first pass observes
both actor widths. Later passes convert the last measured service times
and the current update size into a target fraction of inner micros at 56.
Decisions never block on a peer. No admitted task, action, update or
recorded behavior probability is changed by this module.
"""
from collections import Counter
import json
import math
from statistics import median
import time
from types import SimpleNamespace

from . import actor_lane as lane,pace,slack
from .variants import MID_REFRESH_DATA

FULL,LIMIT=pace.FULL,lane.LIMIT


def check(ok,reason):
    if not ok:raise ValueError('cross-round control: '+reason)


def plan(seed,d):
    """32 groups for the preceding data step followed by the next 32."""
    import numpy as np
    check(type(seed)is int and 0<seed<=1_000_000 and 9<=d<=13,'seed or step')
    return [np.random.default_rng(seed+r).integers(0,500,(d-7)*32).tolist()[-64:] for r in range(4)]


def window(root,d):
    check(type(d)is int and 9<=d<=13,'progress epoch')
    w=root/f'window_{d}'
    w.mkdir(exist_ok=True)
    check(w.resolve()==w and w.parent==root,'redirected epoch')
    return w


def load(path):
    check(path.resolve(strict=True)==path and path.is_file(),'foreign receipt')
    return json.loads(path.read_bytes())


def write(path,x):
    with path.open('x',encoding='ascii')as f:json.dump(x,f,allow_nan=False)


def forecast(root,seed,d):
    # Calibrate the isolated costs once per forecast from immutable D8
    # records. Never price subsequent concurrent data as isolated D8.
    _,initial=slack.load(root,slack.route(seed),paired=True)
    fixed,slope=initial['fixed_s'],initial['row_s']
    route=plan(seed,d)
    earlier=[];reference=[]
    for r in range(4):
        group=slack.prefix(root.parent/'groups'/f'env{r}.jsonl',(d-8)*32)[-32:]
        check(all((e['cycle'],e['rank'],e['wave'],e['group'])==(d-8,r,i//2,i%2)
                  and 50*e['task_id']+e['trial_id']==route[r][i]for i,e in enumerate(group)),
              'completed task stream changed')
        paths=[z['first_success']for z in group]
        earlier.append(paths)
        reference.append(1024*fixed+slope*sum(sum(slack.survival(y))for y in paths))
    curves,work=slack.fit(earlier,route,fixed,slope,paired=True)
    info=dict(data_step=d,source_step=d-1,schedule_sha256=slack.digest(route),
              input_sha256=slack.digest(earlier),curves_sha256=slack.digest(curves),
              average_s=initial['average_s'],fixed_s=fixed,row_s=slope,rows=work,reference_s=max(reference))
    if d==9:check(info['curves_sha256']==initial['curves_sha256'],'first forecast')
    return curves,info


def finished_cost(timeline,d,model):
    """Only A_(d-2), D_(d-1), fully sealed by the existing runner."""
    if d==9:return None
    actors=[];workers=[];counts=[];limited=[];widths={FULL:[],LIMIT:[]}
    for r in range(4):
        for role,step,dst in [('actor',d-2,actors),('worker',d-1,workers)]:
            stamp=load(timeline.parent/'lag_runner'/f'{role}-{r}-{step}.json')
            check((stamp['step'],stamp['role'],stamp['rank'])==(step,role,r) and
                  stamp['start_ns']<stamp['end_ns'],'previous clock')
            dst.append(stamp)
        # Read a bounded prefix. The actor may already have started the next
        # window on a different rank, so ignore every later row.
        path=timeline/f'actor{r}.jsonl'
        check(path.resolve(strict=True)==path,'timeline path')
        group=[]
        with path.open('rb')as f:
            for line in f:
                z=json.loads(line)
                if z['step']==d-2:
                    group.append(z)
                    if z['last'] and z['update']==3:break
        check(group and group[-1]['last'] and group[-1]['update']==3 and
              sum(z['last']for z in group)==4 and actors[-1]['start_ns']<=group[0]['start_ns'] and
              group[-1]['end_ns']<=actors[-1]['end_ns'],'unfinished actor update')
        n=sum(z['micro']>0 and not z['last']for z in group)
        counts.append((len(group),n))
        limited.append(sum(z['actor_lane']['bound']==LIMIT for z in group))
        for z in group:
            if z['micro'] and not z['last']:
                widths[z['actor_lane']['bound']].append((z['end_ns']-z['start_ns'])/1e9)
    check(len(set(counts))==1,'rank shapes disagree')
    def seconds(items):return (max(z['end_ns']for z in items)-min(z['start_ns']for z in items))/1e9
    def cost(sm):return median(widths[sm])if widths[sm]else None
    return dict(micros=counts[0][0],eligible=counts[0][1],limited=sum(limited)/4,
                actor_s=seconds(actors),rollout_s=seconds(workers),cost78_s=cost(FULL),
                cost56_s=cost(LIMIT),reference_s=model['reference_s'])


def budget(last,rollout_estimate,sizes):
    """Predict the number of micros that can cede capacity this round.

    The price of a restricted micro is the previous window's observed
    median difference. Keep synchronization and first/last micro overhead
    inside the measured actor span. This is an estimate, not a speedup.
    """
    check(1<=len(sizes)<=4 and all(type(n)is int and 1<=n<=128 for n in sizes)
          and math.isfinite(rollout_estimate) and rollout_estimate>0,'budget shape')
    if not last:return None
    a,b=last['cost78_s'],last['cost56_s']
    if a is None or b is None or not 0<a<b:return None
    predicted=sizes+[sizes[-1]]*(4-len(sizes))
    total=sum(predicted);eligible=sum(max(0,n-2)for n in predicted)
    if not eligible:return None
    check(last['actor_s']>0 and last['rollout_s']>0 and last['reference_s']>0 and
          last['micros']>=last['eligible']>=last['limited']>=0,'invalid service sample')
    penalty=b-a
    base=(last['actor_s']-last['limited']*penalty)*total/last['micros']
    if base<=0:return None
    target=last['rollout_s']*rollout_estimate/last['reference_s']
    share=min(1.,max(0.,(target-base)/(penalty*eligible)))
    return dict(estimated_micros=total,eligible=eligible,full_s=base,
                rollout_s=target,extra_s=penalty,fraction=share)


def allocate(local,fraction,prior,credit):
    """Soft target with a one-micro deadband. Large lead/lag has priority."""
    if fraction is None or not local['inner']:return local
    check(0<=fraction<=1 and math.isfinite(credit),'invalid phase estimator')
    lead=local['ahead_micro']
    requested=local['request']
    why='progress'
    if lead is not None and local['remaining_s']>0 and -2<lead<2:
        requested=credit>=1 or (prior and credit>-1)
        why='budget'
    if lead is None or local['remaining_s']<=0:
        requested=False;why='released'
    return dict(local,selected=LIMIT if requested else FULL,request=requested,
                fraction=fraction,credit=credit,local_request=local['request'],reason=why)


class Rules:
    def __init__(self,rank,curves,history,enabled):
        self.rank,self.curves,self.history,self.enabled=rank,curves,history,enabled
        self.prior=False;self.seen=0;self.lent=0
        self.sizes=[];self.estimates=[];self.due=0.

    def choose(self,u,i,n,peer,stamp):
        check(0<=u<4 and 0<=i<n<=128,'invalid position')
        if i==0:
            check(u==len(self.sizes),'skipped optimizer boundary')
            self.sizes.append(n)
            self.estimates.append(budget(self.history,max(c[0]for c in self.curves),self.sizes))
        check(len(self.sizes)==u+1 and self.sizes[-1]==n,'changed update width')
        # The verified single-window rule has two logical phases: an
        # overlapping training call and the final drain. Actual absolute
        # data and policy steps are stored on the enclosing event.
        local=lane.decide(8,u,i,n,self.prior,self.curves,self.rank,peer,stamp,True)
        estimate=self.estimates[-1]
        if local['inner']:
            self.seen+=1
            if self.enabled and estimate is not None:
                self.due+=estimate['fraction']
                local=allocate(local,estimate['fraction'],self.prior,self.due-self.lent)
            self.lent+=int(local['request'])
        self.prior=local['request']
        return local


def drain(u,i,n,stamp):
    return lane.decide(9,u,i,n,False,None,0,None,stamp,True)

class Profile:
    def __init__(self,root,rank,seed,d):
        self.root,self.rank,self.seed,self.d=root,rank,seed,d
        self.curves=None

    def prepare(self,slot):
        if self.curves is not None:return
        check(slot==0,'profile was not ready before first action')
        before=time.monotonic_ns()
        self.curves,self.model=forecast(self.root,self.seed,self.d)
        after=time.monotonic_ns()
        write(window(self.root,self.d)/f'forecast{self.rank}.json',
              dict(model=self.model,rank=self.rank,seed=self.seed,start_ns=before,end_ns=after))


def overlap_allowed(root,d,refresh,adaptive):
    if adaptive:
        from .freshness import admitted
        return admitted(root.parent,d)
    return not (refresh and d==MID_REFRESH_DATA)


class Rollout:
    """One set of provisioned streams per process, no progress reuse."""
    rolling=True

    def __init__(self,root,rank,seed,end,*,refresh=False,adaptive=False):
        check(not (refresh and adaptive),'conflicting decisions')
        self.refresh,self.adaptive=refresh,adaptive
        self.admission_step=None
        check(end in (9,11,13) and rank in range(4),'rollout horizon')
        self.root,self.rank,self.seed,self.end=root,rank,seed,end
        self.pos=0;self.ends=[];self.price=None;self.feedback=None;self.progress=None
        before=time.monotonic_ns()
        self.lanes=pace.Streams()
        write(root/f'lanes{rank}.json',dict(rank=rank,sm=sorted(self.lanes.streams),
                                            creation_ns=time.monotonic_ns()-before))

    def _overlap(self,d):
        if self.admission_step!=d:
            self.overlap=overlap_allowed(self.root,d,self.refresh,self.adaptive)
            self.admission_step=d
        return self.overlap

    def run(self,wave,chunk,active,call):
        d=8+self.pos//1024
        slot=pace.position(wave,chunk,paired=True)
        check(9<=d<=self.end and slot==self.pos%1024 and self.price is not None,
              'unpriced or reordered rollout call')
        if not self._overlap(d):
            # No overlapping Actor. Retain the original action sampler and stream.
            self.progress=self.feedback=None
            return call(),None
        if not slot:
            self.progress=window(self.root,d)
            fb=pace.Feedback(self.progress,self.rank,paired=True)
            fb.lanes=self.lanes
            fb.price=self.price
            fb.protector=Profile(self.root,self.rank,self.seed,d)
            self.feedback=fb
        return self.feedback.run(wave,chunk,active,call)

    def finish(self,row):
        d=8+self.pos//1024
        slot=pace.position(row['wave'],row['chunk'],paired=True)
        check(row['seq']==self.pos and d==row['step']<=self.end and slot==self.pos%1024,
              'progress epoch or action order')
        self.pos+=1
        if d==8:
            self.ends.append(row['end_ns'])
            if len(self.ends)==1024:self.price=pace.prices(self.ends,paired=True)
        elif self._overlap(d):
            if not slot and self.progress!=self.root/f'window_{d}':self.progress=window(self.root,d)
            pace._emit(self.progress,'infer',self.rank,
                       dict(seq=slot+1,progress=pace.fraction(self.price,slot+1),stamp=row['end_ns']))


class Actor(lane.Control):
    refresh=False
    adaptive=False

    def __init__(self,obj,root,rank,enabled,*,refresh=False,adaptive=False):
        check(sum((enabled,refresh,adaptive))<=1,'overlapping policies')
        self.refresh,self.adaptive=refresh,adaptive
        super().__init__(obj,root,rank,True,paired=True,reclaim=True)
        self.end=int(obj.cfg.runner.max_steps)
        check(self.end in (9,11,13),'actor horizon')
        self.enabled=enabled
        self.seed=int(obj._weaver_match[1])
        self.current=7
        self.rules=None

    def choose(self,step,u,i,n):
        before=time.monotonic_ns()
        n=int(n)
        check(8<=step<=self.end,'actor outside span')
        if step!=self.current:
            check(step==self.current+1 and u==i==0 and self.previous_width==FULL,'crossed actor boundary')
            self.current=step
            self.rules=None
            self.model_key=None
            if step<self.end and overlap_allowed(self.root,step+1,self.refresh,self.adaptive):
                d=step+1
                self.progress=window(self.root,d)
                curves,model=forecast(self.root,self.seed,d)
                resumed=d>9 and not overlap_allowed(self.root,d-1,self.refresh,self.adaptive)
                history=None if resumed else finished_cost(self.root,d,model)
                self.rules=Rules(self.rank,curves,history,self.enabled)
                self.model_key=model['curves_sha256']
                write(self.progress/f'price{self.rank}.json',
                      dict(actor_step=step,rank=self.rank,model=model,observed=history,
                           budget=self.enabled,begin_ns=before,end_ns=time.monotonic_ns()))
        if self.rules is None:
            self.step=9  # cache policy: drain
            rule=drain(u,i,n,time.monotonic_ns())
            forecast_now=None
        else:
            self.step=8  # cache policy: overlap
            peer=pace._get(self.progress,'infer',self.rank)if 0<i<n-1 else None
            rule=self.rules.choose(u,i,n,peer,time.monotonic_ns())
            forecast_now=self.rules.estimates[-1]if i==0 else None
        return dict(rule=rule,actor_step=step,model_key=self.model_key,estimate=forecast_now,
                    lookup_ns=time.monotonic_ns()-before,preparation_ns=self.preparation_ns if step==8 and u==i==0 else 0)

    def publish(self,rec,u,i,n,sm=None):
        cursor=SimpleNamespace(rank=self.rank,index=rec.index,output=self.progress/'actor')
        return pace.actor(cursor,u,i,n,lane=sm)


def verify_infer(rows,actors,rank,d,curves,model,prices):
    rates=Counter();lookups=0
    pub={z['seq']:z['publish']for z in actors if z['step']==d-1}
    check(len(pub)==sum(z['step']==d-1 for z in actors) and pub,'missing actor publication')
    last=actors[max(pub)]
    for slot,row in enumerate(rows[rank][(d-8)*1024:(d-7)*1024]):
        gate=row['gate']
        check(row['step']==d and row['source']==rank and
              row['seq']==(d-8)*1024+slot and pace.position(row['wave'],row['chunk'],paired=True)==slot,
              'rollout identity')
        stamp=gate['stamp'];own=pace.fraction(prices[rank],slot)
        check(row['start_ns']<=stamp<=row['end_ns'] and gate['setup_ns']==0 and
              0<gate['call_ns']<=row['predict_ns'] and gate['lookup_ns']>=0,'rollout clocks')
        available=[own]
        for k,p in zip((k for k in range(4)if k!=rank),gate['peers'],strict=True):
            if p is None:continue
            n=p['seq']
            check(1<=n<=1024 and p['stamp']==rows[k][(d-8)*1024+n-1]['end_ns']<=stamp and
                  p['progress']==pace.fraction(prices[k],n),'incorrect sampler frontier')
            if stamp-p['stamp']<=pace.MAX_AGE:available.append(p['progress'])
        a=gate['actor']
        if a is not None:
            check(0<=stamp-a['stamp']<=pace.MAX_AGE and (pub.get(a['seq'])==a or
                 (a['seq']==last['seq']+1 and not a['n']and a['progress']==1. and
                  a['stamp']>=last['end_ns'] and 'actor_sms'not in a)),'incorrect actor frontier')
        base=pace.choose(row['active'],own-a['progress'],own-min(available),a['n'])if a else FULL
        selected,guard=slack.assess(curves,model,rank,slot,row['active'],base,a,gate['peers'],stamp,pace.MAX_AGE)
        check(gate['own']==own and gate['slow']==min(available) and gate['screen']==guard and
              selected==gate['selected']==gate['bound'],'inference decision replay')
        rates[str(selected)]+=1
        lookups+=gate['lookup_ns']
    check(sum(rates.values())==1024 and rates[str(FULL)],'unverified inference')
    return dict(widths=dict(rates),lookup_ns=lookups)


def verify_actor(events,worker,rank,s,end,info,enabled,*,refresh=False,drain_only=False):
    overlapping=s<end and not drain_only and not (refresh and s+1==MID_REFRESH_DATA)
    check((info is not None)==overlapping,'wrong overlap state')
    if overlapping:
        curves,model,history=info
        sim=Rules(rank,curves,history,enabled)
    group=[z for z in events if z['step']==s]
    counts=Counter(x['update']for x in group)
    check(set(counts)==set(range(4)) and all(n>0 for n in counts.values()),'missing optimizer update')
    shape=[(u,i)for u in range(4)for i in range(counts[u])]
    metrics=Counter()
    previous=FULL
    for row,(u,i)in zip(group,shape,strict=True):
        n=counts[u];stamp=row['start_ns']
        z=row['actor_lane'];rule=z['rule']
        check((row['update'],row['micro'],row['last'])==(u,i,i==n-1) and z['actor_step']==s,'micro identity')
        check(rule['stamp']<=stamp and (not row['seq'] or events[row['seq']-1]['end_ns']<=rule['stamp'])
              and z['lookup_ns']>=0 and (z['preparation_ns']>0)==(row['seq']==0),'noncausal lookup')
        peer=rule['peer']
        if peer is not None:
            check(overlapping and 0<i<n-1 and 1<=peer['seq']<=1024 and
                  worker[(s-7)*1024+peer['seq']-1]['end_ns']==peer['stamp']<=rule['stamp'],
                  'unobserved local completion')
        if overlapping:
            expected=sim.choose(u,i,n,peer,rule['stamp'])
            price=sim.estimates[-1]if not i else None
            p=row['publish']
            check(p['seq']==row['seq'] and p['n']==n and p['progress']==(u+i/n)/4
                  and p['actor_sms']==expected['selected']and rule['stamp']<=p['stamp']<=stamp,
                  'stale publication')
        else:
            expected=drain(u,i,n,rule['stamp'])
            price=None
            check('publish'not in row,'orphan publication')
        check(expected==rule and price==z['estimate'] and
              z['model_key']==(model['curves_sha256']if overlapping else None),'training decision replay')
        observed=z['observed']
        check(z['restored']and observed['forward']==observed['backward']==[True]and
              observed['sync_gradients']==[row['last']] and z['reserved_bytes']>=z['allocated_bytes']>0,
              'stream or gradient witness')
        sm=z['bound']
        check(sm==expected['selected'] and sm in (LIMIT,FULL) and (sm==FULL or
              (overlapping and 0<i<n-1)),'unprotected update')
        cache=z['cache']
        metrics['released_bytes']+=lane.check_reclaim(cache,8 if overlapping else 9,previous,sm,
                                                      row['end_ns']-stamp)
        if cache:
            metrics['changes']+=1
            metrics['trims']+=int(cache['reclaimed'])
            metrics['cache_ns']+=cache['elapsed_ns']
        previous=sm
        metrics['lookup_ns']+=z['lookup_ns']
        metrics['eligible']+=int(rule['inner'])
        metrics['limited']+=int(sm==LIMIT)
        metrics['overrides']+=int('credit'in rule and rule['request']!=rule['local_request'])
        metrics['controlled']+=int(rule.get('reason')=='budget')
    return dict(micros=len(group),estimates=sim.estimates if overlapping else [],**metrics)


def evidence(root,reader,enabled,*,refresh=False,adaptive=False):
    check(sum((enabled,refresh,adaptive))<=1,'mixed feedback protocols')
    actors=[reader(root/f'actor{r}.jsonl')for r in range(4)]
    infers=[reader(root/f'infer{r}.jsonl')for r in range(4)]
    steps=sorted(set(x['step']for x in actors[0]))
    check(steps==list(range(8,steps[-1]+1)) and steps[-1]in (9,11,13),'incomplete horizon')
    end=steps[-1];cost=[]
    windows=[s for s in steps[1:] if overlap_allowed(root,s,refresh,adaptive)]
    schedules=[]
    for r in range(4):
        z=load(root/f'lanes{r}.json')
        check(z['rank']==r and z['sm']==[24,48] and z['creation_ns']>0,'unverified stream set')
        seq=infers[r]
        check(len(seq)==1024*len(steps)and all(('gate'in x)==(x['step']in windows)for x in seq)
              and set(x['step']for x in actors[r])==set(steps),'short timeline')
        cost.append(pace.prices([x['end_ns']for x in seq[:1024]],paired=True))
        draws=reader(root.parent/'seeded_rollout'/f'rank{r}.jsonl')
        check(len(draws)==len(steps),'seed history')
        schedules.append([z['seed']for z in draws])
    seeds={x for y in schedules for x in y}
    check(len(seeds)==1,'seed changed')
    seed=next(iter(seeds))
    panels=[]
    for d in windows:
        curves,model=forecast(root,seed,d)
        history=None if d>9 and d-1 not in windows else finished_cost(root,d,model)
        crossing=root/f'window_{d}'
        roles=[]
        for r in range(4):
            group=slack.prefix(root.parent/'groups'/f'env{r}.jsonl',(d-7)*32)[-32:]
            check([50*t['task_id']+t['trial_id']for t in group]==plan(seed,d)[r][32:],
                  'unexpected realized task route')
            f=load(crossing/f'forecast{r}.json')
            first=infers[r][(d-8)*1024]
            check(f['rank']==r and f['seed']==seed and f['model']==model and
                  first['start_ns']<=f['start_ns']<=f['end_ns']<=first['gate']['stamp'],'sampler lookahead')
            p=load(crossing/f'price{r}.json')
            first_actor=next(x for x in actors[r]if x['step']==d-1)
            check((p['actor_step'],p['rank'],p['model'],p['observed'],p['budget'])==(d-1,r,model,history,enabled)
                  and p['begin_ns']<=p['end_ns']<=first_actor['actor_lane']['rule']['stamp'],'actor pricing')
            a=verify_actor(actors[r],infers[r],r,d-1,end,(curves,model,history),enabled)
            b=verify_infer(infers,actors[r],r,d,curves,model,cost)
            roles.append(dict(rank=r,actor=a,infer=b))
        panels.append(dict(data_step=d,ranks=roles,forecast=model,history=history))
    drain_receipts=[verify_actor(actors[r],infers[r],r,end,end,None,enabled)for r in range(4)]
    result=dict(valid=True,budget=enabled,windows=panels,drain=drain_receipts)
    if adaptive:
        result['admission_drains']={}
        check({p.name for p in root.glob('window_*')}=={f'window_{i}' for i in windows},
              'unexpected progress ledger')
        for d in steps[1:]:
            if d not in windows:
                result['admission_drains'][str(d)]=[
                    verify_actor(actors[r],infers[r],r,d-1,end,None,False,drain_only=True)
                    for r in range(4)]
    if refresh and end>=MID_REFRESH_DATA:
        check(not (root/f'window_{MID_REFRESH_DATA}').exists(),'unexpected D11 progress')
        result['mid_drain']=[verify_actor(actors[r],infers[r],r,MID_REFRESH_DATA-1,end,None,False,refresh=True)
                             for r in range(4)]
    return result
