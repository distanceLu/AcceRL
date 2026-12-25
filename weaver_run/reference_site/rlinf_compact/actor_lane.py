"""Feedback in the other direction, only inside a no_sync accumulation.

Use the D8-only cost estimate from slack. A Shadow run measures proposals
without binding the Actor. The treatment binds only an eligible A8 compute
call, never either end of an update, optimizer.step or A9. NCCL may use
private streams. The receipts certify streams at one real model layer in
each direction; they do not certify exclusive use of particular SM IDs.
"""
from collections import Counter
import json
import time

from . import pace,slack

MANAGER='rlinf/hybrid_engines/fsdp/strategy/fsdp.py'
PIN='3849e4761fecb8c35a37c70e917ce9a668fc96a8d1f1df81e7c39dfa650948f9'
LIMIT=56
FULL=pace.FULL


def check(ok,msg):
    if not ok:raise ValueError('actor feedback: '+msg)


def decide(step,update,i,n,prior,curves,r,peer,stamp,apply):
    check(step in (8,9) and 0<=update<4 and 0<=i<n<=128 and 0<=r<4,'geometry')
    entry=step==8 and 0<i<n-1
    if peer is not None:
        check(1<=peer['seq']<=1024 and peer['stamp']<=stamp,'invalid or future progress')
    recent=peer is not None and stamp-peer['stamp']<=pace.MAX_AGE
    left=lead=None
    if entry and recent:
        left=max(0.,curves[r][peer['seq']]-(stamp-peer['stamp'])/1e9)
        # A common time denominator retains rank-specific work imbalance.
        total=max(c[0]for c in curves)
        lead=((update+i/n)/4-1+left/total)*4*n
    # Enter at one micro of estimated slack, return to full at zero.
    request=lead is not None and lead>(0 if prior else 1)
    return dict(stamp=stamp,peer=peer,inner=entry,remaining_s=left,ahead_micro=lead,
                request=request,selected=LIMIT if apply and request else FULL)


def coordinate(rule,u,i,n,peers):
    """One nonblocking read per other rank, never inside the collective.

    Only two agreeing ranks at least two micros away can override the local
    choice. One slow rank or an in-flight micro alone need not be a trend.
    Peer progress counts the *start* of a micro, not its completion.
    """
    check(rule['inner'] and 0<=u<4 and 0<i<n-1 and len(peers)==3,'coordination boundary')
    gaps=[]
    for p in peers:
        gap=None
        if p is not None:
            age=rule['stamp']-p['stamp']
            check(age>=0,'future training snapshot')
            if age<=pace.MAX_AGE and p['n']==n:
                # Ignore the preceding and following optimizer updates.
                idx=round((4*p['progress']-u)*n)
                if 0<=idx<n and p['progress']==(u+idx/n)/4:
                    gap=idx-i
        gaps.append(gap)
    base=rule['request']
    limited=base
    if sum(d is not None and d>=2 for d in gaps)>=2:
        limited=False
    elif (rule['remaining_s'] is not None and rule['remaining_s']>0
          and sum(d is not None and d<=-2 for d in gaps)>=2):
        limited=True
    return dict(rule,request=limited,selected=LIMIT if limited else FULL,
                team=dict(peers=peers,gaps=gaps,base=base))


def check_team(peers,published,rank,stamp):
    """Check the identity and time of each input against the other timelines."""
    check(len(peers)==3 and len(published)==4 and 0<=rank<4,'training snapshot geometry')
    for k,p in zip((k for k in range(4)if k!=rank),peers,strict=True):
        if p is not None:
            check(p['stamp']<=stamp and published[k].get(p['seq'])==p,'training peer mismatch')


def witness(layer,root,call,current):
    """Observe the stream of the actual head forward and its output gradient.

    The hook returns None and never modifies a tensor or schedules a kernel.
    Defer checking facts until after training. Never raise inside backward.
    """
    seen={'forward':[],'backward':[],'sync_gradients':[]}
    def backward(gradient):
        seen['backward'].append(current())
        seen['sync_gradients'].append(bool(root._sync_gradients))
    def projected(module,args,out):
        if out.requires_grad:
            seen['forward'].append(current())
            out.register_hook(backward)
    token=layer.register_forward_hook(projected)
    try:return call(),seen
    finally:token.remove()


# Empirical headroom from the H20-3e two-stream trace. The first switch
# asked for ~25 GiB of extra reservation. Allow for FSDP's next collective.
GiB = 1 << 30


def should_reclaim(step,previous,selected,reserved,allocated,free):
    check(step in (8,9) and previous in (FULL,LIMIT) and selected in (FULL,LIMIT)
          and 0<=allocated<=reserved and free>=0,'invalid allocator sample')
    return (step==8 and previous!=selected and reserved-allocated>=16*GiB
            and (free<32*GiB or reserved>=80*GiB))


def transition(cuda,device,step,previous,selected):
    """Trim only the current Actor's idle blocks, never tensors or peer memory."""
    if step!=8 or previous==selected:return None
    start=time.monotonic_ns()
    reserved=cuda.memory_reserved(device)
    allocated=cuda.memory_allocated(device)
    free,_=cuda.mem_get_info(device)
    release=should_reclaim(step,previous,selected,reserved,allocated,free)
    if release:
        check(cuda.current_device()==device and not cuda.is_current_stream_capturing(),
              'unexpected device or captured stream')
        cuda.empty_cache()
    return dict(previous=previous,selected=selected,reserved=reserved,allocated=allocated,
                free=free,reclaimed=release,after_reserved=cuda.memory_reserved(device),
                after_allocated=cuda.memory_allocated(device),elapsed_ns=time.monotonic_ns()-start)


def check_reclaim(row,step,previous,selected,duration):
    expected=step==8 and previous!=selected
    check((row is not None)==expected,'missing or spurious transition')
    if not expected:return 0
    check((row['previous'],row['selected'])==(previous,selected)
          and 0<row['elapsed_ns']<=duration,'wrong stream transition')
    triggered=should_reclaim(step,previous,selected,row['reserved'],row['allocated'],row['free'])
    check(triggered==row['reclaimed'] and row['after_allocated']==row['allocated']
          and row['after_allocated']<=row['after_reserved']<=row['reserved'],'cache or live allocation mismatch')
    check(triggered or row['after_reserved']==row['reserved'],'release without pressure')
    return row['reserved']-row['after_reserved']


def fixed_rule(step,update,i,n,finished,stamp):
    """A phase arm without forecasts, feedback on progress or Infer limits."""
    check(step in (8,9) and 0<=update<4 and 0<=i<n<=128,'geometry')
    inner=step==8 and 0<i<n-1
    check(type(finished)is bool and (inner or not finished),'unexpected completion flag')
    request=inner and not finished
    return dict(stamp=stamp,peer=None,inner=inner,finished=finished,
                request=request,selected=LIMIT if request else FULL)


def _worker_end(root,rank):
    # The runner creates this file after the worker returns. On the hot path
    # inspect existence only. The full, immutable receipt is checked offline.
    return root.parent/'lag_runner'/f'worker-{rank}-9.json'


def _fixed_end(root,rank,worker):
    path=_worker_end(root,rank)
    check(path.is_file() and path.resolve()==path,'missing or redirected D9 completion')
    x=json.loads(path.read_bytes())
    check((x['role'],x['rank'],x['step'])==('worker',rank,9) and len(worker)==2048 and
          worker[-1]['end_ns']<=x['end_ns'] and all('gate'not in y for y in worker),
          'incorrect local completion or unexpected Infer control')
    return x['end_ns']


class Control:
    def __init__(self,obj,root,rank,apply,*,paired=False,reclaim=False,fixed=False,skew=False):
        check(not skew or (reclaim and paired and apply and not fixed),'unsupported coordination')
        self.skew=skew
        check(not fixed or (apply and not paired and not reclaim),'unsupported fixed-width variant')
        self.fixed=fixed
        check(not reclaim or (apply and paired),'pressure relief requires two-bank feedback')
        self.reclaim=reclaim
        self.previous_width=FULL
        import torch
        check(obj.model.sharding_strategy.name=='SHARD_GRAD_OP'and
              obj.cfg.actor.fsdp_config.enable_gradient_accumulation and hasattr(obj.model,'no_sync'),
              'requires the pinned accumulation recipe')
        heads=[layer for name,layer in obj.model.named_modules()
               if name.split('.')[-1]=='lm_head'and isinstance(layer,torch.nn.Linear)and
               (layer.in_features,layer.out_features)==(4096,32064)]
        check(len(heads)==1,'expected a single full-vocabulary OFT head')
        self.head=heads[0]
        self.device=torch.cuda.current_device()
        check(torch.cuda.get_device_properties(self.device).multi_processor_count==FULL,'base geometry')
        self.root,self.rank,self.apply=root,rank,apply
        self.prior=False
        start=time.monotonic_ns()
        if fixed:
            self.model_key=None
        else:
            self.curves,model=slack.load(root,slack.route(obj._weaver_match[1]),paired=paired)
            self.model_key=model['curves_sha256']
        self.lanes=pace.Streams((LIMIT,))if apply else None
        self.preparation_ns=time.monotonic_ns()-start

    def choose(self,step,u,i,n):
        before=time.monotonic_ns()
        inner=step==8 and 0<i<n-1
        if self.fixed:
            done=inner and _worker_end(self.root,self.rank).is_file()
            z=fixed_rule(step,u,i,n,done,time.monotonic_ns())
        else:
            peer=pace._get(self.root,'infer',self.rank)if inner else None
            if self.skew and inner:
                peers=[pace._get(self.root,'actor',k)for k in range(4)if k!=self.rank]
            z=decide(step,u,i,n,self.prior,self.curves,self.rank,peer,time.monotonic_ns(),self.apply)
            if self.skew and inner:z=coordinate(z,u,i,n,peers)
        self.prior=z['request']
        self.step=step
        return dict(rule=z,model_key=self.model_key,lookup_ns=time.monotonic_ns()-before,
                    preparation_ns=self.preparation_ns if step==8 and u==i==0 else 0)

    def run(self,obj,log,train):
        import torch
        sm=log['rule']['selected']
        if self.reclaim:
            log['cache']=transition(torch.cuda,self.device,self.step,self.previous_width,sm)
            self.previous_width=sm
        base=torch.cuda.current_stream(self.device)
        target=base if sm==FULL else self.lanes.streams[sm]
        def current():
            return torch.cuda.current_stream(self.device).cuda_stream==target.cuda_stream
        def forward():
            return witness(self.head,obj.model,train,current)
        if sm==FULL:
            result,actual=forward(),FULL
        else:
            result,actual=self.lanes.run(sm,forward)
        answer,hooks=result
        log.update(observed=hooks,bound=actual,restored=torch.cuda.current_stream(self.device).cuda_stream==base.cuda_stream,
                   reserved_bytes=torch.cuda.memory_reserved(self.device),
                   allocated_bytes=torch.cuda.memory_allocated(self.device))
        return answer


def verify(root,read,mode_apply,*,paired=False,reclaim=False,fixed=False,skew=False):
    check(not skew or (reclaim and paired and mode_apply and not fixed),'unsupported coordination audit')
    if skew:
        published=[{z['seq']:z['publish']for z in read(root/f'actor{k}.jsonl')if z['step']==8}
                   for k in range(4)]
    check(not fixed or (mode_apply and not paired and not reclaim),'unsupported fixed-width audit')
    workers=[read(root/f'infer{r}.jsonl')for r in range(4)]
    if not fixed:curves,model,_=slack.confirm(root,workers,paired=paired)
    out=[]
    for r in range(4):
        previous=False
        if fixed:
            finished_ns=_fixed_end(root,r,workers[r])
            released=False
        events=read(root/f'actor{r}.jsonl')
        sizes=Counter((z['step'],z['update'])for z in events)
        check(set(sizes)=={(s,u)for s in (8,9)for u in range(4)},'missing update')
        totals=Counter()
        previous_width=FULL
        for idx,row in enumerate(events):
            z=row['actor_lane'];rule=z['rule'];step,u,i=row['step'],row['update'],row['micro']
            n=sizes[step,u];peer=rule['peer']
            check(row['last']==(i==n-1) and row['seq']==idx,'inconsistent update boundary')
            if peer is not None:
                check(0<i<n-1 and step==8 and 1<=peer['seq']<=1024 and
                      peer['stamp']==workers[r][1024+peer['seq']-1]['end_ns'],'unverified peer timestamp')
            if fixed:
                done=rule['finished']
                planned=fixed_rule(step,u,i,n,done,rule['stamp'])
                check(z['model_key']is None and 'publish'not in row and planned==rule,'fixed-width decision')
                if planned['inner']:
                    check((not done or finished_ns<=rule['stamp']) and (not released or done),
                          'premature or reversed release')
                    check(done or rule['stamp']-z['lookup_ns']<finished_ns+pace.MAX_AGE,
                          'stale local completion')
                    released=done
            else:
                planned=decide(step,u,i,n,previous,curves,r,peer,rule['stamp'],mode_apply)
                if skew and planned['inner']:
                    check('team'in rule,'missing peer snapshots')
                    peers=rule['team']['peers']
                    check_team(peers,published,r,planned['stamp'])
                    revised=coordinate(planned,u,i,n,peers)
                    totals['restored_full']+=int(planned['request'] and not revised['request'])
                    totals['extra_56']+=int(not planned['request'] and revised['request'])
                    planned=revised
                check(planned==rule and z['model_key']==model['curves_sha256'],'decision')
            check(rule['stamp']<=row['start_ns']and (idx==0 or events[idx-1]['end_ns']<=rule['stamp']),
                  'noncausal decision timestamp')
            check((idx==0)==(z['preparation_ns']>0)and z['lookup_ns']>=0,'incorrect setup or lookup')
            if step==8 and not fixed:
                check(row['publish']['actor_sms']==rule['selected']and rule['stamp']<=row['publish']['stamp'],
                      'mismatched published decision')
            seen=z['observed']
            check(seen['forward']==seen['backward']==[True]and seen['sync_gradients']==[row['last']],
                  'unverified compute stream or synchronization')
            check(rule['selected']==z['bound']and z['restored'] and z['reserved_bytes']>=z['allocated_bytes']>0,
                  'did not restore parent stream')
            if z['bound']!=FULL:
                check(mode_apply and z['bound']==LIMIT and step==8 and 0<i<n-1 and not row['last'],'unsafe boundary')
                totals['limited']+=1
            if reclaim:
                check(mode_apply and paired and 'cache'in z,'wrong pressure mode')
                sample=z['cache']
                totals['released_bytes']+=check_reclaim(sample,step,previous_width,z['bound'],
                                                         row['end_ns']-row['start_ns'])
                if sample:
                    totals['checks']+=1
                    totals['trims']+=int(sample['reclaimed'])
                    totals['duration_ns']+=sample['elapsed_ns']
            else:
                check('cache'not in z,'unrequested pressure change')
            previous_width=z['bound']
            totals['proposed']+=int(rule['request'])
            totals['transitions']+=int(previous!=rule['request'])
            previous=rule['request']
        out.append(dict(rank=r,micros=len(events),limited=totals['limited'],proposed=totals['proposed'],
                        transitions=totals['transitions'],peak_reserved=max(y['actor_lane']['reserved_bytes']for y in events)))
        if skew:
            out[-1]['coordination']={k:totals[k]for k in ('restored_full','extra_56')}
        if reclaim:
            out[-1]['cache']={k:totals[k]for k in ('checks','trims','released_bytes','duration_ns')}
    check(sum(z['limited']for z in out)>0 if mode_apply else not any(z['limited']for z in out),'no actual change')
    result=dict(valid=True,apply=mode_apply,ranks=out,sm=LIMIT,first_last_protected=True)
    if fixed:result['policy']='fixed56_until_local_D9_end'
    return result
