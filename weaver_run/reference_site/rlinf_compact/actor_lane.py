"""Feedback in the other direction, only inside a no_sync accumulation.

Use the D8-only cost estimate from slack. A Shadow run measures proposals
without binding the Actor. The treatment binds only an eligible A8 compute
call, never either end of an update, optimizer.step or A9. NCCL may use
private streams. The receipts certify streams at one real model layer in
each direction; they do not certify exclusive use of particular SM IDs.
"""
from collections import Counter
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


class Control:
    def __init__(self,obj,root,rank,apply,*,paired=False):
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
        self.curves,model=slack.load(root,slack.route(obj._weaver_match[1]),paired=paired)
        self.model_key=model['curves_sha256']
        self.lanes=pace.Streams((LIMIT,))if apply else None
        self.preparation_ns=time.monotonic_ns()-start

    def choose(self,step,u,i,n):
        before=time.monotonic_ns()
        peer=pace._get(self.root,'infer',self.rank)if step==8 and 0<i<n-1 else None
        z=decide(step,u,i,n,self.prior,self.curves,self.rank,peer,time.monotonic_ns(),self.apply)
        self.prior=z['request']
        return dict(rule=z,model_key=self.model_key,lookup_ns=time.monotonic_ns()-before,
                    preparation_ns=self.preparation_ns if step==8 and u==i==0 else 0)

    def run(self,obj,log,train):
        import torch
        sm=log['rule']['selected']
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


def verify(root,read,mode_apply,*,paired=False):
    workers=[read(root/f'infer{r}.jsonl')for r in range(4)]
    curves,model,_=slack.confirm(root,workers,paired=paired)
    out=[]
    for r in range(4):
        previous=False
        events=read(root/f'actor{r}.jsonl')
        sizes=Counter((z['step'],z['update'])for z in events)
        check(set(sizes)=={(s,u)for s in (8,9)for u in range(4)},'missing update')
        totals=Counter()
        for idx,row in enumerate(events):
            z=row['actor_lane'];rule=z['rule'];step,u,i=row['step'],row['update'],row['micro']
            n=sizes[step,u];peer=rule['peer']
            check(row['last']==(i==n-1) and row['seq']==idx,'inconsistent update boundary')
            if peer is not None:
                check(0<i<n-1 and step==8 and 1<=peer['seq']<=1024 and
                      peer['stamp']==workers[r][1024+peer['seq']-1]['end_ns'],'unverified peer timestamp')
            planned=decide(step,u,i,n,previous,curves,r,peer,rule['stamp'],mode_apply)
            check(planned==rule and z['model_key']==model['curves_sha256'],'decision')
            check(rule['stamp']<=row['start_ns']and (idx==0 or events[idx-1]['end_ns']<=rule['stamp']),
                  'noncausal decision timestamp')
            check((idx==0)==(z['preparation_ns']>0)and z['lookup_ns']>=0,'incorrect setup or lookup')
            if step==8:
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
            totals['proposed']+=int(rule['request'])
            totals['transitions']+=int(previous!=rule['request'])
            previous=rule['request']
        out.append(dict(rank=r,micros=len(events),limited=totals['limited'],proposed=totals['proposed'],
                        transitions=totals['transitions'],peak_reserved=max(y['actor_lane']['reserved_bytes']for y in events)))
    check(sum(z['limited']for z in out)>0 if mode_apply else not any(z['limited']for z in out),'no actual change')
    return dict(valid=True,apply=mode_apply,ranks=out,sm=LIMIT,first_last_protected=True)
