"""Save OFT work after first termination, without changing the B16 draw grid.

Only for the no-reset, no-value-head, fixed-route Spatial protocol. The full
logical shape, original actor inputs and sampling RNG are preserved. A masked
position reuses its own last active action distribution solely to complete
the simulator message. It must never contribute to learning. The environment's independent
first-success ledger and the Actor's loss mask are both audited. Batch shape
can change numerics on *live* lanes: measure, do not assume equivalence.
"""
import hashlib
import json
import math
from pathlib import Path
import time

from . import seeded_rollout as seeded


def check(ok,why):
    if not ok:raise ValueError('live slots: '+why)


def patch(raw):
    """Interpose only in predict_action_batch, after saving the actor inputs."""
    check(hashlib.sha256(raw).hexdigest()==seeded.MODEL_SHA,'unpinned OFT model')
    src=raw.decode()
    a=src.index('    def predict_action_batch(')
    b=src.index('    def preprocess_for_train(',a)
    method=src[a:b]
    before='        # multimodal\n        mm_embeddings, mm_attention_mask = self._build_embedding('
    after='        logits_tensor[..., : self.vocab_size - self.config.n_action_bins] = -torch.inf'
    check(method.count(before)==method.count(after)==1 and
          method.index('forward_inputs = {')<method.index(before)<method.index(after)<
          method.index('torch.multinomial('),'prediction layout')
    left,right=method.index(before),method.index(after)
    # Keep the stock image preparation, transport, action sampler, and old
    # log probabilities. The headless model never reads hidden states later.
    import textwrap
    method=(method[:left]+
        '        _weaver_live = getattr(self, "_weaver_live_frame", None)\n'
        '        if _weaver_live is None or _weaver_live.take:\n'
        '            if _weaver_live is not None:\n'
        '                input_ids, attention_mask, pixel_values = _weaver_live.select(\n'
        '                    input_ids, attention_mask, pixel_values)\n'+
        textwrap.indent(method[left:right],'    ')+
        '        else:\n'
        '            logits_tensor = None\n'
        '        if _weaver_live is not None:\n'
        '            logits_tensor = _weaver_live.restore(logits_tensor,\n'
        '                self.vocab_size - self.config.n_action_bins, self.vocab_size)\n'+method[right:])
    payload=(src[:a]+method+src[b:]).encode()
    compile(payload,seeded.MODEL,'exec')
    return payload


class Frame:
    def __init__(self,active,previous=None):
        check(active==sorted(set(active)) and all(0<=x<16 for x in active),'invalid lane list')
        self.take=active
        self.cache=previous
        check(len(active)==16 or previous is not None,'no preceding distribution')
        self.selected=self.restored=False

    def select(self,ids,mask,pixels):
        import torch
        check(self.take and not self.selected and len(ids)==len(mask)==len(pixels)==16,'request shape or reuse')
        self.selected=True
        if len(self.take)==16:return ids,mask,pixels
        idx=torch.tensor(self.take,device=ids.device,dtype=torch.long)
        return tuple(x.index_select(0,idx) for x in (ids,mask,pixels))

    def restore(self,logits,left,right):
        import torch
        check(not self.restored and 0<=left<right,'duplicate restore or invalid action range')
        if self.take:
            check(self.selected and logits.ndim==3 and logits.shape[2]>=right and
                  tuple(logits.shape[:2])==(len(self.take),56),'unexpected output shape')
        else:
            check(not self.selected and logits is None,'unexpected work on empty batch')
        self.restored=True
        if len(self.take)==16:
            self.cache=(logits.shape[2],left,right,logits[...,left:right].detach().clone())
            return logits
        vocab,l,r,last=self.cache
        check((left,right)==(l,r) and tuple(last.shape)==(16,56,r-l),'distribution shape changed')
        if self.take:
            check(logits.shape[2]==vocab,'vocabulary changed')
            idx=torch.tensor(self.take,dtype=torch.long,device=last.device)
            last.index_copy_(0,idx,logits[...,left:right])
        output=last.new_full((16,56,vocab),-torch.inf)
        output[...,left:right]=last
        return output


def advance(state,source,wave,chunk,dones):
    """Done on action 8 still permits chunk 0 and excludes chunk 1."""
    import torch
    if chunk==0:
        current=[True]*16
    else:
        prev=state.get(source)
        check(prev is not None and prev[:2]==(wave,chunk-1),'source order or missing chunk')
        check(torch.is_tensor(dones) and dones.device.type=='cpu' and dones.dtype==torch.bool and
              tuple(dones.shape)==(16,8),'previous environment boundary')
        current=[ok and not finished for ok,finished in zip(prev[2],dones.any(1).tolist())]
    state[source]=(wave,chunk,current)
    return [i for i,ok in enumerate(current)if ok]


def compare(result,full,active):
    import torch
    def fields(x):
        return (x['forward_inputs']['action_tokens'].reshape(16,56)[active],
                x['prev_logprobs'].reshape(16,56)[active].float())
    a,p=fields(result)
    b,q=fields(full)
    equal=a==b
    check(p.numel()>0 and torch.isfinite(p).all() and torch.isfinite(q).all(),'shadow probability')
    diff=(p-q).abs()[equal]
    return dict(tokens=a.numel(),flips=int((~equal).sum()),rows=len(active),
                rows_changed=int((~equal).any(1).sum()),sum_abs_logp_same=float(diff.sum()),
                max_abs_logp_same=float(diff.max()) if diff.numel() else 0.)


def predict(worker,request,trace,source,wave,chunk,call):
    import torch
    from .terminal import eligible
    check(eligible(worker,trace['seed']),'ineligible training model or environment')
    current=trace.setdefault('_slots',{})
    dual=getattr(worker,'_weaver_interleave',False)
    lane=f'{source}/{wave%2}' if dual else source
    active=advance(current,lane,wave,chunk,request.dones)
    if not hasattr(worker,'_weaver_last_logits'):worker._weaver_last_logits={}
    previous=worker._weaver_last_logits.pop(lane,None)
    check((chunk==0)==(previous is None),'stale logits across waves')
    frame=Frame(active,previous)
    model=worker.hf_model
    check(getattr(model,'_weaver_live_frame',None)is None,'overlapping inference in one worker')
    # Preselected once per wave: first nonempty compact call after chunk 8 or 24.
    probes=trace.setdefault('_probes',{})
    key=f'{source}-{wave}'
    shadow=0<len(active)<16 and key not in probes and chunk>=8+16*(wave%2)
    if shadow:initial=torch.cuda.get_rng_state()
    model._weaver_live_frame=frame
    gate=None
    start=time.monotonic_ns()
    try:
        control=getattr(getattr(worker,'_weaver_recorder',None),'control',None)
        if control is None or (trace['step']!=9 and not (
                trace['step']>9 and getattr(control,'rolling',False))):
            result=call()
        else:
            result,gate=control.run(wave,chunk,len(frame.take),call)
    finally:
        del model._weaver_live_frame
    check(frame.restored,'policy did not consume frame')
    if chunk<63:worker._weaver_last_logits[lane]=frame.cache
    row=dict(active=active,physical=len(frame.take),predict_ns=time.monotonic_ns()-start)
    if getattr(frame,'single_full',False):
        check(len(active)==1 and frame.selected,'unexpected singleton route')
        row['single_full']=True
    if dual:row.update(predict_start_ns=start,bank=wave%2)
    if gate is not None:row['gate']=gate
    if shadow:
        probes[key]=chunk
        begin=time.monotonic_ns()
        target=torch.cuda.get_rng_state()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.set_rng_state(initial)
            original_length=getattr(worker,'_weaver_window',None)==40
            if original_length:
                check(getattr(model,'_weaver_window',None)==40 and not hasattr(model,'_weaver_full_reference'),
                      'unverified original-length reference')
                model._weaver_full_reference=True
            try:ref=call()
            finally:
                if original_length:del model._weaver_full_reference
            if original_length:row['full_reference']=True
            check(torch.equal(torch.cuda.get_rng_state(),target),'shadow used different CUDA stream length')
            row['shadow']=compare(result[1],ref[1],active)
            del ref
        check(torch.equal(torch.cuda.get_rng_state(),target),'shadow perturbed CUDA stream')
        row['shadow_ns']=time.monotonic_ns()-begin
    if getattr(worker, '_weaver_probe_rollout', False):
        from .probe_rollout import record
        record(worker, trace['step'], source, wave, chunk, frame, result[1])
    return result,row


def expected(ends,chunk):
    return [i for i,t in enumerate(ends)if not t or t>chunk*8]


def _read(path):
    check(path.resolve(strict=True)==path,'redirected evidence')
    return [json.loads(s)for s in path.read_bytes().splitlines()]


def evidence(work,steps):
    """Cross-check every logical request against independent simulator histories."""
    work=Path(work)
    out=[]
    for ci,native in enumerate(steps):
        step=native['step']
        ends={}
        for r in range(4):
            groups=[z for z in _read(work/'groups'/f'env{r}.jsonl') if z['cycle']==ci+1]
            check(len(groups)==32,'missing trajectory group')
            for w in range(16):
                a,b=groups[2*w:2*w+2]
                check((a['wave'],a['group'],b['wave'],b['group'])==(w,0,w,1),'wave order')
                ends[r,w]=a['first_success']+b['first_success']
        seen=set()
        tested=set()
        slots=physical=0
        hist=[0]*17
        stats=dict(tokens=0,flips=0,rows=0,rows_changed=0,max_abs_logp_same=0.,sum_abs_logp_same=0.)
        shadow_ns=0
        for r in range(4):
            stream=_read(work/'seeded_rollout'/f'rank{r}.jsonl')[ci]
            check(stream['step']==step and len(stream['draws'])==1024,'missing rollout')
            for draw in stream['draws']:
                s,w,c=draw['source'],draw['epoch'],draw['chunk']
                check((s,w,c) not in seen and (s,w)in ends and 0<=c<64,'invalid logical request')
                seen.add((s,w,c))
                row=draw['live']
                use=expected(ends[s,w],c)
                check(row['active']==use and row['physical']==len(use) and row['predict_ns']>0,
                      'scheduled an invalid lane or skipped a live lane')
                hist[len(use)]+=1
                slots+=len(use)
                physical+=row['physical']
                if 'shadow' in row:
                    z=row['shadow']
                    check(0<len(use)<16 and (s,w)not in tested and c>=8+16*(w%2) and
                          z['rows']==len(use) and z['tokens']==56*len(use) and
                          0<=z['flips']<=z['tokens'] and 0<=z['rows_changed']<=z['rows'] and
                          row['shadow_ns']>0 and all(math.isfinite(v)and v>=0 for v in z.values()),
                          'invalid shadow measurement')
                    shadow_ns+=row['shadow_ns']
                    tested.add((s,w))
                    for k,v in z.items():
                        if k.startswith('max_'):stats[k]=max(stats[k],v)
                        else:stats[k]+=v
        wanted={(s,w) for (s,w),times in ends.items()
                if any(0<len(expected(times,c))<16 for c in range(8+16*(w%2),64))}
        check(len(seen)==4096 and tested==wanted and stats['tokens']>0 and
              0<slots<=physical<65536,'incomplete active work or shadow coverage')
        out.append(dict(step=step,logical=65536,active=slots,physical=physical,
                        histogram=hist,shadow_calls=len(tested),shadow_seconds_sum=shadow_ns/1e9,
                        physical_including_shadow=physical+len(tested)*16,shadow=stats))
    return dict(valid=True,cycles=out)
