"""Disposable probe on actual S8 data. Never run in a throughput arm.

Replay two compact micro-batches with no optimizer steps. Compare A/A,
determinism requested in warn-only mode B/B, A/B and the return to A.
Record the actual attention backward nodes, then isolate a single attention
call with fixed inputs and output gradient on each rank. Only statistics
leave the process. A changed computation path is not numerical equivalence.
An explicit strict-update arm replays the entire first optimizer partition,
with strict determinism in B, and compares private rounded optimizer steps.
"""
from collections import Counter
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import os
import math
import warnings

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from . import align


def flags():
    return (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled())


@contextmanager
def policy(setting):
    initial=flags()
    try:
        if setting in ('warn','strict'):
            torch.use_deterministic_algorithms(True,warn_only=setting=='warn')
        with sdpa_kernel(SDPBackend.MATH) if setting=='math' else nullcontext():
            yield
    finally:
        if flags()!=initial:
            torch.use_deterministic_algorithms(initial[0],warn_only=initial[1])


class _Local:
    """No distributed collectives inside operator-specific trials."""
    def __init__(self,device):
        self.device=device

    def reduce(self,values,*unused):
        return values


def _compare_one(x,y):
    return align._compare(_Local(x.device),[x.contiguous()],[y.contiguous()])


def _operator(tape,setting):
    def run():
        q,k,v=[x.detach().requires_grad_(True)for x in tape['qkv']]
        with policy(setting),torch.enable_grad():
            out=F.scaled_dot_product_attention(q,k,v,tape['mask'],0.,tape['causal'],**tape['opts'])
            node=type(out.grad_fn).__name__
            grad=torch.autograd.grad(out,(q,k,v),tape['dy'])
        return node,(out.detach(),*grad)
    node,a=run()
    node2,b=run()
    return dict(node=node,repeat_node=node2,versus_capture=_compare_one(tape['out'],a[0]),
                **{k:_compare_one(x,y)for k,x,y in zip(('output','dq','dk','dv'),a,b,strict=True)})


class Attention:
    """Observe a private actor process only. Never alter arguments or gradients."""
    def __init__(self,capture=False):
        self.capture=capture
        self.nodes=Counter()
        self.saved={}

    @contextmanager
    def watch(self):
        original=F.scaled_dot_product_attention

        def call(query,key,value,*args,**kwargs):
            y=original(query,key,value,*args,**kwargs)
            if query.ndim!=4 or not y.requires_grad:
                return y
            tag='language' if query.shape[1]==32 and query.shape[-1]==128 else 'other'
            node=type(y.grad_fn).__name__
            self.nodes[f'{tag}/{node}/{list(query.shape)}']+=1
            if not self.capture or tag in self.saved:
                return y
            mask=args[0]if args else kwargs.get('attn_mask')
            dropout=args[1]if len(args)>1 else kwargs.get('dropout_p',0.)
            causal=args[2]if len(args)>2 else kwargs.get('is_causal',False)
            opts={k:v for k,v in kwargs.items()if k not in ('attn_mask','dropout_p','is_causal')}
            if dropout or len(args)>3 or any(torch.is_tensor(v)for v in opts.values()):
                return y
            # Bound both retained storage and the quadratic math reference.
            tensors=[query,key,value,y,y]+([mask]if mask is not None else [])
            if (sum(x.numel()*x.element_size()for x in tensors)>1536*2**20 or
                    query.numel()//query.shape[-1]*key.shape[-2]>700_000_000):
                return y
            qkv=[q.detach().clone()for q in (query,key,value)]
            tape=dict(qkv=qkv,mask=mask.detach().clone()if mask is not None else None,
                      out=y.detach().clone(),opts=opts,causal=causal,node=node,
                      shape=list(query.shape),dtype=str(query.dtype),
                      strides=[list(v.stride())for v in (query,key,value)])
            self.saved[tag]=tape
            def gradient(dy):
                if 'dy'not in tape:
                    tape['dy']=dy.detach().clone()
                    tape['gradient_stride']=list(dy.stride())
                return None
            y.register_hook(gradient)
            return y
        with patch.object(F,'scaled_dot_product_attention',call):
            yield

    def isolated(self):
        data={}
        while self.saved:
            name,t=self.saved.popitem()
            out=data[name]={key:t[key]for key in ('shape','dtype','node','strides')}
            if 'dy'not in t:
                out['skipped']='no output gradient'
                continue
            out['same_qkv_strides']=out['strides']==[list(v.stride())for v in t['qkv']]
            out['same_dy_stride']=t['gradient_stride']==list(t['dy'].stride())
            for setting in ('native','strict','math'):
                try:
                    out[setting]=_operator(t,setting)
                except RuntimeError as exc:
                    # An unsupported strict kernel is a result, not a reason
                    # to label it deterministic or to skip the control arm.
                    if setting=='native' or isinstance(exc,torch.cuda.OutOfMemoryError):
                        raise
                    out[setting]=dict(unsupported=str(exc)[:350])
            del t
        return data


def probe(actor,physical,train,emit,*,rows=4096,strict_update=False):
    params=[p for g in actor.optimizer.param_groups for p in g['params']]
    grid=align._Grid(actor,params[0].device)
    steps=grid.local(lambda:align._check_optimizer(actor,params,grid),'repeat optimizer')
    grid.check(len(physical)>=2 and not flags()[0],'invalid repeat prefix or initial policy')
    phases={}; pairs={}; refs={}; shadow_refs={}
    initial=flags()
    workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG')
    if strict_update and grid.device.type=='cuda':
        grid.check(workspace==':4096:8','strict replay requires a configured cuBLAS workspace')
    saved=align._Replay(actor.model,grid.device)
    record=dict(event='backward_repeat',rank=grid.rank,phases=phases,pairs=pairs,
                scope='strict_update'if strict_update else 'warn_prefix',workspace=workspace,
                optimizer_before=list(steps),initial_flags=initial,restored=False)
    prefix=physical if strict_update else physical[:2]
    try:
        for label in ('a1','a2','b1','b2','a3'):
            grid.local(saved.restore,'restore RNG and buffers')
            mode=('strict'if strict_update else 'warn') if label.startswith('b')else 'native'
            trace=Attention(label=='a1'and not strict_update)
            with warnings.catch_warnings(record=True)as warning_log,policy(mode),trace.watch():
                warnings.simplefilter('once')
                observed=flags()
                stats,logp=align._measure(actor,prefix,rows,train,grid)
            alert=sorted({str(w.message)[:320]for w in warning_log if 'determin' in str(w.message).lower()})
            phases[label]=dict(stats,flags=observed,nodes=dict(trace.nodes),warnings=alert[:12])
            if label=='a1':tape=trace
            grid.check(all(p.grad is not None and p.grad.is_contiguous()for p in params),
                       'missing replay gradient')
            grads=[p.grad.detach()for p in params]
            if label in ('a1','b1'):
                refs[label]=([g.clone()for g in grads],logp)
            source='b1'if label=='b2'else 'a1'
            name={'a2':'aa','b1':'ab','b2':'bb','a3':'return'}.get(label)
            if name:
                g,r=refs[source]
                gd=align._compare(grid,g,grads)
                gd.pop('per_shard',None)
                pairs[name]=dict(gradient=gd,logprobs=align._compare(grid,[r],[logp]))
                del g,r
                if label=='b2':del refs['b1']
            del grads
            if strict_update:
                # Clip after recording the original gradients. The same native
                # Adam implementation and parameters are used on both sides.
                norm=float(actor._strategy.clip_grad_norm_(model=actor.model))
                grid.check(math.isfinite(norm) and norm>0,'nonfinite gradient norm')
                phases[label]['unclipped_grad_norm']=norm
                update=grid.local(lambda:align._shadow_step(actor.optimizer,params),'repeat shadow Adam')
                if name:
                    diff=align._compare(grid,shadow_refs[source],update,params)
                    diff.pop('per_shard',None)
                    pairs[name]['update']=diff
                if label in ('a1','b1'):shadow_refs[label]=update
                if label=='b2':del shadow_refs['b1']
                del update
            emit(dict(event='repeat_phase',rank=grid.rank,phase=label,**phases[label]))
        refs.clear()
        shadow_refs.clear()
        actor.optimizer.zero_grad(set_to_none=True)
        record['attention']=grid.local(tape.isolated,'isolated attention')
    finally:
        actor.optimizer.zero_grad(set_to_none=True)
        saved.restore()
    after=grid.local(lambda:align._steps(actor.optimizer,params),'counters after repeat')
    grid.check(steps==after and flags()==initial and all(p.grad is None for p in params),
               'replay leaked state')
    record.update(optimizer_after=list(after),restored=True)
    emit(record)
