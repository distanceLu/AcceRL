"""Isolate an invalid action distribution before it poisons a CUDA context.

No probability replacements, re-sampling, weights saved, or optimizer updates
on failure. A diagnostic forward, if needed, ends *before* multinomial and
does not rejoin the trajectory. Only installed in explicit inference-cap arms.
"""
from functools import wraps
from pathlib import Path
import json
import math
import os
import time

from . import live, seeded_rollout
from .variants import GUARDED, SHARE


class InvalidDistribution(FloatingPointError):
    pass


class DiagnosticStop(Exception):
    pass


def _check(ok,why):
    if not ok:raise ValueError('sampler guard: '+why)


def patch(raw):
    from .matched import replace_once
    base=live.patch(raw).decode()
    anchor='            sample_flat = torch.multinomial('
    base=replace_once(base,anchor,
        '            _guard = getattr(self, "_weaver_sampler_probe", None)\n'
        '            if _guard is not None:\n'
        '                _guard.observe(self, forward_inputs, logits_tensor, probs_flat, kwargs["temperature"], kwargs["top_k"])\n'
        +anchor)
    base+='\nOpenVLAOFTForRLActionPrediction._weaver_guard=True\n'
    compile(base,seeded_rollout.MODEL,'exec')
    return base.encode()


def statistics(probs,left,right,full):
    import torch
    _check(probs.ndim==2 and 0<=left<right<=probs.shape[1],'invalid support geometry')
    p=probs.detach()
    x=p[:,left:right]
    # Non-action logits have already been replaced by -inf, softmax then
    # exponentiated. Check the whole tensor on the first call and on error.
    mass=x.sum(-1)
    ok=torch.isfinite(mass)&((mass-1.).abs()<=1.e-3)&(x.amin(-1)>=0)
    if not full and bool(ok.all().item()):return dict(valid=True)
    bounds=torch.isfinite(p)&(p>=0)
    ok &= bounds.all(-1)&((p.sum(-1)-1.).abs()<=1.e-3)
    valid=bool(ok.all().item())
    bad=(~ok).nonzero().flatten()
    good=mass[torch.isfinite(mass)]
    return dict(valid=valid,rows=len(p),width=p.shape[1],invalid_rows=bad.numel(),
                first_bad_row=int(bad[0])if len(bad)else None,
                nan=int(p.isnan().sum()),inf=int(p.isinf().sum()),negative=int((p<0).sum()),
                min_finite_mass=float(good.min()) if good.numel()else None,
                max_finite_mass=float(good.max()) if good.numel()else None)


def inspect_first(module,name,inputs,out,state):
    import torch
    if state.get('first_bad')is not None:return
    if isinstance(out,tuple)and out:out=out[0]
    if not torch.is_tensor(out)or not out.is_floating_point():return
    good=torch.isfinite(out)
    state['visited']+=1
    if bool(good.all().item()):return
    index=int((~good).reshape(-1).to(torch.int8).argmax())
    z=dict(module=name,kind=type(module).__name__,shape=list(out.shape),dtype=str(out.dtype),
           invalid=out.numel()-int(good.sum()),first_index=index)
    state['first_bad']=z
    if inputs and torch.is_tensor(inputs[0]):
        x=inputs[0]
        z['input_finite']=bool(torch.isfinite(x).all().item())
        z['input_shape']=list(x.shape)
        if isinstance(module,torch.nn.Linear):
            z['weight_finite']=bool(torch.isfinite(module.weight).all().item())
            z['bias_finite']=module.bias is None or bool(torch.isfinite(module.bias).all().item())
            if z['input_finite'] and z['weight_finite'] and z['bias_finite']:
                row,col=divmod(index,module.out_features)
                v=x.reshape(-1,module.in_features)[row].detach().cpu().double()
                w=module.weight[col].detach().cpu().double()
                ref=float(v.dot(w))+(float(module.bias[col].detach())if module.bias is not None else 0.)
                z['reference_finite']=math.isfinite(ref)
                if math.isfinite(ref):z['reference_value']=ref


def attach(model,state):
    import torch
    state.update(visited=0,first_bad=None)
    hooks=[]
    for name,mod in model.named_modules():
        if isinstance(mod,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.LayerNorm,torch.nn.Embedding))or \
                type(mod).__name__ in ('LlamaSdpaAttention','LlamaRMSNorm','LlamaDecoderLayer','Attention','Block'):
            def watch(m,args,out,key=name):
                inspect_first(m,key,args,out,state)
            hooks.append(mod.register_forward_hook(watch))
    return hooks


class Probe:
    def __init__(self,worker,key,mode):
        import torch
        self.folder=Path(worker.cfg.runner.logger.log_path).parent/'timeline'
        self.first=key.epoch_id==0 and key.chunk_id==0
        rank=int(worker._rank)
        props=torch.cuda.get_device_properties(torch.cuda.current_device())
        self.data=dict(step=int(key.step_id)+1,wave=int(key.epoch_id),chunk=int(key.chunk_id),
                       source=int(key.env_rank),rank=rank,pid=os.getpid(),sm=props.multi_processor_count,
                       cap=int(os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE']),mode=mode)
        _check(self.data['cap']==SHARE[mode][1] and rank==int(key.env_rank),'unexpected role')
        self.calls=0
        self.inputs=None
        self.replaying=False

    def write(self,suffix):
        a=self.data
        p=self.folder/('finite-{rank}-{step}-{wave}-{chunk}-'.format(**a)+suffix+'.json')
        _check(p.resolve()==p,'redirected evidence')
        with p.open('x',encoding='ascii')as f:json.dump(a,f,allow_nan=False)

    def observe(self,model,fields,logits,probs,temp,top):
        import torch
        start=time.monotonic_ns()
        left,right=model.vocab_size-model.config.n_action_bins,model.vocab_size
        measurement=statistics(probs,left,right,self.first or self.replaying)
        if self.replaying:
            self.data['replay']['distribution']=measurement
            raise DiagnosticStop()
        self.calls+=1
        if measurement['valid']and not self.first:return
        self.data['check_ns']=time.monotonic_ns()-start
        self.data['distribution']=measurement
        self.data['input']=seeded_rollout._tensor_digest(fields['input_ids'],fields['attention_mask'],fields['pixel_values'])
        self.data['active_logits_finite']=bool(torch.isfinite(logits[...,left:right]).all().item())
        self.data['temperature']=float(temp)
        self.data['top_k']=int(top)
        self.data['call']=self.calls
        if measurement['valid']:
            self.write('ok')
            return
        self.write('bad')
        if self.first and self.calls==1:
            self.inputs={k:fields[k]for k in ('input_ids','attention_mask','pixel_values')}
        raise InvalidDistribution('invalid probability before multinomial, see finite receipt')

    def diagnose(self,model):
        import torch
        if self.inputs is None:return
        self.replaying=True
        state=self.data['replay']={}
        hooks=[]
        try:
            _check(not hasattr(model,'_weaver_live_frame'),'frame still active')
            state['pixels_finite']=bool(torch.isfinite(self.inputs['pixel_values']).all().item())
            with torch.no_grad():
                hooks=attach(model,state)
                model.predict_action_batch(**self.inputs,do_sample=True,
                                           temperature=self.data['temperature'],top_k=self.data['top_k'])
                raise AssertionError('replay did not stop at sampler')
        except DiagnosticStop:
            state['stopped_before_draw']=True
        except Exception as exc:
            state.update(error=type(exc).__name__,reason=str(exc)[:220])
        finally:
            for h in hooks:h.remove()
            self.inputs=None
            self.write('replay')


def install(cls,mode):
    _check(mode in GUARDED and not hasattr(cls,'_weaver_guard'),'unexpected worker')
    original=cls._predict_rollout_actions
    @wraps(original)
    def checked(self,request,*args,**kwargs):
        phase=kwargs.get('mode',args[0]if args else 'train')
        if phase!='train'or not request.sources:return original(self,request,*args,**kwargs)
        model=self.hf_model
        _check(getattr(model,'_weaver_guard',False)and not hasattr(model,'_weaver_sampler_probe'),'hook identity')
        probe=Probe(self,request.sources[0].key,mode)
        model._weaver_sampler_probe=probe
        try:
            answer=original(self,request,*args,**kwargs)
            _check(probe.calls in (1,2),'unobserved draw')
            return answer
        except InvalidDistribution:
            probe.diagnose(model)
            raise
        finally:
            del model._weaver_sampler_probe
    cls._predict_rollout_actions=checked
    cls._weaver_guard=True


def evidence(root,mode):
    records=[]
    for r in range(4):
        ref=live._read(root/'seeded_rollout'/f'rank{r}.jsonl')
        for step in (8,9):
            path=root/'timeline'/f'finite-{r}-{step}-0-0-ok.json'
            _check(path.resolve()==path,'redirected evidence')
            a=json.loads(path.read_bytes())
            p=a['distribution']
            _check(a['rank']==a['source']==r and a['step']==step and a['mode']==mode and a['cap']==SHARE[mode][1]
                   and a['input']==ref[step-8]['draws'][0]['input'] and a['active_logits_finite'] and
                   p['valid'] and p['invalid_rows']==p['nan']==p['inf']==p['negative']==0 and
                   (p['rows'],p['width'])==(896,32064),'incomplete or inconsistent guard')
            records.append(a)
    _check(not list((root/'timeline').glob('finite-*-bad.json')),'ignored failure')
    return dict(valid=True,first_draws=records)
