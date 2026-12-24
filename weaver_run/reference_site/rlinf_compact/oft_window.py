"""Opt-in headless Spatial control. Keep all original tensors in the rollout.

Crop only masked positions between BOS and the instruction. The pinned OFT
predicts 56 actions at [-57:-1], including the last prompt token's position.
Only narrow the input to the vocabulary projection. Never bypass the language
model's forward, sharding hooks, checkpointed decoder or output float cast.
"""
from collections import Counter
from functools import wraps
import hashlib
import json
from pathlib import Path

from . import live,seeded_rollout

HF=Path('/mnt/data/lcx1/dong/rlinf-baseline-28dea4b/venv/lib/python3.11/site-packages/transformers/models/llama/modeling_llama.py')
SHA='3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e'
TALLY=Counter()


def check(cond,why):
    if not cond:raise ValueError('OFT action window: '+why)


def shorten(obj,ids,mask,enabled):
    import torch
    if not enabled or getattr(obj,'_weaver_full_reference',False):
        return ids,mask,False
    check((obj.action_dim,obj.num_action_chunks)==(7,8)and not hasattr(obj,'value_head'),
          'only headless 8x7 actions')
    check(ids.ndim==2 and mask.shape==ids.shape,'attention mask')
    if ids.shape[1]!=128 or mask[:,1:89].any().item():
        # An unanticipated longer prompt must survive in its entirety.
        TALLY['fallback_rows']+=ids.shape[0]
        return ids,mask,False
    # The input still has 16 rows here. Use the live selector, not the
    # incoming tensor shape. The full model still selects just that row.
    if getattr(obj,'_weaver_full_singleton',False):
        frame=getattr(obj,'_weaver_live_frame',None)
        if frame is not None and len(frame.take)==1:
            check(len(ids)==16 and not frame.selected and not frame.restored
                  and not getattr(frame,'single_full',False),'invalid live singleton boundary')
            frame.single_full=True
            TALLY['single_full']+=1
            return ids,mask,False
    def select(t):
        return torch.cat((t[:,:1],t[:,89:]),dim=1)
    return select(ids),select(mask),True


def project(language,enabled,**kw):
    if not enabled:return language(**kw)
    check(kw['inputs_embeds'].shape[1]==352 and kw['labels']is None and
          kw['past_key_values']is None and not kw.get('use_cache') and
          language.config.pretraining_tp==1,'unverified model or cache')
    count=0
    def slice_head(layer,inputs):
        nonlocal count
        count+=1
        hidden,=inputs
        check(count==1 and hidden.ndim==3 and hidden.shape[:2]==kw['inputs_embeds'].shape[:2],
              'head layout')
        return (hidden[:,-57:-1].contiguous(),)
    hook=language.lm_head.register_forward_pre_hook(slice_head)
    try:out=language(**kw)
    finally:hook.remove()
    check(count==1 and out.logits.ndim==3 and out.logits.shape[1]==56,'projection interception')
    TALLY['calls']+=1
    TALLY['rows']+=out.logits.shape[0]
    return out


def patch(raw,*,singleton=False):
    from .matched import replace_once
    check(hashlib.sha256(HF.read_bytes()).hexdigest()==SHA,'different Transformers implementation')
    src=live.patch(raw).decode()
    # Observations and the actor's forward_inputs are already saved before
    # either local view is narrowed. Original all-logit forwards stay intact.
    before='        n_prompt_tokens = input_ids.shape[-1] - 1'
    src=replace_once(src,before,
        '        input_ids, attention_mask, _short = _shorten(self, input_ids, attention_mask, True)\n'+before)
    before='        attention_mask = attention_mask.to(torch.long)\n        # llm inputs'
    src=replace_once(src,before,
        '        attention_mask = attention_mask.to(torch.long)\n'
        '        input_ids, attention_mask, _short = _shorten(self, input_ids, attention_mask,\n'
        '            compute_logprobs and not compute_values and not output_hidden_states and not use_cache)\n'
        '        # llm inputs')
    old='outputs = self.language_model(\n'
    check(src.count(old)==2,'expected two OFT language calls')
    src=src.replace(old,'outputs = _project(self.language_model, _short,\n')
    for name in ('logits_tensor','logits'):
        src=replace_once(src,name+' = outputs.logits[',name+' = outputs.logits if _short else outputs.logits[')
    here=Path(__file__).resolve().parent.parent
    src+=(f'\n\nimport sys as _w_sys\n_w_sys.path.insert(0,{str(here)!r})\n'
          'try:\n    from rlinf_compact.oft_window import shorten as _shorten, project as _project\n'
          'finally:\n    _w_sys.path.pop(0)\n'
          'OpenVLAOFTForRLActionPrediction._weaver_window=40\n')
    if singleton:src+='OpenVLAOFTForRLActionPrediction._weaver_full_singleton=True\n'
    compile(src,seeded_rollout.MODEL,'exec')
    return src.encode()


def save(obj,key,step,before):
    root=Path(obj.cfg.runner.logger.log_path).parent/'oft_window'
    root.mkdir(exist_ok=True)
    with (root/f'{key}-{obj._rank}-{step}.json').open('x',encoding='ascii')as f:
        json.dump(dict(TALLY-before),f)


def install(cls,key):
    check(key in ('actor','worker')and not hasattr(cls,'_weaver_window'),'peer hook')
    if key=='actor':
        train=cls.run_training
        @wraps(train)
        def measured(self,*args,**kwargs):
            step=int(self.version)+1
            before=TALLY.copy()
            out=train(self,*args,**kwargs)
            save(self,key,step,before)
            return out
        cls.run_training=measured
    else:
        generate=cls.generate_one_step
        @wraps(generate)
        async def measured(self,*args,**kwargs):
            step=int(self.global_step)+1
            before=TALLY.copy()
            out=await generate(self,*args,**kwargs)
            save(self,key,step,before)
            return out
        cls.generate_one_step=measured
    cls._weaver_window=40


def validate_count(log,key,calls,rows,probes,shadows,restored,*,singles=0):
    """Terminal value probes still run OFT on the original 16 logical lanes.

    They are recorded as unkeyed forwards by the sampler, separately from
    keyed actions. Whole-batch action shadows take the *untrimmed* path.
    A missing decision cannot be traded against a fallback row.
    """
    check(key in ('worker','actor')and calls>0 and rows>0 and 0<=probes and 0<=shadows,
          'unverified ledger')
    check(key=='worker'or not(probes or shadows),'unexpected actor probe')
    check(type(singles)is int and 0<=singles<=min(calls,rows)
          and (not singles or key=='worker'and restored),'singleton count or configuration')
    n=calls+probes-singles
    b=rows+16*probes-singles
    expected=dict(calls=n,rows=b)
    if singles:expected['single_full']=singles
    if restored:
        count=log.get('restored_sdpa',0)
        if key=='actor':
            check(32*n<=count<=64*n and b==32*n,'decoder depth or checkpoint replay')
            expected.update(restored_sdpa=count,restored_rows=32*count)
        else:
            expected.update(restored_sdpa=32*n,restored_rows=32*b)
            if shadows+singles:expected.update(original_sdpa=32*(shadows+singles))
    check(log==expected,'coverage or fallback')


def evidence(work,matched,*,restored=False,singleton=False):
    from .terminal import verify
    total=Counter()
    for i,step in enumerate((8,9)):
        batches=sum(x['micro_batches_per_rank']for x in matched['lag_trace']['cycles'][i]['updates'])
        for rank in range(4):
            events=live._read(work/'seeded_rollout'/f'rank{rank}.jsonl')[i]
            draws=[e['live']for e in events['draws']]
            check(all(e.get('full_reference')is True for e in draws if 'shadow'in e),'shadow reference')
            sizes=[e['physical']for e in draws if e['physical']]
            singles=sizes.count(1) if singleton else 0
            check(all(e.get('single_full',False)is (singleton and e['physical']==1)
                      for e in draws),'per-request singleton coverage')
            if singleton:total['single_full']+=singles
            unkeyed=verify(events)['probes']
            shadows=sum('shadow'in x for x in draws)
            total['probe_calls']+=unkeyed
            total['probe_rows']+=16*unkeyed
            for key,n,rows in (('actor',batches,batches*32),('worker',len(sizes),sum(sizes))):
                path=work/'oft_window'/f'{key}-{rank}-{step}.json'
                check(path.resolve(strict=True)==path,'redirected window receipt')
                ledger=json.loads(path.read_bytes())
                validate_count(ledger,key,n,rows,unkeyed if key=='worker'else 0,
                               shadows if key=='worker'else 0,restored,
                               singles=singles if key=='worker'else 0)
                if restored:
                    total[key+'_restored_sdpa']+=ledger['restored_sdpa']
                    total[key+'_original_sdpa']+=ledger.get('original_sdpa',0)
                total[key+'_calls']+=n
                total[key+'_rows']+=rows
    policy={}
    if singleton:
        check(restored and total['single_full']>0,'missing singleton treatment')
        policy=dict(single_full_length=440,single_projection_length=440,single_action_slice=[383,439])
    return dict(valid=True,prompt=40,length=352,attention_length=440 if restored else 352,
                projection_positions=[295,351],**policy,**total)
