"""Opt-in replay of the same real OFT inputs through every optimizer boundary.

This is a diagnostic training mode. Scores never replace rollout logprobs
or participate in autograd. Keep this module importable by CPU admission
without importing torch, numpy, Ray or RLinf.
"""
from functools import wraps
import hashlib
import json
from pathlib import Path
import time

from .variants import origin, protocol

RESET, MIXED, FIXED = 32, 128, 96


def check(ok, reason):
    if not ok:
        raise ValueError('fixed OFT probe: ' + reason)


def patch(payload):
    """The already pinned model returns a small slice only on probe forwards."""
    text = payload.decode('utf8')
    start = text.index('    def default_forward(')
    end = text.index('        return result\n', start)
    check('logits=action_logits, target=action_tokens' in text[start:end] and
          '_weaver_action_bins' not in text, 'unexpected scoring path')
    hook = '''        if kwargs.get("_weaver_action_bins", False):
            result["probe_logits"] = action_logits[
                ..., self.vocab_size - self.config.n_action_bins:self.vocab_size
            ].detach().clone()
'''
    out = text[:end] + hook + text[end:]
    compile(out, 'fixed_oft.py', 'exec')
    return out.encode()


def select(pool, behavior, seed):
    """Time-major before shuffle. First group members only, never cached dead slots."""
    import torch
    from .compact import _select
    ids = behavior['ids']
    fi = pool['forward_inputs']
    actual = fi['action_tokens'][ids].reshape(-1,8,7).long()
    check(torch.equal(actual, behavior['actions'] + behavior['left']), 'action identity')
    old = pool['prev_logprobs'][ids].reshape(-1,8,7)
    check(torch.equal(old, behavior['logp']), 'probability identity')
    valid = pool['loss_mask'][ids].view(-1,8)
    check(not (valid.any(1) & ~behavior['active']).any(), 'active lane mismatch')
    check(behavior['active'][:RESET].all(), 'missing initial observation')
    # An independent generator keeps actor, rollout and experiment RNG untouched.
    candidates = valid.any(1).nonzero().flatten()
    pick = candidates[torch.randperm(len(candidates),generator=torch.Generator().manual_seed(seed))[:MIXED]]
    choose = torch.cat((torch.arange(RESET), pick, torch.zeros(MIXED-len(pick),dtype=torch.long)))
    rows = ids[choose]
    mask = valid[choose].clone()
    # At reset, include all groups regardless of reward. Respect any early terminal.
    lengths = (pool['loss_mask_ratio'][rows[:RESET]].reshape(RESET,8)[:,0]*512).round().long()
    mask[:RESET] = torch.arange(8)[None,:] < lengths[:,None]
    mask[RESET+len(pick):] = False
    selected = _select({k:fi[k] for k in ('input_ids','attention_mask','pixel_values','action_tokens')},
                       rows, 16384)
    return dict(ids=rows, inputs=selected, mask=mask, old_logp=old[choose],
                adv=pool['advantages'][rows].reshape(-1,8), left=behavior['left'],
                actions=behavior['actions'][choose], behavior=behavior['logits'][choose],
                retained=valid[choose].any(1), mixed_rows=len(pick))


def score(actor, inputs):
    """Same B32 and autocast as training, sharded model through its public forward."""
    import torch
    from .align import _Replay
    device = torch.device(actor.device)
    saved = _Replay(actor.model,device)
    rows = len(inputs['action_tokens'])
    check(rows % 32 == 0 and actor.model.training, 'replay layout or model mode')
    results = []
    try:
        with torch.no_grad():
            for begin in range(0,rows,32):
                # OFT preprocess_for_train mutates its input dictionary.
                feed = {k:v[begin:begin+32].to(device,copy=True) for k,v in inputs.items()}
                with actor.amp_context:
                    res = actor.model(forward_inputs=feed, compute_logprobs=True, compute_values=False,
                                      compute_entropy=False, use_cache=False, temperature=1.6, top_k=-1,
                                      _weaver_action_bins=True)
                bins = res['probe_logits'].detach().reshape(32,8,7,256).float().cpu()
                check(torch.isfinite(bins).all(),'nonfinite action logits')
                results.append(bins)
                del feed,res
    finally:
        saved.restore()
    return torch.cat(results)


def loss_rows(items,mask,adv,micro):
    """Capture native values after RLinf has already made its clipping decision."""
    import torch
    if not items and not mask.any():
        clip = torch.zeros(32,8,7,dtype=torch.bool)
        z = torch.zeros_like(clip,dtype=torch.float32)
    else:
        check(len(items)==1,'missing or duplicate native loss')
        clip,used,z = (t.detach().cpu().reshape(32,8,7) for t in items.pop())
        check(torch.equal(used,mask[...,None].expand_as(used)),'loss mask mismatch')
    clip = clip & mask[...,None]
    z = z.masked_fill(~mask[...,None],0.)
    n = int(mask.sum())
    check(n==micro['valid_actions'] and
          abs(int(clip.sum())-7*n*micro['clip_fraction'])<.005 and
          abs(float(z.double().sum())/max(7*n,1)+micro['approx_kl'])<1.e-5,
          'native loss metrics disagree')
    return dict(clip=clip,log_ratio=z,mask=mask,adv=adv)


def _digest(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def _file(root,name):
    f=root/name
    check(f.resolve()==f,'redirected probe path')
    return f


def _save(root,name,payload):
    import torch
    f=_file(root,name)
    with f.open('xb') as stream:
        torch.save(payload,stream)
    return _digest(f)


def _fingerprint(inputs):
    import torch
    h=hashlib.sha256()
    for key,t in sorted(inputs.items()):
        h.update(repr((key,t.dtype,tuple(t.shape))).encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


class Observer:
    def __init__(self,actor,mode):
        self.work=Path(actor.cfg.runner.logger.log_path).parent
        self.root=self.work/'fixed_probe'
        self.rank=int(actor._rank)
        self.start=origin(protocol(mode))
        self.step=self.start
        self.anchor=None
        self.micros=[]
        self.u=4

    def begin(self,actor):
        from . import probe_rollout
        import torch
        self.step+=1
        step,r=self.step,self.rank
        check(self.u==4 and int(actor.version)==step-1 and not self.micros,'wrong entry clock')
        self.u=0
        pool,=actor.rollout_batches
        raw=probe_rollout.read(self.work,step,r)
        self.panel=select(pool,raw,20261229+4*(step-self.start)+r)
        self.inputs=self.panel.pop('inputs')
        if self.anchor is None:
            self.anchor={k:v[:FIXED].clone() for k,v in self.inputs.items()}
            self.anchor_sha=_fingerprint(self.anchor)
        check(_fingerprint(self.anchor)==self.anchor_sha,'anchor changed')
        self.sha=_fingerprint(self.inputs)
        self.files={}
        name=f'rollout-{step}-{r}.pt'
        self.files[name]=_digest(_file(self.root,name))
        name=f'panel-{step}-{r}.pt'
        self.files[name]=_save(self.root,name,dict(self.panel,inputs=self.inputs))
        self.feed={k:torch.cat([self.anchor[k],value]) for k,value in self.inputs.items()}

    def observe(self,actor,row,after):
        import torch
        from .lag_trace import _adam
        step,r=self.step,self.rank
        if after:
            self.u+=1
        u=self.u
        expected=4*(step-1)+u
        check(0<=u<=4 and row['step']==step and row['index']==max(0,u-1)
              and row['actor_version']==step-1 and _adam(actor)==expected,'Adam step mismatch')
        files=self.files if u==0 else {}
        if u:
            check(len(self.micros)==len(row['micro'])>0 and row['adam_after']==expected,
                  'training boundary mismatch')
            batch={k:torch.cat([m[k] for m in self.micros]) for k in self.micros[0]}
            name=f'train-{step}-{r}-{u}.pt'
            files[name]=_save(self.root,name,batch)
            self.micros.clear()
        before=time.monotonic_ns()
        logits=score(actor,self.feed)
        elapsed=time.monotonic_ns()-before
        check(_adam(actor)==expected and actor.model.training,'probe advanced optimizer or changed train mode')
        name=f'score-{step}-{r}-{u}.pt'
        files[name]=_save(self.root,name,dict(logits=logits,step=step,rank=r,u=u,adam=expected))
        entry=dict(step=step,rank=r,u=u,adam=expected,behavior=row['behavior_version'],
                   anchor_sha256=self.anchor_sha,panel_sha256=self.sha,files=files,
                   rows=self.panel['mixed_rows'],elapsed_ns=elapsed)
        with _file(self.root,f'actor-{r}.jsonl').open('a',encoding='utf8')as stream:
            stream.write(json.dumps(entry,allow_nan=False,separators=(',',':'))+'\n')
        if u==4:
            self.panel=self.feed=self.inputs=None


def install(cls,mode):
    from . import row_measure,compact
    check(not hasattr(cls,'_weaver_fixed_probe') and cls._weaver_lag_actor and
          not cls._weaver_row_measurement, 'unverified or duplicate installation')
    order,train,update=cls._order_training_batch,cls.train_micro_batch,cls.optimizer_step

    @wraps(order)
    def begin(self,*args,**kwargs):
        if not hasattr(self,'_weaver_probe_state'):
            self._weaver_probe_state=Observer(self,mode)
        state=self._weaver_probe_state
        with compact._rank_gate(self,'behavior probe'):
            state.begin(self)
        result=order(self,*args,**kwargs)
        state.observe(self,self._weaver_lag_batches[0],False)
        return result

    @wraps(train)
    def measured(self,micro_batch,metrics,*,is_last,global_batch_rows=None):
        mask=micro_batch['loss_mask'].detach().cpu().clone().reshape(32,8)
        adv=micro_batch['advantages'].detach().cpu().clone().reshape(32,8)
        with row_measure.capture() as sink:
            result=train(self,micro_batch,metrics,is_last=is_last,global_batch_rows=global_batch_rows)
        m=self._weaver_lag_batches[0]['micro'][-1]
        self._weaver_probe_state.micros.append(loss_rows(sink,mask,adv,m))
        return result

    @wraps(update)
    def after(self,*args,**kwargs):
        row=self._weaver_lag_batches[0]
        result=update(self,*args,**kwargs)
        self._weaver_probe_state.observe(self,row,True)
        return result

    cls._order_training_batch=begin
    cls.train_micro_batch=measured
    cls.optimizer_step=after
    cls._weaver_fixed_probe=mode


def evidence(work,steps,mode):
    """Queue verifier. Cross-check the actual optimizer ledger and every file."""
    root=Path(work)/'fixed_probe'
    start=origin(protocol(mode))
    sequence=[c['step'] for c in steps]
    check(sequence==list(range(start+1,start+len(steps)+1)) and len(steps) in (2,4,6),
          'incomplete series')
    anchors=[]
    elapsed=total=0
    files={}
    for rank in range(4):
        ledger=_file(root,f'actor-{rank}.jsonl')
        entries=list(map(json.loads,ledger.read_bytes().splitlines()))
        lag=list(map(json.loads,(Path(work)/'lag'/f'actor{rank}.jsonl').read_bytes().splitlines()))
        native={(x['step'],x['index']):x for x in lag if x['event']=='update'}
        check(len(entries)==5*len(steps) and len(native)==4*len(steps),'missing updates')
        files[ledger.name]=_digest(ledger)
        anchors.append(entries[0]['anchor_sha256'])
        for i,entry in enumerate(entries):
            step=sequence[i//5]
            u=i%5
            record=native[step,max(0,u-1)]
            check((entry['rank'],entry['step'],entry['u'],entry['adam'])==(rank,step,u,4*(step-1)+u)
                  and entry['adam']==record['adam_after' if u else 'adam_before']
                  and entry['behavior']==record['behavior_version'],'probe clocks differ')
            check(entry['anchor_sha256']==anchors[-1] and
                  entry['panel_sha256']==entries[i-u]['panel_sha256'] and
                  0<=entry['rows']<=MIXED and entry['elapsed_ns']>0,'changed inputs')
            names={f'score-{step}-{rank}-{u}.pt'}
            if u:
                names.add(f'train-{step}-{rank}-{u}.pt')
            else:
                names.update((f'rollout-{step}-{rank}.pt',f'panel-{step}-{rank}.pt'))
            check(set(entry['files'])==names,'missing probe files')
            for name in names:
                f=_file(root,name)
                digest=_digest(f)
                check(digest==entry['files'][name] and f.stat().st_size>0,'changed '+name)
                files[name]=digest
                total+=f.stat().st_size
            elapsed+=entry['elapsed_ns']
    return dict(valid=True,anchor_rows_per_rank=FIXED,reset_rows_per_rank=RESET,
                current_rows_per_rank=RESET+MIXED,anchor_sha256=anchors,updates=4*len(steps),
                rank_forward_ns=elapsed,total_bytes=total,sha256=files)
