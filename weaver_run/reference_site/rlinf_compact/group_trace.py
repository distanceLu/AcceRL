"""Observation-only ledger for pinned Spatial GRPO with 4 x 16 environments.

The environment records its actual reset pair and first successes. The Actor
records its pre-filter lengths and post-filter action mask independently. No
extra fields travel through the RLinf channels. Matching uses the full ordered
256-trajectory signature of each source, not an assumed rank-to-rank mapping.
The queue can call evidence() without importing Torch, NumPy, RLinf or Ray.
"""
from collections import Counter
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import sys
import time

RANKS, WAVES, LANES, GROUP, HORIZON, CHUNK = 4, 16, 16, 8, 512, 8


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(obj):
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def _append(work, role, rank, entries):
    _check(work.is_absolute() and work.resolve(strict=True)==work and 0<=rank<RANKS, 'trace destination')
    folder=work/'groups'
    folder.mkdir(exist_ok=True)
    path=folder/f'{role}{rank}.jsonl'
    _check(not (folder.is_symlink() or path.is_symlink()), 'redirected trace')
    content=''.join(_json(dict(v,rank=rank))+'\n' for v in entries)
    with path.open('a',encoding='utf-8') as stream:
        stream.write(content)


def _location(obj, role):
    if role=='actor':
        return Path(obj.cfg.runner.logger.log_path).parent, int(obj._rank)
    cfg=Path(os.environ.get('LIBERO_CONFIG_PATH',''))
    if cfg.name=='libero-config' and cfg.is_absolute():
        return cfg.parent,int(obj.seed_offset)
    # Env config is also available if Ray removed the parent environment.
    video=Path(obj.cfg.video_cfg.video_base_dir)
    _check(video.parts[-3:]==('results','video','train'),'no environment run folder')
    return video.parents[2],int(obj.seed_offset)


def _failure(obj, role, exc):
    # Diagnostics must never prevent an optimizer step or break a collective.
    message=f'{type(exc).__name__}: {exc}'[:320]
    try:
        work,rank=_location(obj,role)
        _append(work,role,rank,[dict(event='error',error=message,time_ns=time.time_ns())])
    except Exception:
        print('Spatial group trace failure',role,message,file=sys.stderr,flush=True)


def _reset_state(env, obs, start, end):
    _check(env.cfg.task_suite_name=='libero_spatial' and not env.auto_reset
           and not env.ignore_terminations and env.cfg.max_episode_steps==HORIZON
           and env.num_envs==LANES and env.group_size==GROUP, 'unsupported environment geometry')
    groups=[]
    for left in range(0,LANES,GROUP):
        part=slice(left,left+GROUP)
        identity={}
        for key in ('main_images','wrist_images','states'):
            # Hash exactly what _wrap_obs returned, with no extra simulator calls.
            values=obs[key][part].detach().cpu().contiguous().numpy()
            _check(len(values)==GROUP,'reset tensor shape')
            h=hashlib.sha256(repr((str(values.dtype),values.shape)).encode())
            h.update(memoryview(values).cast('B'))
            identity[key]=h.hexdigest()
        groups.append(dict(task_id=int(env.task_ids[left]),trial_id=int(env.trial_ids[left]),
                           reset_sha256=identity))
    return dict(reset_start_ns=start,reset_end_ns=end,reset_s=(end-start)*1e-9,
                groups=groups,env_ns=0,chunk_ns=[],between_ns=[],last_ns=end)


def _group(success):
    # 0 means no success. 512 denotes a success on the very last action.
    _check(len(success)==GROUP and all(type(t) is int and 0<=t<=HORIZON for t in success),
           'invalid first-success steps')
    wins=sum(t>0 for t in success)
    keep=0<wins<GROUP
    actions=sum(t or HORIZON for t in success)
    rows=sum(((t or HORIZON)+CHUNK-1)//CHUNK for t in success)
    return dict(successes=wins,keep=keep,raw_actions=actions,raw_rows=rows,
                valid_actions=actions if keep else 0,live_rows=rows if keep else 0)


def _on_chunk(env,start,end):
    state=env._weaver_group_state
    if state is None:
        return
    state['env_ns']+=end-start
    state['chunk_ns'].append(end-start)
    state['between_ns'].append(start-state['last_ns'])
    state['last_ns']=end
    if len(state['chunk_ns'])<HORIZON//CHUNK:
        return
    _check(all(int(s)==HORIZON for s in env.elapsed_steps),'incomplete rollout wave')
    ordinal=getattr(env,'_weaver_group_wave',0)
    cycle,wave=divmod(ordinal,WAVES)
    entries=[]
    for local,identity in enumerate(state['groups']):
        part=slice(local*GROUP,(local+1)*GROUP)
        _check(all(t==identity['task_id'] for t in env.task_ids[part]) and
               all(i==identity['trial_id'] for i in env.trial_ids[part]),'inconsistent group reset')
        wins=[int(t) for t in env.success_episode_len[part]]
        _check([bool(w) for w in env.success_once[part]]==[t>0 for t in wins],'invalid success flag')
        row=dict(event='group',cycle=cycle+1,wave=wave,group=local,seed=int(env.seed),
                 first_success=wins,**identity,**_group(wins))
        # Timing is for the full 16-env wave, attached once, not once per group.
        if local==0:
            row['timing']=dict(reset_start_ns=state['reset_start_ns'],reset_end_ns=state['reset_end_ns'],
                               reset_s=state['reset_s'],finish_ns=end,env_s=state['env_ns']*1e-9,
                               chunk_ns=state['chunk_ns'],between_ns=state['between_ns'])
        entries.append(row)
    work,rank=_location(env,'env')
    _append(work,'env',rank,entries)
    env._weaver_group_wave=ordinal+1
    env._weaver_group_state=None


def install_env(cls):
    """Observe the pinned LiberoEnv without wrapping an evaluation job."""
    _check(not getattr(cls,'_weaver_group_trace',False),'duplicate environment trace')
    reset,chunk=cls.reset,cls.chunk_step

    @wraps(reset)
    def observed_reset(self,*args,**kwargs):
        start=time.time_ns()
        result=reset(self,*args,**kwargs)
        end=time.time_ns()
        if not self.is_eval:
            try:
                self._weaver_group_state=_reset_state(self,result[0],start,end)
            except Exception as exc:
                self._weaver_group_state=None
                _failure(self,'env',exc)
        return result

    @wraps(chunk)
    def observed_chunk(self,*args,**kwargs):
        start=time.time_ns()
        result=chunk(self,*args,**kwargs)
        end=time.time_ns()
        if not self.is_eval:
            try:
                _on_chunk(self,start,end)
            except Exception as exc:
                self._weaver_group_state=None
                _failure(self,'env',exc)
        return result

    cls.reset=observed_reset
    cls.chunk_step=observed_chunk
    cls._weaver_group_trace=True


def _actor_sample(batch,cycle):
    import torch
    with torch.no_grad():
        shape=(HORIZON//CHUNK,WAVES*LANES,CHUNK)
        mask=batch['loss_mask'].detach()
        sums=batch['loss_mask_sum'].detach()
        rewards=batch['rewards'].detach()
        _check(mask.shape==sums.shape==rewards.shape==shape and mask.dtype==torch.bool,
               'unexpected actor trajectory shape')
        # The pre-filter prefix length includes the ending action. The unmasked
        # reward can oscillate after success; only the terminal reward matters.
        lengths=sums[0,:,0].long()
        _check(bool(((lengths>=1)&(lengths<=HORIZON)).all()),'bad trajectory lengths')
        indices=torch.arange(HORIZON,device=mask.device).reshape(shape[0],1,CHUNK)
        prefix=indices<lengths[None,:,None]
        success=(rewards*prefix).sum(dim=(0,2))
        _check(bool(((success==0)|(success==5)).all()),'non-binary trajectory rewards')
        first=torch.where(success>0,lengths,0)
        _check(bool(((first>0)|(lengths==HORIZON)).all()),'unexpected early failure')
        active=mask[0,:,0]
        _check(torch.equal(mask,prefix & active[None,:,None]),'non-prefix filtered mask')
        return dict(event='actor',cycle=cycle,first_success=first.cpu().tolist(),
                    valid_actions=mask.sum(dim=(0,2)).cpu().tolist(),
                    live_rows=mask.any(dim=2).sum(dim=0).cpu().tolist(),
                    received_ns=time.time_ns())


def install_actor(cls):
    """Capture post-filter masks before the upstream shuffle or packing."""
    _check(not getattr(cls,'_weaver_group_trace',False),'duplicate actor trace')
    process=cls._process_received_rollout_batch

    @wraps(process)
    def observed(self,*args,**kwargs):
        result=process(self,*args,**kwargs)
        try:
            work,rank=_location(self,'actor')
            row=_actor_sample(result[0],int(self._training_round)+1)
            _append(work,'actor',rank,[row])
        except Exception as exc:
            _failure(self,'actor',exc)
        return result

    cls._process_received_rollout_batch=observed
    cls._weaver_group_trace=True


def _totals(rows):
    return dict(groups=len(rows),trajectories=GROUP*len(rows),
                successes=sum(r['successes'] for r in rows),
                kept_groups=sum(r['keep'] for r in rows),
                all_fail=sum(r['successes']==0 for r in rows),
                all_win=sum(r['successes']==GROUP for r in rows),
                raw_actions=sum(r['raw_actions']for r in rows),
                valid_actions=sum(r['valid_actions']for r in rows),
                live_rows=sum(r['live_rows']for r in rows))


def _summary(rows):
    tasks=[]
    for task in range(10):
        part=[r for r in rows if r['task_id']==task]
        tasks.append(dict(task_id=task,unique_trials=len({v['trial_id']for v in part}),**_totals(part)))
    return dict(**_totals(rows),by_task=tasks,
                schedule_sha256=_hash([(r['rank'],r['wave'],r['group'],r['task_id'],r['trial_id'])for r in rows]),
                reset_sha256=_hash([r['reset_sha256']for r in rows]))


def _signature(rows):
    wins=[s for row in rows for s in row['first_success']]
    valid=[(s or HORIZON) if row['keep'] else 0 for row in rows for s in row['first_success']]
    return (tuple(wins),tuple(valid),tuple((n+CHUNK-1)//CHUNK for n in valid))


def _cycle(env,actor,step,i):
    groups=LANES//GROUP
    size=WAVES*groups
    rows=[source[i*size:(i+1)*size]for source in env]
    observed=[]
    for rank,data in enumerate(rows):
        for k,row in enumerate(data):
            _check((row['cycle'],row['rank'],row['wave'],row['group'])==(i+1,rank,k//groups,k%groups),
                   'environment order changed')
            _check(0<=row['task_id']<10 and 0<=row['trial_id']<50,'task or trial out of range')
            _check(all(row[key]==n for key,n in _group(row['first_success']).items()),'invalid group counts')
        entry=actor[rank][i]
        _check(entry['cycle']==i+1 and entry['rank']==rank,'actor order changed')
        observed.append(tuple(tuple(entry[k]) for k in ('first_success','valid_actions','live_rows')))
    expected=[_signature(src) for src in rows]
    _check(Counter(observed)==Counter(expected),'actor and environment signatures disagree')
    matches=[[idx for idx,sig in enumerate(observed)if sig==s]for s in expected]
    flat=[v for src in rows for v in src]
    stats=_summary(flat)
    m=step['metrics']
    _check(stats['valid_actions']==m['post_filter_actions'],'loss mask actions disagree with TensorBoard')
    _check(stats['kept_groups']==m['kept_groups'],'retained groups disagree with TensorBoard')
    _check(stats['successes']==round(m['scalars']['env/success_once']*stats['trajectories']),
           'successes disagree with TensorBoard')
    return dict(step=step['step'],source_to_actor_candidates=matches,**stats),flat


def evidence(work,steps):
    """Summarize trace quality separately from training/checkpoint success."""
    result=dict(valid=False,errors=[],hashes={},cycles=[])
    try:
        _check(len(steps)>0,'empty step list')
        folder=Path(work)/'groups'
        groups={'actor':[],'env':[]}
        for role in groups:
            for rank in range(RANKS):
                path=folder/f'{role}{rank}.jsonl'
                _check(path.resolve()==path,'redirected trace log')
                raw=path.read_bytes()
                result['hashes'][path.name]=hashlib.sha256(raw).hexdigest()
                rows=[json.loads(line) for line in raw.splitlines()]
                failures=[item.get('error','unknown')for item in rows if item['event']=='error']
                _check(not failures,f'{path.name}: {failures[:1]}')
                count=len(steps)*(1 if role=='actor' else WAVES*(LANES//GROUP))
                _check(len(rows)==count,'unexpected record count '+path.name)
                groups[role].append(rows)
        all_rows=[]
        for i,step in enumerate(steps):
            cycle,rows=_cycle(groups['env'],groups['actor'],step,i)
            result['cycles'].append(cycle)
            all_rows.extend(rows)
        result.update(_summary(all_rows),valid=True)
    except Exception as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}'[:500])
    return result
