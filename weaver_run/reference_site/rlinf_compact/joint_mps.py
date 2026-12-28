"""Witness real training/rollout clients in each bounded overlap window."""
from functools import wraps
import os
from pathlib import Path
import subprocess
import time

from .interference import _write, PARTIES
from .variants import MID_REFRESH_DATA
from .static_probe import _check, _read, _snapshot, _clients, _birth


def _prefix(step):
    return '' if step==9 else f'd{step}-'


def _register(obj,role,step=9):
    import torch
    root=Path(obj.cfg.runner.logger.log_path).parent/'joint_clients'
    root.mkdir(exist_ok=True)
    rank=int(obj._rank)
    _check((role,rank)in PARTIES and root.resolve(strict=True)==root and
           9<=step<=13 and int(obj.version)==step-2,
           'unexpected owner or behavior during overlap')
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    _write(root/f'{_prefix(step)}{role}-{rank}.ready',dict(role=role,rank=rank,pid=os.getpid(),device=str(props.uuid),
          sm_count=props.multi_processor_count,client_cap=os.getenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'),
          start_ns=time.monotonic_ns()))


def _windows(target, refresh=False):
    _check(type(target)is int and target in (9,11,13) and type(refresh)is bool,'invalid overlap plan')
    return [s for s in range(9,target+1) if not (refresh and s==MID_REFRESH_DATA)]


def observe(cls,key,*,series=False,refresh=False,adaptive=False):
    _check(not (adaptive and refresh),'conflicting overlap policy')
    def wanted(obj,step):
        if step not in _windows(int(obj.cfg.runner.max_steps) if series else 9,refresh):
            return False
        if adaptive:
            from .freshness import admitted
            return admitted(Path(obj.cfg.runner.logger.log_path).parent,step)
        return True

    # These hooks only run after initialization or reload, never on CPU admission.
    _check(key in ('actor','worker') and not hasattr(cls,'_weaver_mps_peer'),'wrong peer')
    if key=='actor':
        original=cls._order_training_batch
        @wraps(original)
        def call(self,*args,**kwargs):
            step=int(self.version)+2
            if wanted(self,step):_register(self,'actor',step)
            return original(self,*args,**kwargs)
        cls._order_training_batch=call
    else:
        original=cls.generate_one_step
        @wraps(original)
        async def generate(self,*args,**kwargs):
            step=int(self.global_step)+1
            if wanted(self,step):_register(self,'infer',step)
            return await original(self,*args,**kwargs)
        cls.generate_one_step=generate
    cls._weaver_mps_peer=key


def _verify(folder,proof,target=9,*,refresh=False,adaptive=False):
    _check(type(target)is int and target in (9,11,13),'MPS window count')
    steps=_windows(target,refresh)
    if adaptive:
        from .freshness import admitted
        _check(not refresh,'conflicting overlap policy')
        steps=[s for s in steps if admitted(folder.parent,s)]
        _check({p.name for p in folder.glob('*.ready')}==
               {f'{_prefix(s)}{role}-{rank}.ready' for s in steps for role,rank in PARTIES},
               'unexpected overlap client')
    tags={_prefix(i)+phase for i in steps for phase in ('early','late')}
    _check(set(proof)==tags,'incomplete MPS registration')
    stop=0
    if refresh:_check(not any(folder.glob(f'd{MID_REFRESH_DATA}-*.ready')), 'unexpected D11 overlap client')
    for i in steps:
        prefix=_prefix(i)
        a,b=proof[prefix+'early'],proof[prefix+'late']
        _check(a['start_ns']>stop and a['workers']==proof['early']['workers'],'changed or stale MPS client')
        _verify_window(folder,i,prefix,a,b)
        stop=b['end_ns']


def _verify_window(folder,rollout_step,prefix,a,b):
    _check(a['workers']==b['workers'] and len(a['workers'])==8 and
           {(w['role'],w['rank'])for w in a['workers']}==set(PARTIES) and
           len({w['pid']for w in a['workers']})==8 and
           a['start_ns']<a['end_ns']<b['start_ns']<b['end_ns'],'changed MPS worker or invalid time')
    for w in a['workers']:
        role,r=w['role'],w['rank']
        name='actor' if role=='actor' else 'worker'
        step=rollout_step-1 if name=='actor' else rollout_step
        peer=_read(folder.parent/'lag_runner'/f'{name}-{r}-{step}.json')
        ready=_read(folder/f'{prefix}{role}-{r}.ready')
        _check((peer['role'],peer['rank'],peer['step'],peer['version'])==(name,r,step,rollout_step-2) and
               (ready['pid'],ready['role'],ready['rank'])==(w['pid'],role,r) and
               peer['start_ns']<=ready['start_ns']<=a['start_ns']<b['end_ns']<=peer['end_ns'],
               'MPS registration outside concurrent peer intervals')


def _next(folder,windows,completed,target,adaptive):
    # A later decision cannot be assumed while the driver is still running.
    # Skip confirmed fresh generations without waiting for their MPS clients.
    if adaptive:
        from .freshness import _marker,admitted
        while completed<len(windows):
            s=windows[completed]
            if not _marker(folder.parent,s).is_file():return target+1
            if admitted(folder.parent,s):break
            windows.pop(completed)
    return windows[completed] if completed<len(windows) else target+1


def monitor(child,folder,short,auth,retries,deadline,target=9,*,caps=None,refresh=False,adaptive=False):
    proof={}
    windows=_windows(target,refresh)
    _check(type(target)is int and target in (9,11,13),'MPS window count')
    next_check=0.
    attempts=0
    while child.poll() is None:
        now=time.monotonic()
        if now>=deadline:raise TimeoutError('MPS training deadline')
        if folder.exists():_check(folder.resolve(strict=True)==folder,'redirected MPS evidence')
        step=_next(folder,windows,len(proof)//2,target,adaptive)
        prefix=_prefix(step)
        paths={p:folder/f'{prefix}{p[0]}-{p[1]}.ready'for p in PARTIES}
        if step<=target and all(f.is_file()for f in paths.values()):
            ready={p:_read(f)for p,f in paths.items()}
            last=max(v['start_ns']for v in ready.values())
            early=len(proof)%2==0
            gap=30 if early else 300
            if time.monotonic_ns()>=last+gap*10**9:
                tag=prefix+('early'if early else 'late')
                try:
                    observed=_snapshot(short,auth,retries,child.pid,ready,caps)
                    proof[tag]=observed
                    _write(folder/f'{tag}.json',observed)
                except subprocess.TimeoutExpired:
                    attempts+=1
                    if attempts>3:raise
                    retries.append(dict(stage=tag,reason='query_timeout',attempt=attempts))
        elif not proof and now>=next_check:
            for pid in _clients(short,auth,retries):
                try:_birth(short,pid,child.pid)
                except (FileNotFoundError,ProcessLookupError):pass
            next_check=now+60
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:pass
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode,child.args)
    _verify(folder,proof,target,refresh=refresh,adaptive=adaptive)
    return proof
