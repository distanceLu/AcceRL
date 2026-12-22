"""Witness real training/rollout clients during one bounded D8/D9 overlap."""
from functools import wraps
import os
from pathlib import Path
import subprocess
import time

from .interference import _write, PARTIES
from .static_probe import _check, _read, _snapshot, _clients, _birth


def _register(obj,role):
    import torch
    root=Path(obj.cfg.runner.logger.log_path).parent/'joint_clients'
    root.mkdir(exist_ok=True)
    rank=int(obj._rank)
    _check((role,rank)in PARTIES and root.resolve(strict=True)==root and int(obj.version)==7,
           'unexpected owner or behavior during overlap')
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    _write(root/f'{role}-{rank}.ready',dict(role=role,rank=rank,pid=os.getpid(),device=str(props.uuid),
          sm_count=props.multi_processor_count,client_cap=os.getenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'),
          start_ns=time.monotonic_ns()))


def observe(cls,key):
    # These hooks only run after initialization or reload, never on CPU admission.
    _check(key in ('actor','worker') and not hasattr(cls,'_weaver_mps_peer'),'wrong peer')
    if key=='actor':
        original=cls._order_training_batch
        @wraps(original)
        def call(self,*args,**kwargs):
            if int(self.version)==7:_register(self,'actor')
            return original(self,*args,**kwargs)
        cls._order_training_batch=call
    else:
        original=cls.generate_one_step
        @wraps(original)
        async def generate(self,*args,**kwargs):
            if int(self.global_step)==8:_register(self,'infer')
            return await original(self,*args,**kwargs)
        cls.generate_one_step=generate
    cls._weaver_mps_peer=key


def _verify(folder,proof):
    _check(set(proof)=={'early','late'},'incomplete MPS registration')
    a,b=proof['early'],proof['late']
    _check(a['workers']==b['workers'] and len(a['workers'])==8 and
           a['start_ns']<a['end_ns']<b['start_ns']<b['end_ns'],'changed MPS worker or invalid time')
    for w in a['workers']:
        role,r=w['role'],w['rank']
        name='actor' if role=='actor' else 'worker'
        step=8 if name=='actor' else 9
        peer=_read(folder.parent/'lag_runner'/f'{name}-{r}-{step}.json')
        ready=_read(folder/f'{role}-{r}.ready')
        _check((peer['role'],peer['rank'],peer['step'],peer['version'])==(name,r,step,7) and
               (ready['pid'],ready['role'],ready['rank'])==(w['pid'],role,r) and
               peer['start_ns']<=ready['start_ns']<=a['start_ns']<b['end_ns']<=peer['end_ns'],
               'MPS registration outside concurrent peer intervals')


def monitor(child,folder,short,auth,retries,deadline):
    proof={}
    paths={p:folder/f'{p[0]}-{p[1]}.ready' for p in PARTIES}
    next_check=0.
    attempts=0
    while child.poll() is None:
        now=time.monotonic()
        if now>=deadline:raise TimeoutError('MPS training deadline')
        if folder.exists():_check(folder.resolve(strict=True)==folder,'redirected MPS evidence')
        if len(proof)<2 and all(f.is_file()for f in paths.values()):
            ready={p:_read(f)for p,f in paths.items()}
            last=max(v['start_ns']for v in ready.values())
            gap=30 if not proof else 300
            if time.monotonic_ns()>=last+gap*10**9:
                tag='early' if not proof else 'late'
                try:
                    observed=_snapshot(short,auth,retries,child.pid,ready)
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
    _verify(folder,proof)
    return proof
