"""Reroute only the 16, paired 16, or 25 spawned LIBERO children of local
rank 0. All four CUDA model workers and all environment coordinators keep
their original devices. A separate mode records this change in provenance.
"""
import hashlib
import json
import os
from pathlib import Path

FIELDS=('CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID','EGL_DEVICE_ID')


def need(ok,reason):
    if not ok:raise ValueError('renderer route: '+reason)


def destination(rank,slot,width):
    need(type(slot)is int and type(rank)is int and width in (16,25,32)
         and rank in range(4)and slot in range(width),'unsupported vector')
    return rank if rank else 1+slot%3


def route(slot,width,folder):
    origin=os.environ.get(FIELDS[0])
    need(origin in ('0','1','2','3') and all(os.environ.get(k)==origin for k in FIELDS)
         and os.environ.get('MUJOCO_GL')=='egl','unsupported card mapping')
    rank=int(origin)
    target=destination(rank,slot,width)
    need(folder.resolve()==folder,'redirected ledger')
    folder.mkdir(exist_ok=True)
    # This runs in the single-purpose spawn target. No environment changes in
    # a Ray worker, trainer, rollout model, server, or a shared parent process.
    for k in FIELDS:os.environ[k]=str(target)
    ledger=dict(rank=rank,slot=slot,destination=target,width=width,pid=os.getpid())
    with (folder/f'{rank}-{slot}.json').open('x')as f:json.dump(ledger,f)
    return ledger


def child(slot,width):
    from multiprocessing import current_process
    need(current_process().daemon,'only spawned simulator workers')
    work=Path(os.environ['HOME']).parent
    need(work.name in ('train1','greedy','stochastic')and work.resolve(strict=True)==work
         and work.parent.parent==Path('/mnt/data/lcx1/dong/WEAVER/experiments')
         and Path(os.environ['XDG_CACHE_HOME'])==work/'cache','unexpected private directory')
    route(slot,width,work/'render_lanes')


def patch(raw,width):
    from .matched import FILES,replace_once
    name,_,digest=FILES['reset']
    need(width in (16,25,32)and hashlib.sha256(raw).hexdigest()==digest,'different upstream LIBERO implementation')
    src=raw.decode('utf8')
    src=replace_once(src,'        is_libero_mem: bool = False,\n    ):\n        ctx = multiprocessing.get_context("spawn")',
       '        is_libero_mem: bool = False,\n        renderer_slot: int = -1,\n    ):\n        ctx = multiprocessing.get_context("spawn")')
    src=replace_once(src,'        self.process = ctx.Process(target=_worker, args=args, daemon=True)',
       '        self.process = ctx.Process(target=_weaver_renderer, args=(renderer_slot,*args), daemon=True)')
    key='        def worker_fn(fn: Callable[[], gym.Env]) -> ReconfigureSubprocEnvWorker:'
    if width==32:
        # One Ray environment actor owns both B16 vectors. Never infer the
        # bank from child PIDs or from the order in which they finish.
        src=replace_once(src,key,
            '        bank = ReconfigureSubprocEnv._weaver_bank_count\n'
            '        if len(env_fns)!=16 or bank not in (0,1):\n'
            '            raise ValueError("unexpected renderer bank")\n'
            '        ReconfigureSubprocEnv._weaver_bank_count += 1\n'
            '        slots = iter(range(16*bank,16*(bank+1)))\n'+key)
        src+='\nReconfigureSubprocEnv._weaver_bank_count=0\n'
    else:
        src=replace_once(src,key,f'        assert len(env_fns)=={width}\n        slots=iter(range({width}))\n'+key)
    src=replace_once(src,'                fn, share_memory=False, is_libero_mem=is_libero_mem',
                         '                fn, share_memory=False, is_libero_mem=is_libero_mem, renderer_slot=next(slots)')
    here=Path(__file__).resolve().parent.parent
    src+=(f'\n\ndef _weaver_renderer(slot,*args):\n'
          '    import sys\n'
          f'    sys.path.insert(0,{str(here)!r})\n'
          '    try:\n'
          '        from rlinf_compact.render_route import child\n'
          '    finally:\n'
          '        sys.path.pop(0)\n'
          f'    child(slot,{width})\n'
          '    return _worker(*args)\n'
          f'ReconfigureSubprocEnv._weaver_redirect={width}\n')
    compile(src,name,'exec')
    return src.encode()


def evidence(work,width):
    folder=work/'render_lanes'
    need(folder.resolve(strict=True)==folder,'untrusted directory')
    counts=[0]*4;files={}
    expected={f'{r}-{i}.json'for r in range(4)for i in range(width)}
    need({f.name for f in folder.iterdir()}==expected,'incomplete render slots')
    for r in range(4):
        for slot in range(width):
            path=folder/f'{r}-{slot}.json'
            need(path.resolve(strict=True)==path,'redirected worker proof')
            raw=path.read_bytes()
            j=json.loads(raw)
            dest=destination(r,slot,width)
            need((j['rank'],j['slot'],j['width'],j['destination'])==(r,slot,width,dest)
                 and isinstance(j['pid'],int)and j['pid']>0,'wrong worker routing')
            counts[dest]+=1
            files[path.name]=hashlib.sha256(raw).hexdigest()
    return dict(valid=True,width=width,simulators_by_device=counts,sha256=files)
