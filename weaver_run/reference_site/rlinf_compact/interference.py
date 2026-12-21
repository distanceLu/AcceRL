"""One-cycle diagnostic. No new optimizer steps, no policy-lagged training.

A probe is started only *after* all real trajectories have been delivered.
The rollout process keeps its real S7 model loaded. Actor probes happen inside
the first actual S8 compact batch while model and optimizer are resident. The
clock is shared by all eight processes on this one host. Do not use the outer
time/step or the delayed rollout handle as an asynchronous training speedup.
"""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

MODE='spatial10-profile-interference'
MPS100=MODE+'-mps100'
PROBES=(MODE,MPS100)
RUNNER='rlinf/runners/embodied_runner.py'
SHA='56042d29ce101d74bd31aff026b0220faa64c516f217c453bea65ae5487caff3'
ANCHOR=('                    self.actor.recv_rollout_trajectories(\n'
        '                        input_channel=self.actor_channel\n'
        '                    ).wait()\n'
        '                    rollout_handle.wait()\n')
SINK='                    actor_training_metrics = actor_training_handle.wait()\n'
PLAN=(('warm_train',2,0),('warm_infer',0,4),
      ('E0a',6,0),('E1a',0,44),('E2a',6,44),
      ('E2b',6,44),('E1b',0,44),('E0b',6,0))
PARTIES=tuple((role,r)for role in ('actor','infer')for r in range(4))


def _check(ok,error):
    if not ok:raise ValueError('interference: '+error)


def patch_runner(raw):
    _check(raw.count(ANCHOR)==raw.count(SINK)==1 and raw.index(ANCHOR)<raw.index(SINK),'runner boundary drift')
    return raw.replace(ANCHOR,ANCHOR.rsplit('                    rollout_handle.',1)[0]).replace(
        SINK,SINK+'                    rollout_handle.wait()\n')


def prepare(destination,source):
    raw=(source/RUNNER).read_bytes()
    _check(hashlib.sha256(raw).hexdigest()==SHA,'runner revision')
    patch=patch_runner(raw.decode()).encode()
    compile(patch,RUNNER,'exec')
    with (destination/'interference_runner.py').open('xb')as f:f.write(patch)
    return hashlib.sha256(patch).hexdigest()


def _write(path,data):
    draft=path.with_name(path.name+'.writing')
    with draft.open('xb')as f:f.write(json.dumps(data,allow_nan=False).encode())
    _check(not path.exists(),'duplicate receipt')
    for i in range(10):
        try:
            draft.rename(path)
            return
        except PermissionError:
            if i==9 or os.name!='nt':raise
            time.sleep(.01)


def _await_all(root,files,deadline):
    while not all(p.is_file() for p in files):
        if time.monotonic()>deadline or any(root.glob('abort-*.json')):
            raise TimeoutError('peer failed or phase timed out: '+files[0].name)
        yield .018


def _protocol(root,role,rank,device,probe,begin,finish,sm_count=0):
    """All participants use the same phase clock, including each idle peer."""
    _check((role,rank)in PARTIES and root.is_absolute() and root.resolve()==root,'peer or path')
    root.mkdir(exist_ok=True)
    try:
        for tag,a,b in PLAN:
            deadline=time.monotonic()+720
            stem=f'{tag}-{role}-{rank}'
            begin()
            _write(root/(stem+'.ready'),dict(device=device,pid=os.getpid(),sm_count=sm_count,
                  client_cap=os.getenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'),role=role,rank=rank))
            go=root/(tag+'.start')
            if role=='actor' and rank==0:
                files=[root/f'{tag}-{who}-{r}.ready'for who,r in PARTIES]
                yield from _await_all(root,files,deadline)
                places=[[json.loads((root/f'{tag}-{who}-{r}.ready').read_bytes())['device']
                         for r in range(4)] for who in ('actor','infer')]
                _check(len(set(places[0]))==4 and set(places[0])==set(places[1]),'expected one peer per GPU')
                if tag=='warm_train' and os.getenv('WEAVER_STATIC_PROBE')=='1':
                    yield from _await_all(root,[root/'static-approved.flag'],deadline)
                _write(go,dict(start=time.monotonic_ns()+300_000_000))
            yield from _await_all(root,[go],deadline)
            start=json.loads(go.read_bytes())['start']
            while (left:=start-time.monotonic_ns())>0:
                yield min(.015,left/1e9)
            row=dict(phase=tag,role=role,rank=rank,device=device,start_ns=time.monotonic_ns(),wall_start_ns=time.time_ns())
            if role=='actor' and a:row['actor']=probe(a)
            if role=='infer' and b:
                runs=[]
                for i in range(b):
                    before=time.monotonic_ns()
                    x=probe(i)
                    runs.append(dict(x,begin_ns=before,finish_ns=time.monotonic_ns()))
                row['infer']=runs
            row.update(finish())
            row.update(end_ns=time.monotonic_ns(),wall_end_ns=time.time_ns())
            _write(root/(stem+'.json'),row)
            yield from _await_all(root,[root/f'{tag}-{who}-{r}.json'for who,r in PARTIES],deadline)
    except BaseException as exc:
        _write(root/f'abort-{role}-{rank}.json',dict(error=type(exc).__name__))
        raise


def _session(worker,role,probe):
    import torch
    rank=int(worker._rank)
    device=torch.cuda.current_device()
    props=torch.cuda.get_device_properties(device)
    identity=str(props.uuid)
    _check(identity and identity!='None','missing device UUID')
    root=Path(worker.cfg.runner.logger.log_path).parent/'interference'

    def begin():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def finish():
        torch.cuda.synchronize(device)
        free,total=torch.cuda.mem_get_info(device)
        return dict(peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device),free=free,total=total)

    _check((worker._weaver_match[0]==MPS100)==(os.getenv('WEAVER_STATIC_PROBE')=='1'),'MPS scope')
    return _protocol(root,role,rank,identity,probe,begin,finish,int(props.multi_processor_count))


def run_actor(worker,replay):
    for pause in _session(worker,'actor',replay):time.sleep(pause)


async def run_infer(worker,replay):
    # Keep the event loop alive while the original actor channel drains.
    for pause in _session(worker,'infer',replay):await asyncio.sleep(pause)


def _fingerprint(x):
    return isinstance(x,str) and len(x)==64 and set(x)<=set('0123456789abcdef')


def quantiles(values):
    z=sorted(values)
    _check(z and all(math.isfinite(v) and v>0 for v in z),'nonpositive or nonfinite timer')
    return dict(n=len(z),mean=statistics.mean(z),**{f'p{n}':z[math.ceil(len(z)*n/100)-1]for n in (50,95,99)})


def analyze(rows):
    indexed={(x['phase'],x['role'],x['rank']):x for x in rows}
    _check(len(rows)==len(indexed)==len(PLAN)*8,'incomplete phase')
    clocks={};devices={};actor={};infer={};wrong=probs=0
    seen_end=0
    for tag,a,b in PLAN:
        phase=[indexed[tag,w,r]for w,r in PARTIES]
        for row in phase:
            role=row['role'];r=row['rank']
            _check(devices.setdefault((role,r),row['device'])==row['device'],'device changed')
            _check(row['end_ns']>=row['start_ns']>=seen_end,'invalid phase ordering')
            _check(0<row['peak_allocated']<=row['peak_reserved']<=row['total'],'memory counters')
        busy=[z for z in phase if z['role']=='actor'and a or z['role']=='infer'and b]
        first=min(z['start_ns']for z in busy);last=max(z['end_ns']for z in busy)
        seen_end=max(z['end_ns']for z in phase)
        skew=(max(z['start_ns']for z in busy)-first)/1e9
        _check(skew<1 and last>first,'phase clock skew')
        stats=dict(wall_s=(last-first)/1e9,skew_s=skew)
        for role,count in [('actor',a),('infer',b)]:
            if not count:continue
            participants=[z for z in phase if z['role']==role]
            times=[]
            stats[role+'_span_s']=(max(z['end_ns']for z in participants)-min(z['start_ns']for z in participants))/1e9
            for z in participants:
                r=z['rank'];x=z[role]
                if role=='actor':
                    digest=x['input_sha256']
                    _check(_fingerprint(digest) and actor.setdefault((r,a),digest)==digest and
                           x['finite'] and len(x['micro_s'])==a,'actor replay')
                    times.extend(x['micro_s'])
                else:
                    _check(len(x)==b and len({w['source_key']for w in x})==4,'infer replay')
                    for j,v in enumerate(x):
                        key=(v['source_key'],v['input_sha256'])
                        _check(_fingerprint(key[1]) and infer.setdefault((r,j%4),key)==key,'infer input')
                        if b==44:
                            wrong+=int(not v['tokens_match'])
                            probs+=int(not v['logp_match'])
                        times.append(v['seconds'])
            stats[role+'_s']=quantiles(times)
        if a and b:
            stats['overlap_s']=(min(max(z['end_ns']for z in busy if z['role']==w)for w in ('actor','infer'))
                                -max(z['start_ns']for z in busy))/1e9
            _check(stats['overlap_s']>0,'no measured overlap')
        clocks[tag]=stats
    _check(len({devices[k]for k in devices})==4 and all(len({devices[w,r]for r in range(4)})==4
           for w in ('actor','infer')),'placement')
    def avg(kind,key):return statistics.mean(clocks[kind+i][key]for i in 'ab')
    aa=avg('E0','wall_s');ii=avg('E1','wall_s');cc=avg('E2','wall_s')
    return dict(valid=True,phases=clocks,actor_only_s=aa,infer_only_s=ii,concurrent_s=cc,
                overlap_speedup=(aa+ii)/cc,actor_slowdown=avg('E2','actor_span_s')/avg('E0','actor_span_s'),
                infer_slowdown=avg('E2','infer_span_s')/avg('E1','infer_span_s'),
                timed_requests=4*4*44,token_mismatches=wrong,logp_mismatches=probs,
                diagnostic_only=True)


def evidence(work):
    root=Path(work)/'interference'
    _check(root.resolve()==root and not list(root.glob('abort-*.json')),'interrupted')
    return analyze([json.loads(p.read_bytes()) for p in sorted(root.glob('*.json'))])
