"""Private client caps and paired host/GPU clocks for the two-step GRPO path.

The driver prepares a read-only cluster overlay. Limits must be passed to Ray
before either worker initializes CUDA. No MPS server controls are used here.
Timing is always on for these arms. Only the explicitly tagged diagnostic
instruments CUDA, and only rank 0 of the two owned workers on physical GPU 4.
"""
import ctypes
from functools import wraps
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import threading
import time

from .variants import PACED, SHARE, TRACES, ACTOR_LANES, FORECAST, ACTIVE_FEEDBACK, PAIR_MPS, PRESSURE_MODES, PAIR_SKEW, FIXED56, SPAN_SHARED, SPAN_DYNAMIC, SPAN_BUDGET, SPAN_REFRESH3, ADAPTIVE_SPANS, MID_REFRESH_DATA

CLUSTER='rlinf/scheduler/cluster/cluster.py'
WORKERS='rlinf/scheduler/worker/worker_group.py'
PIN={CLUSTER:'a1f69cc1a2f74c39cd8141b28a1163cf0dd40cecaa184b4e7070b001baea6019',
     WORKERS:'21509386fead9079600e0e332fd8449915edd2eb013dd9de7754c35035f27dc6'}
NSYS='/usr/local/cuda-13.0/bin/nsys'
NVTX='/mnt/data/lcx1/dong/rlinf-baseline-28dea4b/venv/lib/python3.11/site-packages/nvidia/nvtx/lib/libnvToolsExt.so.1'
TOOLS={NSYS:'7bcae8a7ea636e62fdbf53e4df87fe0348efe70ed6630b6a47ef79d6312a4786',
       NVTX:'c498fcbab0202886c27a0adeac44abf233ade03d30680ffa2d2abe93ab88d913'}
GROUPS={'ActorGroup':'actor','RolloutGroup':'infer'}
CAP='CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'
WINDOW_NS=(65_000_000_000,185_000_000_000)


def _check(value,reason):
    if not value:raise ValueError('paired timeline: '+reason)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def prepare(source,mode):
    _check(mode in SHARE,'unknown mode')
    for name,digest in PIN.items():
        _check(_hash((source/name).read_bytes())==digest,'source drift in '+name)
    if mode in TRACES:
        for name,digest in TOOLS.items():
            _check(_hash(Path(name).read_bytes())==digest,'tool drift in '+name)
    anchor='        runtime_env_vars = {\n            key: value\n            for key, value in merged_env_vars.items()'
    src=(source/CLUSTER).read_text(encoding='utf-8')
    _check(src.count(anchor)==1,'cluster anchor')
    line=('        python_interpreter_path = _weaver_role(merged_env_vars, worker_rank,\n'
          '                                                 python_interpreter_path, Cluster._weaver_share)\n')
    # No job-specific path goes into the patch. CPU admission and the
    # training process must independently build the exact same bytes.
    root=Path(__file__).resolve().parent.parent
    src=src.replace(anchor,line+anchor)+(
        f'\n\nimport sys as _wsys\n_wsys.path.insert(0,{str(root)!r})\n'
        'try:\n    from rlinf_compact.coexist import allocate as _weaver_role\n'
        'finally:\n    _wsys.path.pop(0)\n'
        f'Cluster._weaver_share={mode!r}\n')
    compile(src,CLUSTER,'exec')
    return src.encode()


def _dir():
    path=Path(os.environ['WEAVER_SHARE_ROOT'])
    _check(path.is_absolute() and path.resolve(strict=True)==path and path.is_dir()
           and path.name=='timeline'and path.parent.name=='train1','private output directory')
    return path


def allocate(env,rank,python,mode):
    role=GROUPS.get(env.get('GROUP_NAME'))
    if role is None:return python  # no changes to simulator, manager or Ray
    _check(mode in SHARE and type(rank)is int and rank in range(4)and
           (env.get('RANK'),env.get('WORLD_SIZE'))==(str(rank),'4'),'unexpected placement')
    env[CAP]=str(SHARE[mode][role=='infer'])
    if mode not in TRACES or rank!=0:return python
    _check(PurePosixPath(python).is_absolute() and len(shlex.split(python))==1,'nested profiler')
    env['NSYS_NVTX_PROFILER_REGISTER_ONLY']='0'
    return shlex.join([NSYS,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                       '--capture-range=nvtx','--nvtx-capture=WEAVER_SLICE','--capture-range-end=stop',
                       '--kill=none','--wait=primary','--cuda-event-trace=false',
                       '--output='+str(_dir()/role),python])


class Window:
    """Align two independent reports with repeated host markers on one machine."""
    def __init__(self,root,role):
        self.role=role
        self.ready=root.parent/'joint_clients'/'actor-0.ready'
        self.zero=self.lib=self.thread=None
        self.done=False

    def begin(self,index):
        if self.done:return False
        if self.zero is None:
            if not self.ready.exists():return False
            self.zero=json.loads(self.ready.read_bytes())['start_ns']
        age=time.monotonic_ns()-self.zero
        if age<WINDOW_NS[0]:return False
        if age>=WINDOW_NS[1]:
            self.close()
            return False
        if self.lib is None:
            self.thread=threading.get_ident()
            self.lib=ctypes.CDLL(NVTX)
            self.lib.nvtxRangePushA(b'WEAVER_SLICE')
        _check(self.thread==threading.get_ident(),'cross-thread NVTX push')
        self.lib.nvtxRangePushA(f'WVR|{self.role}|{index}|{time.monotonic_ns()}'.encode())
        return True

    def end(self):
        _check(self.thread==threading.get_ident(),'cross-thread NVTX pop')
        self.lib.nvtxRangePop()
        if time.monotonic_ns()-self.zero>=WINDOW_NS[1]:self.close()

    def close(self):
        if self.lib is not None:
            _check(self.thread==threading.get_ident(),'cross-thread capture')
            self.lib.nvtxRangePop()
            self.lib=None
        self.done=True


class Recorder:
    def __init__(self,obj,role,mode):
        self.rank=int(obj._rank)
        self.role=role
        self.index=0
        self.buffer=[]
        root=Path(obj.cfg.runner.logger.log_path).parent/'timeline'
        _check(root==_dir() and self.rank in range(4) and
               os.environ.get(CAP)==str(SHARE[mode][role=='infer']),'incorrect role at first call')
        self.output=root/f'{role}{self.rank}.jsonl'
        _check(not os.path.lexists(self.output),'stale events')
        self.window=Window(root,role) if mode in TRACES and self.rank==0 else None
        self.control=None
        self.actor_control=None
        if mode in SPAN_DYNAMIC:
            from . import horizon
            if role=='actor':
                self.actor_control=horizon.Actor(obj,root,self.rank,mode==SPAN_BUDGET,refresh=mode==SPAN_REFRESH3,adaptive=mode in ADAPTIVE_SPANS)
            else:
                self.control=horizon.Rollout(root,self.rank,int(obj._weaver_rollout_seed),
                                             int(obj.cfg.runner.max_steps),refresh=mode==SPAN_REFRESH3,adaptive=mode in ADAPTIVE_SPANS)
        if mode in ACTOR_LANES and role=='actor':
            from .actor_lane import Control
            self.actor_control=Control(obj,root,self.rank,mode in ACTIVE_FEEDBACK or mode==FIXED56,
                                       paired=mode in PAIR_MPS,reclaim=mode in PRESSURE_MODES,
                                       fixed=mode==FIXED56,skew=mode==PAIR_SKEW)
        if mode in PACED and role=='infer':
            from .pace import Feedback, Streams
            stamp=time.monotonic_ns()
            self.control=Feedback(root,self.rank,paired=mode in PAIR_MPS)
            if mode in FORECAST:
                from .slack import Protect
                self.control.protector=Protect(root,self.rank,obj._weaver_rollout_seed,paired=mode in PAIR_MPS)
            # Prove both descriptors before committing to the first rollout.
            # D8 never uses them. Startup is charged to the end-to-end time.
            self.control.lanes=Streams()
            with (root/f'lanes{self.rank}.json').open('x',encoding='ascii')as f:
                json.dump(dict(rank=self.rank,sm=sorted(self.control.lanes.streams),
                               creation_ns=time.monotonic_ns()-stamp),f)

    def begin(self,step):
        profiled=bool(self.window and step==(8 if self.role=='actor'else 9)
                      and self.window.begin(self.index))
        return dict(seq=self.index,step=step,nvtx=profiled,wall_ns=time.time_ns(),start_ns=time.monotonic_ns())

    def end(self,row,flush,**extra):
        row['end_ns']=time.monotonic_ns()
        if row['nvtx']:self.window.end()
        self.index+=1
        row.update(extra)
        if self.control is not None:self.control.finish(row)
        self.buffer.append(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        if flush or len(self.buffer)>=32:
            with self.output.open('a',encoding='ascii')as stream:
                stream.writelines(self.buffer)
            self.buffer.clear()


def _rec(obj,role,mode):
    if not hasattr(obj,'_weaver_recorder'):
        obj._weaver_recorder=Recorder(obj,role,mode)
    return obj._weaver_recorder


def install(cls,key,mode):
    _check(mode in SHARE and not hasattr(cls,'_weaver_share') and key in ('actor','worker'),
           'duplicate or wrong hook')
    if key=='actor':
        train=cls.train_micro_batch
        @wraps(train)
        def measured(self,micro_batch,metrics,*,is_last,global_batch_rows=None):
            batch=self._weaver_lag_batches[0]
            pos=len(batch['micro'])
            rec=_rec(self,'actor',mode)
            extra={}
            sm=None
            if rec.actor_control is not None:
                tag=rec.actor_control.choose(batch['step'],batch['index'],pos,global_batch_rows//32)
                sm=tag['rule']['selected']
                extra['actor_lane']=tag
            if mode in SPAN_DYNAMIC and rec.actor_control.rules is not None:
                n=int(global_batch_rows//32)
                actor=rec.actor_control.publish
                extra['publish']=actor(rec,batch['index'],pos,n,sm)
            if mode in PACED and batch['step']==8:
                from .pace import actor
                n=global_batch_rows//32
                extra['publish']=actor(rec,batch['index'],pos,n,lane=sm)
            row=rec.begin(batch['step'])
            def call():
                return train(self,micro_batch,metrics,is_last=is_last,global_batch_rows=global_batch_rows)
            result=call()if rec.actor_control is None else rec.actor_control.run(self,tag,call)
            rec.end(row,is_last,update=batch['index'],micro=pos,last=is_last,
                    actions=batch['micro'][pos]['valid_actions'],**extra)
            if 'publish'in extra and batch['index']==3 and is_last:actor(rec,3,n,n)
            return result
        cls.train_micro_batch=measured
    else:
        predict=cls._predict_rollout_actions
        @wraps(predict)
        def timed(self,request,mode_arg='train',stage_id=0,policy_kwargs=None,dagger_beta=None,**kw):
            phase=kw.pop('mode',mode_arg)
            _check(not kw,'unknown prediction parameters')
            def call():
                return predict(self,request,mode=phase,stage_id=stage_id,
                               policy_kwargs=policy_kwargs,dagger_beta=dagger_beta)
            if phase!='train'or not request.sources:return call()
            rec=_rec(self,'infer',mode)
            row=rec.begin(int(request.sources[0].key.step_id)+1)
            result=call()
            evt=self._weaver_draws['draws'][-1]
            info=evt['live']
            rec.end(row,evt['chunk']==63,source=evt['source'],wave=evt['epoch'],chunk=evt['chunk'],
                    active=info['physical'],predict_ns=info['predict_ns'],shadow_ns=info.get('shadow_ns',0),
                    **({'gate':info['gate']}if (mode in PACED and row['step']==9)
                       or (mode in ADAPTIVE_SPANS and 'gate' in info)
                       or (mode in SPAN_DYNAMIC and mode not in ADAPTIVE_SPANS and row['step']>8 and
                           not (mode==SPAN_REFRESH3 and row['step']==MID_REFRESH_DATA)) else {}))
            return result
        cls._predict_rollout_actions=timed
    cls._weaver_share=mode


def _rows(path):
    _check(path.resolve(strict=True)==path and path.is_file(),'redirected input')
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def evidence(work,mode):
    """Validate host rows independently of the optional Nsight kernel export."""
    _check(mode in SHARE,'unknown audit')
    root=work/'timeline'
    counts={}
    for rank in range(4):
        updates=[r for r in _rows(work/'lag'/f'actor{rank}.jsonl') if r['event']=='update']
        draws=_rows(work/'seeded_rollout'/f'rank{rank}.jsonl')
        train=[(u['step'],u['index'],i,i==len(u['micro'])-1,m['valid_actions'])
               for u in updates for i,m in enumerate(u['micro'])]
        infer=[(t['step'],r['source'],r['epoch'],r['chunk'],r['live']['physical'],
                r['live']['predict_ns'],r['live'].get('shadow_ns',0))for t in draws for r in t['draws']]
        steps=len(draws)
        _check(steps in ((2,4,6)if mode in SPAN_SHARED else (2,)) and
               len(updates)==4*steps and len(infer)==1024*steps and
               [z['step']for z in draws]==list(range(8,8+steps)),'source lengths')
        for role,wanted,keys in (
            ('actor',train,('step','update','micro','last','actions')),
            ('infer',infer,('step','source','wave','chunk','active','predict_ns','shadow_ns'))):
            path=root/f'{role}{rank}.jsonl'
            rows=_rows(path)
            _check([tuple(y[k] for k in keys)for y in rows]==wanted,'mismatched events')
            last=0
            for i,y in enumerate(rows):
                _check(y['seq']==i and last<=y['start_ns']<y['end_ns'] and
                       y.get('predict_ns',0)+y.get('shadow_ns',0)<=y['end_ns']-y['start_ns'],'bad timing')
                last=y['end_ns']
            traced=sum(x['nvtx']for x in rows)
            _check(bool(traced)==(mode in TRACES and rank==0),'unexpected NVTX range')
            counts[path.stem]=dict(events=len(rows),traced=traced,sha256=_hash(path.read_bytes()))
    reports={}
    if mode in TRACES:
        for role in ('actor','infer'):
            report=root/(role+'.nsys-rep')
            reports[role]=report.stat().st_size if report.is_file() and report.resolve()==report else 0
    result=dict(valid=True,events=counts,diagnostic=mode in TRACES,nsys_bytes=reports)
    if mode in SPAN_DYNAMIC:
        from . import horizon
        result['horizon']=horizon.evidence(root,_rows,mode==SPAN_BUDGET,refresh=mode==SPAN_REFRESH3,adaptive=mode in ADAPTIVE_SPANS)
    if mode in PACED:
        from .pace import verify
        result['pacing']=verify(root,_rows,protect=mode in FORECAST,actor_applied=mode in ACTIVE_FEEDBACK,paired=mode in PAIR_MPS)
        for row in result['pacing']['ranks']:
            lane=json.loads((root/f"lanes{row['rank']}.json").read_bytes())
            _check(lane['rank']==row['rank'] and lane['sm']==[24,48] and
                   lane['creation_ns']>0 and row['setup_s']==0.,'provisioning outside D8')
            row['creation_s']=lane['creation_ns']/1e9
    if mode in ACTOR_LANES:
        from .actor_lane import verify as check_actor
        result['actor_lane']=check_actor(root,_rows,mode in ACTIVE_FEEDBACK or mode==FIXED56,
                                         paired=mode in PAIR_MPS,reclaim=mode in PRESSURE_MODES,
                                         fixed=mode==FIXED56,skew=mode==PAIR_SKEW)
    return result
