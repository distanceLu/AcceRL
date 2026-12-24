"""Model-free LIBERO EGL diagnostic. Only under a native exclusive four-card lease.

A reference renderer first, then one GPU 4 context, four and sixteen.
The separate controls run two serial captures each on GPUs 5, 6, 7.
The opt-in wide check repeats the paired references before 25 and 32
contexts, then 25 with a short, independently verified CUDA client.
A new driver fault, timeout, binding mismatch or frame mismatch is a stop
condition. Never reset a GPU, alter a service or change a training recipe.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing

FILE=Path(__file__).resolve()
REPO=FILE.parents[2]
MODE='spatial10-profile-egl-health'
PAIR='spatial10-profile-egl-pair'
CONTROL_MODE='spatial10-profile-egl-controls'
WIDE_MODE='spatial10-profile-egl-wide'
STAGES=((5,1),(4,1),(4,4),(4,16))
PAIRED=((5,1),(4,1),(4,1),(5,1),(4,4),(4,16))
CONTROLS=((5,1),(6,1),(7,1),(7,1),(6,1),(5,1))
WIDE=PAIRED[:4]+((4,25),(4,32),(4,25))
PLANS={MODE:STAGES,PAIR:PAIRED,CONTROL_MODE:CONTROLS,WIDE_MODE:WIDE}
PCI={4:'0001:09:00.0',5:'0001:7f:00.0',6:'0001:a3:00.0',7:'0001:c7:00.0'}
TASK=5
FRAMES=34


def need(ok,why):
    if not ok:raise ValueError('EGL check: '+why)


def parse_kernel(text,since):
    """Use monotonic timestamps rather than ring size, which can shrink."""
    cards={v[:-2]:k for k,v in PCI.items()}
    lines=re.findall(r'^\[\s*(\d+\.\d+)\]\s*(.*)$',text,re.M)
    need(lines,'kernel timestamps unavailable')
    high=float(lines[-1][0])
    need(high>=since,'kernel log discontinuity')
    out=[]
    for t,s in lines:
        if float(t)<=since or 'Xid ('not in s:continue
        match=re.search(r'NVRM: Xid \(PCI:([0-9a-fA-F:]+)\):\s*(\d+)',s)
        if match and match[1].lower()in cards:
            out.append(dict(time=float(t),gpu=cards[match[1].lower()],xid=int(match[2])))
    return high,out


def observe(since):
    data=subprocess.check_output(['dmesg','--color=never'],timeout=5,text=True,errors='replace')
    return parse_kernel(data,since)


def confirm(gpu,expected,uuid,pci):
    need(gpu in PCI and (uuid or pci),'missing physical GL identity')
    if uuid:need(uuid.lower()==expected.lower().removeprefix('gpu-').replace('-',''),'wrong GL UUID')
    if pci:need(pci.lower()==PCI[gpu],'wrong DRM device')


def identity():
    """Interrogate the actual current graphics context, not CUDA_VISIBLE_DEVICES."""
    import ctypes as c
    from OpenGL import GL
    vendor=GL.glGetString(GL.GL_VENDOR)
    renderer=GL.glGetString(GL.GL_RENDERER)
    need(vendor and b'NVIDIA'in vendor and renderer,'no current NVIDIA context')
    egl=c.CDLL('libEGL.so.1')
    ptr=c.c_void_p
    egl.eglGetCurrentDisplay.restype=ptr
    egl.eglGetProcAddress.argtypes=[c.c_char_p]
    egl.eglGetProcAddress.restype=ptr
    def proc(name,*signature):
        p=egl.eglGetProcAddress(name)
        if p:return c.CFUNCTYPE(*signature)(p)
    uuid=pci=None
    display=egl.eglGetCurrentDisplay()
    query=proc(b'eglQueryDisplayAttribEXT',c.c_uint,ptr,c.c_int,c.POINTER(ptr))
    string=proc(b'eglQueryDeviceStringEXT',c.c_char_p,ptr,c.c_int)
    device=ptr()
    if display and query and string and query(display,0x322C,c.byref(device)) and device.value:
        for code in (0x3377,0x3233):
            path=string(device,code)
            if path and re.fullmatch(rb'/dev/dri/(?:renderD|card)\d+',path):
                name=Path(os.fsdecode(path)).name
                node=Path('/sys/class/drm')/name/'device'
                if node.exists():
                    pci=node.resolve(strict=True).name
                    break
    exts={GL.glGetStringi(GL.GL_EXTENSIONS,i)for i in range(int(GL.glGetIntegerv(GL.GL_NUM_EXTENSIONS)))}
    get=proc(b'glGetUnsignedBytevEXT',None,c.c_uint,ptr)
    if get and b'GL_EXT_memory_object'in exts:
        data=(c.c_ubyte*16)()
        get(0x9597,data)
        if GL.glGetError()==GL.GL_NO_ERROR and any(data):uuid=bytes(data).hex()
    return renderer.decode(errors='replace'),uuid,pci


def scene():
    from libero.libero import benchmark
    suite=benchmark.get_benchmark_dict()['libero_spatial']()
    return suite.get_task_bddl_file_path(TASK),suite.get_task_init_states(TASK)[0]


def admission(mode=MODE):
    from weaver_run.reference_site import rlinf_task0_run as host,rlinf_official_eval as ev,rlinf_official_train as t
    need(tuple(PCI.values())==host.LEASED_PCI and ev.COMMIT==host.RLINF_COMMIT,'lease map or RLinf release')
    with tempfile.TemporaryDirectory(dir=ev.BUNDLE/'tmp',prefix='egl-admit-')as scratch:
        work=Path(scratch).resolve()
        t.prepare(work,ev)
        cmd,env=t.namespace(work,False,ev,host)
        snippet="""
import sys,torch,mujoco,hashlib,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from weaver_run.reference_site.rlinf_egl_probe import scene
path,initial=scene()
import numpy as np
a=np.asarray(initial)
assert a.ndim==1 and a.size>0 and np.isfinite(a).all()
print(json.dumps(dict(scene=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                      init=hashlib.sha256(a.tobytes()).hexdigest(),mujoco=mujoco.__version__,
                      cuda_initialized=torch.cuda.is_initialized())))
"""
        result=subprocess.check_output([*cmd,'-c',snippet,str(REPO)],env=env,text=True,timeout=95)
    proof=json.loads(result.strip().splitlines()[-1])
    need(proof['cuda_initialized']is False and proof['mujoco']=='3.3.7','unexpected admission')
    return dict(**proof,valid=True,mode=mode,rlinf_git_commit=ev.COMMIT,diagnostic_only=True,
                task=TASK,stages=[list(v)for v in PLANS[mode]],
                **({'cuda_stage':len(WIDE)-1} if mode==WIDE_MODE else {}),
                probe_hash=hashlib.sha256(FILE.read_bytes()).hexdigest())


def difference(a,b):
    """Count changed channels and pixels separately, on CPU only."""
    import numpy as np
    for k in ('pixels','repeat','q','geo','appearance'):
        need(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype,'different replay layouts')
    need(a['pixels'].dtype==np.uint8 and a['pixels'].shape[:2]==(FRAMES,2)
         and a['pixels'].shape[-1]==3 and a['repeat'].shape==(2,*a['pixels'].shape[1:]),'image layout')
    def error(k):
        need(all(np.isfinite(x[k]).all()for x in (a,b)),'nonfinite physics')
        return float(np.abs(a[k]-b[k]).max())
    q,geo=error('q'),error('geo')
    appearance=bool(np.array_equal(a['appearance'],b['appearance']))
    diff=np.abs(a['pixels'].astype(np.int16)-b['pixels'])
    counts=np.count_nonzero(np.any(diff,axis=-1),axis=(2,3))
    idx=np.flatnonzero(counts.sum(axis=1))
    stable=all(np.array_equal(x['repeat'][0],x['repeat'][1])for x in (a,b))
    equal_static=bool(np.array_equal(a['repeat'],b['repeat']))
    return dict(equal=bool(not idx.size and q==geo==0 and appearance and equal_static),
                stable_static=stable,same_static=equal_static,same_appearance=appearance,
                max_state_error=q,max_geometry_error=geo,different_pixels=int(counts.sum()),
                different_channels=int(np.count_nonzero(diff)),max_abs=int(diff.max()),
                mean_abs=float(diff.mean()),first_frame=int(idx[0])if idx.size else None,
                frames_changed=len(idx),changed_by_camera=counts.sum(axis=0).tolist(),
                per_frame=counts.tolist())


def may_scale(pairs):
    return len(pairs)==6 and all(v['equal'] and v['stable_static']for v in pairs)


def save(path,record):
    tmp=path.with_suffix('.part')
    with tmp.open('x')as f:json.dump(record,f,allow_nan=False)
    tmp.replace(path)


def render(work,gpu,slot,uuid,proof):
    """This runs as a disposable child in the official isolated GPU namespace."""
    import random
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    need(any(gpu==g and 0<=slot<count for g,count in PLANS[proof['mode']])
         and Path.cwd()==work and os.environ.get('MUJOCO_GL')=='egl'
         and all(os.environ.get(k)==str(gpu-4)for k in ('CUDA_VISIBLE_DEVICES','EGL_DEVICE_ID','MUJOCO_EGL_DEVICE_ID'))
         and set(x.name for x in Path('/dev').glob('nvidia[0-9]*'))=={'nvidia4','nvidia5','nvidia6','nvidia7'},
         'not in the leased rendering namespace')
    import numpy as np
    from libero.libero.envs import OffScreenRenderEnv
    path,initial=scene()
    need(hashlib.sha256(Path(path).read_bytes()).hexdigest()==proof['scene']and
         hashlib.sha256(np.asarray(initial).tobytes()).hexdigest()==proof['init'],'different scene')
    random.seed(401)
    np.random.seed(401)
    paired=proof['mode']in (PAIR,CONTROL_MODE,WIDE_MODE)
    if paired:
        import torch
        torch.random.default_generator.manual_seed(401)
        need(os.environ.get('PYTHONHASHSEED')=='401','unstable hash seed')
    start=time.monotonic()
    def progress(tag):
        save(work/'phase.json',dict(phase=tag,elapsed_s=time.monotonic()-start))
    progress('construct')
    sim=OffScreenRenderEnv(bddl_file_name=path,camera_heights=256,camera_widths=256,
                            camera_names=['agentview','robot0_eye_in_hand'],render_gpu_device_id=gpu-4)
    try:
        sim.seed(401)
        progress('reset')
        sim.reset()
        progress('initial_state')
        state=sim.set_init_state(initial)
        sim.sim._render_context_offscreen.gl_ctx.make_current()
        renderer,gl_uuid,pci=identity()
        confirm(gpu,uuid,gl_uuid,pci)
        ready=time.monotonic_ns()
        save(work/'ready.json',dict(slot=slot,gpu=gpu,renderer=renderer,pci=pci,uuid_verified=bool(gl_uuid),
                                   ready_ns=ready,load_s=time.monotonic()-start))
        limit=time.monotonic()+90
        while not (work/'go').is_file():
            if time.monotonic()>limit:raise TimeoutError('render barrier')
            time.sleep(.025)
        start_ns=time.monotonic_ns()
        digest=hashlib.sha256()
        times=[]
        count=0
        pixels=[];q=[];geo=[];static=[];appearance=[]
        for iteration in range(2):
            progress('trajectory'+str(iteration))
            if iteration:
                sim.reset()
                state=sim.set_init_state(initial)
            if paired:
                model=sim.sim.model._model
                appearance.append(hashlib.sha256(b''.join(
                    getattr(model,name).tobytes()for name in ('mat_rgba','geom_rgba','tex_data'))).hexdigest())
                if not iteration:
                    for _ in range(2):
                        static.append(np.stack([sim.sim.render(width=256,height=256,camera_name=name).copy()
                                                for name in ('agentview','robot0_eye_in_hand')]))
            for i in range(17):
                t=time.monotonic_ns()
                if i:state=sim.step([0.,0.,0.,0.,0.,0.,-1.])[0]
                if paired:
                    q.append(sim.sim.get_state().flatten().copy())
                    data=sim.sim.data._data
                    geo.append(np.concatenate([getattr(data,k).ravel()for k in
                                ('geom_xpos','geom_xmat','cam_xpos','cam_xmat')]))
                    pixels.append(np.stack([state[k]for k in ('agentview_image','robot0_eye_in_hand_image')]))
                for key in ('agentview_image','robot0_eye_in_hand_image'):
                    frame=np.asarray(state[key])
                    need(frame.shape==(256,256,3) and frame.dtype==np.uint8 and frame.max()>frame.min(),'invalid image')
                    digest.update(frame.tobytes())
                if i:times.append(time.monotonic_ns()-t)
                count+=1
        end=time.monotonic_ns()
        progress('close')
    finally:
        sim.close()
    if paired:
        need(len(pixels)==FRAMES and np.isfinite(q).all()and np.isfinite(geo).all(),'missing physics')
        with (work/'replay.npz').open('xb')as f:
            np.savez(f,pixels=pixels,q=q,geo=geo,repeat=static,appearance=appearance)
    save(work/'result.json',dict(slot=slot,gpu=gpu,ready_ns=ready,start_ns=start_ns,end_ns=end,frames=count,
            matched=True,digest=digest.hexdigest(),step_ns=times,elapsed_s=time.monotonic()-start))
    progress('done')


def verify(rows,gpu,count,reference):
    need((gpu,count)in STAGES+CONTROLS+WIDE and len(rows)==count and sorted(x['slot']for x in rows)==list(range(count)),
         'missing or duplicate context')
    need(max(x['ready_ns']for x in rows)<min(x['end_ns']for x in rows),'contexts did not coexist')
    if gpu==5 and count==1 and reference is None:reference=rows[0]['digest']
    need(reference and re.fullmatch('[a-f0-9]{64}',reference)and
         all(z['gpu']==gpu and z['matched']is True and z['frames']==FRAMES and z['digest']==reference for z in rows),
         'incomplete rendering or unequal pixels')
    return dict(gpu=gpu,count=count,digest=reference,frames=count*FRAMES,elapsed_s=max(v['elapsed_s']for v in rows))


def inspect_future(plan=STAGES):
    # A recorded health advisory is a reason to stop before creating any contexts.
    for g in sorted({g for g,_ in plan}):
        info=subprocess.check_output(['nvidia-smi','-i',str(g),'-q'],timeout=10,text=True)
        need(re.search(r'GPU Recovery Action\s*:\s*None\s*$',info,re.M),'GPU recovery action required')


def gemm_case(m,k,n):
    """Dense, BF16-exact integer product with a short CPU reference.

    Two identical column blocks and opposite row blocks cancel. The remaining
    block has at most 32 signed terms per output, each of magnitude at most 4.
    """
    import numpy as np
    need(0<m<=4096 and 32<=k<=4096 and k%2==0 and 0<n<=4096,'bad GEMM shape')
    rng=np.random.default_rng(401)
    a=rng.integers(-1,2,(m,k),dtype=np.int8)
    b=rng.integers(-4,5,(k,n),dtype=np.int8)
    mid=(k+32)//2
    a[:,mid:]=a[:,32:mid]
    b[mid:]=-b[32:mid]
    ref=a[:,:32].astype(np.float32)@b[:32].astype(np.float32)
    return a,b,ref


def check_compute(record,rows):
    need(record['gpu']==4 and record['uuid_verified'] is True and record['calls']>=2
         and record['errors']==0 and rows,'invalid CUDA check')
    overlap=min([record['end_ns']]+[r['end_ns'] for r in rows])-max(
        [record['start_ns']]+[r['start_ns'] for r in rows])
    need(overlap>0,'CUDA and renderer intervals do not overlap')
    return overlap


def compute(work,uuid):
    """A bounded independent process in the same isolated device namespace."""
    import resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    need(work.name=='compute' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
         and set(x.name for x in Path('/dev').glob('nvidia[0-9]*'))=={'nvidia4','nvidia5','nvidia6','nvidia7'},
         'incorrect CUDA namespace')
    import torch
    need(torch.cuda.device_count()==1,'unexpected CUDA device count')
    clean=lambda s:str(s).lower().removeprefix('gpu-').replace('-','')
    need(clean(torch.cuda.get_device_properties(0).uuid)==clean(uuid),'wrong physical CUDA device')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    shape=(2048,4096,2048)
    a,b,ref=[torch.as_tensor(x,device='cuda',dtype=torch.bfloat16)for x in gemm_case(*shape)]
    choices=((a,ref),(-a,-ref))
    out=torch.empty_like(ref)
    def test(i):
        x,expected=choices[i%2]
        out.fill_(float('nan'))
        torch.mm(x,b,out=out)
        need(torch.equal(out,expected),'incorrect or incomplete BF16 output')
    test(0)
    save(work/'ready.json',dict(gpu=4,uuid_verified=True))
    until=time.monotonic()+85
    while not (work/'go').is_file():
        if time.monotonic()>until:raise TimeoutError('CUDA barrier')
        time.sleep(.025)
    start=time.monotonic_ns()
    calls=0
    while time.monotonic_ns()-start<5_000_000_000 and calls<4096:
        test(calls)
        calls+=1
        if calls%8==0:time.sleep(.002)
    save(work/'result.json',dict(gpu=4,uuid_verified=True,start_ns=start,end_ns=time.monotonic_ns(),
                                  shape=shape,calls=calls,errors=0))


def stage(root,gpu,count,reference,proof,host,ctx,deadline,serial=None):
    from weaver_run.reference_site import rlinf_official_train as t,rlinf_official_eval as ev
    floor=ctx['watermark']
    work=root/((f'run{serial}_'if serial is not None else '')+f'gpu{gpu}_n{count}')
    work.mkdir()
    launched=time.monotonic()
    ends=min(launched+(54 if count==1 else 100),deadline)
    children=[]
    folders=[]
    logs=[]
    go=False
    def check():
        high,issues=observe(floor)
        if issues:
            ctx.update(events=issues[:20],event_count=len(issues))
            raise RuntimeError('new driver event on a leased device')
        if time.monotonic()>ends:raise TimeoutError('renderer deadline')
    try:
        check()
        for slot in range(count):
            child=work/f'worker{slot}'
            child.mkdir()
            folders.append(child)
            t.prepare(child,ev)
            cmd,env=t.namespace(child,True,ev,host)
            for k in ('CUDA_VISIBLE_DEVICES','EGL_DEVICE_ID','MUJOCO_EGL_DEVICE_ID'):env[k]=str(gpu-4)
            env['MKL_NUM_THREADS']='1'
            if serial is not None:env['PYTHONHASHSEED']='401'
            script=('import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);'
                    'from weaver_run.reference_site.rlinf_egl_probe import render;'
                    'render(Path.cwd(),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],json.loads(sys.argv[5]))')
            log=(child/'driver.log').open('xb');logs.append(log)
            children.append(subprocess.Popen([*cmd,'-c',script,str(REPO),str(gpu),str(slot),
                                  host.GPU_UUIDS[gpu-4],json.dumps(proof)],env=env,stdout=log,stderr=subprocess.STDOUT))
        with_cuda=proof['mode']==WIDE_MODE and serial==len(WIDE)-1
        barrier=list(folders)
        if with_cuda:
            need((gpu,count)==(4,25) and proof['cuda_stage']==serial,'unexpected CUDA stage')
            client=work/'compute'
            client.mkdir()
            t.prepare(client,ev)
            cmd,env=t.namespace(client,True,ev,host)
            env.update(CUDA_VISIBLE_DEVICES='0',MKL_NUM_THREADS='1')
            script=('import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);'
                    'from weaver_run.reference_site.rlinf_egl_probe import compute;'
                    'compute(Path.cwd(),sys.argv[2])')
            log=(client/'driver.log').open('xb');logs.append(log)
            children.append(subprocess.Popen([*cmd,'-c',script,str(REPO),host.GPU_UUIDS[0]],
                                             env=env,stdout=log,stderr=subprocess.STDOUT))
            barrier.append(client)
        next_poll=0.
        while True:
            if time.monotonic()>=next_poll:
                check()
                next_poll=time.monotonic()+.7
            state=[p.poll()for p in children]
            if any(z is not None and z!=0 for z in state):
                check()
                raise RuntimeError('render worker exited early')
            if not go and all((d/'ready.json').exists()for d in barrier):
                for d in barrier:(d/'go').touch(exist_ok=False)
                go=True
            if all(v==0 for v in state):break
            time.sleep(.08)
        check()
        rows=[json.loads((d/'result.json').read_bytes())for d in folders]
        # A single trial is a measurement, not a successful cross-device
        # comparison. Six independent checks below gate any scale-up.
        if serial is not None and count==1:reference=rows[0]['digest']
        summary=verify(rows,gpu,count,reference)
        if proof['mode']==WIDE_MODE and count>1:
            import numpy as np
            with np.load(root/'run0_gpu5_n1/worker0/replay.npz',allow_pickle=False)as handle:
                control=dict(handle)
            for folder in folders:
                with np.load(folder/'replay.npz',allow_pickle=False)as handle:
                    captures=dict(handle)
                need(all(np.array_equal(control[k],captures[k])for k in
                         ('repeat','pixels','q','geo','appearance')),'wide control differs')
            summary['exact_controls']=len(folders)
            if with_cuda:
                record=json.loads((client/'result.json').read_bytes())
                summary['cuda_overlap_ns']=check_compute(record,rows)
                summary['compute']=record
            check()
        if serial is not None:
            summary['files']=[hashlib.sha256((d/'replay.npz').read_bytes()).hexdigest()for d in folders]
        summary.update(wall_s=time.monotonic()-launched,
                       load_s=[json.loads((d/'ready.json').read_bytes())['load_s']for d in folders],
                       total_steps=sum(len(r['step_ns'])for r in rows),
                       mean_ms=sum(sum(r['step_ns'])for r in rows)/count/32e6)
        need(summary['total_steps']==32*count,'missing physical steps')
        return summary
    finally:
        for p in children:
            if p.poll()is None:p.terminate()
        stop=time.monotonic()+3.
        for p in children:
            if p.poll()is None:
                try:p.wait(timeout=max(.05,stop-time.monotonic()))
                except subprocess.TimeoutExpired:p.kill()
        for log in logs:log.close()
        ctx['last_workers']=[dict(slot=i,exitcode=p.wait(timeout=6),
             stage=json.loads((d/'phase.json').read_text())if(d/'phase.json').exists()else None)
             for i,(d,p)in enumerate(zip(folders,children))]


def run(root,mode=MODE):
    from weaver_run.reference_site import rlinf_task0_run as host,rlinf_official_eval as ev,rlinf_official_train as t
    from weaver_run.reference_site.green_probe_queue import DATABASE
    spec,jid=t.verify_lease(root,ev,host,mode=mode,runner=FILE)
    need(os.getuid()==1004 and socket.gethostname()=='h20-xyff52ab-0001'and
         spec['job']['timeout_seconds']==480,'lease')
    with closing(sqlite3.connect(DATABASE.as_uri()+'?mode=ro',uri=True,timeout=3))as db:
        need(db.execute("SELECT id,state FROM jobs WHERE state IN ('running','blocked')").fetchall()==[(jid,'running')],
             'exclusive lease')
    out=root/'official_results.json'
    need(not out.exists(),'existing output')
    deadline=time.monotonic()+430
    result=dict(state='running',phase='checks',complete=False,mode=mode,job_id=jid,git_commit=spec['git_commit'],
                rlinf_git_commit=ev.COMMIT,started_ns=time.time_ns(),diagnostic_only=True,passes=[],healthy=False)
    try:
        host.write_result(out,result)
        proof=admission(mode)
        need(proof==spec['admission'],'different CPU admission')
        plan=PLANS[mode]
        inspect_future(plan)
        tmp=root/'inventory'
        tmp.mkdir()
        t.prepare(tmp,ev)
        args,env=t.namespace(tmp,True,ev,host)
        text=subprocess.check_output([*args,'-c','import subprocess;print(subprocess.check_output('
             '["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True).strip())'],
             env=env,text=True,timeout=22)
        host.check_card_order(text)
        host.write_result(root/'gpu_binding.json',dict(devices=text.splitlines()))
        result['watermark']=observe(0.)[0]
        reference=None
        paired=mode in (PAIR,CONTROL_MODE,WIDE_MODE)
        samples=6 if mode==CONTROL_MODE else 4
        for i,(gpu,count)in enumerate(plan):
            result.update(phase=(f'run{i}_'if paired else '')+f'gpu{gpu}_n{count}',last_workers=[])
            host.write_result(out,result)
            record=stage(root,gpu,count,reference,proof,host,result,deadline,i if paired else None)
            result['passes'].append(record)
            if i==0:reference=record['digest']
            if paired and i==samples-1:
                import itertools,numpy as np
                traces=[]
                for j,(g,n)in enumerate(plan[:samples]):
                    path=root/f'run{j}_gpu{g}_n{n}'/'worker0'/'replay.npz'
                    with np.load(path,allow_pickle=False)as data:traces.append(dict(data))
                    need(hashlib.sha256(traces[-1]['pixels'].tobytes()).hexdigest()==result['passes'][j]['digest'],
                         'replay disagrees with capture')
                checks=[dict(before=u,after=v,**difference(traces[u],traces[v]))
                        for u,v in itertools.combinations(range(samples),2)]
                result['pairs']=checks
                if mode in (PAIR,WIDE_MODE):result['allow_concurrent']=may_scale(checks)
                else:
                    result['consistent']=len(checks)==15 and all(z['equal']and z['stable_static']for z in checks)
                    result['tested_cards']=[5,6,7]
                host.write_result(out,result)
                if mode in (PAIR,WIDE_MODE) and not result['allow_concurrent']:break
        inspect_future(plan)
        _,new=observe(result['watermark'])
        need(not new,'late driver event')
        good=not paired or (result.get('allow_concurrent')and len(result['passes'])==len(plan))
        if mode==CONTROL_MODE:good=result['consistent']
        result.update(state='completed',phase='done',healthy=bool(good),complete=True,finished_ns=time.time_ns())
        host.write_result(out,result)
        return result
    except BaseException as error:
        result.update(state='failed',error=repr(error)[:320],finished_ns=time.time_ns())
        host.write_result(out,result)
        raise


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--mode',required=True,choices=list(PLANS))
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(REPO))
    from weaver_run.reference_site import rlinf_official_eval as ev
    need(args.output.resolve()==args.output and args.output.parent==ev.HOME/'experiments','invalid output')
    res=admission(args.mode)if args.check_only else run(args.output,args.mode)
    print(json.dumps(res,allow_nan=False),flush=True)


if __name__=='__main__':main()
