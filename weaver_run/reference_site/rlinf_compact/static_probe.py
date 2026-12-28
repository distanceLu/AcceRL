"""Host-only guard. Attach to the queue's existing, unmodified MPS server.

No control command here starts/stops a daemon, changes a cap or modifies a
client. Keep the GPU namespace and private shm, sharing only the authorized
pipe. Worker identities come from host ancestry, PID namespace and the MPS
server's per-client device list. The timed E2a/E2b tags are the two concurrent
blocks inside this independently launched MPS arm.
"""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from contextlib import closing

from .interference import MPS100, PARTIES as PEERS
from .variants import EXPORT,MPS,SERIES,SHARE,SPAN_REFRESH3,ADAPTIVE_SPANS

CONCURRENT = ('E2a','E2b')


def _check(ok,why):
    if not ok:
        raise ValueError('static MPS probe: '+why)


def _read(path):
    _check(path.resolve(strict=True)==path and path.is_file(),'redirected receipt')
    return json.loads(path.read_bytes())


def _uuid(value):
    return str(value).lower().removeprefix('gpu-')


def _mount(prefix,env,pipe):
    # The exact unmodified official prefix is independently reconstructed in
    # _lease. Do not inherit the host's CUDA_VISIBLE_DEVICES inside bwrap.
    _check(prefix[0]=='bwrap' and prefix[-1]=='-Bu' and '--unshare-pid' in prefix
           and prefix.count('/dev/shm')==1 and prefix[prefix.index('/dev/shm')-1]=='--tmpfs'
           and env.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and env.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID'
           and not any(k.startswith(('CUDA_MPS_','WEAVER_STATIC_')) for k in env),'unexpected private launch')
    parent = pipe.rsplit('/',1)[0]
    _check(parent.startswith('/dev/shm/') and pipe==parent+'/pipe' and '..' not in pipe,'pipe location')
    return ([*prefix[:-2],'--dir',parent,'--bind',pipe,pipe,*prefix[-2:]],
            dict(env,CUDA_MPS_PIPE_DIRECTORY=pipe,CUDA_MPS_ACTIVE_THREAD_PERCENTAGE='100',
                 WEAVER_STATIC_PROBE='1'))


def _lease(work,prefix,argv,env,short,mode=MPS100):
    from weaver_run.reference_site import rlinf_official_resume as resume
    from weaver_run.reference_site import rlinf_official_eval as ev, rlinf_task0_run as host
    from weaver_run.reference_site.green_probe_queue import DATABASE
    root = work.parent
    _check(work.name=='train1' and work.resolve(strict=True)==work and root.parent==ev.HOME/'experiments'
           and os.getuid()==1004 and list(host.GPU_UUIDS)==short.mps_agent.GPUS,'unexpected site')
    job = _read(root/'experiment.json')
    _check(mode==MPS100 or mode in MPS,'unsupported job')
    profile = mode==MPS100
    step = job['settings']['target_step'] if mode in SERIES else (8 if profile else 9)
    if mode in SERIES:_check(type(step)is int and step in (9,11,13),'unexpected MPS series endpoint')
    seed = job['settings']['training_seed']
    _check(type(seed) is int and 1<=seed<=1000000 and
           job['settings']==dict(training_seed=seed,source_label='261217_official_s7',target_step=step),
           'unsupported source')
    extra = ['--source','261217_official_s7','--step',str(step),'--training-seed',str(seed)]
    spec,job_id = resume.t.verify_lease(root,ev,host,mode=mode,runner=resume.FILE,extra=extra)
    with closing(sqlite3.connect(DATABASE.as_uri()+'?mode=ro',uri=True,timeout=3)) as db:
        live = db.execute("SELECT id,state FROM jobs WHERE state IN ('running','blocked')").fetchall()
    _check(live==[(job_id,'running')] and spec==job,'not exclusive owner')
    temps = list(root.glob('.profile-*'))
    scratch=profile or mode in EXPORT
    _check((len(temps)==1 and not any(temps[0].iterdir())) if scratch else not temps,
           'unexpected transient checkpoint layout')
    base,private = resume.t.namespace(work,True,ev,host)
    expected = resume.control.mount(resume.profile_mount(base,work,temps[0] if scratch else None),
                                    work,ev.SOURCE,mode)
    recipe = spec['admission']
    cmd = [str(ev.SOURCE/'examples/embodiment/train_embodied_agent.py'),'--config-name',resume.t.PRESET,
           *resume.arguments(work,ev.model_dir(resume.t.SFT),recipe)]
    _check(recipe['mode']==mode and bool(recipe.get('transient_checkpoint'))==profile and
           bool(recipe.get('evaluation_only'))==(mode in EXPORT) and
           (profile or (recipe['lag_protocol']==mode and
                        (recipe['save_endpoint_only']if mode not in SERIES else
                         recipe['target_step']==step and resume.save_points(recipe)==set(range(9,step+1,2))))) and
           env==private and list(prefix)==expected and list(argv)==cmd,'official command mismatch')
    host.check_card_order('\n'.join(_read(root/'gpu_binding.json')['devices']))
    return job_id


def _clients(short,auth,retries):
    _check(short.mps_agent.mps_authorization(short.MPS_AUTH)==auth,'daemon changed')
    sid = auth['server']['pid']
    def query(command):
        return short.control(command,auth,retries).strip()
    _check(query('get_server_list').split()==[str(sid)] and
           float(query('get_default_active_thread_percentage'))==100 and
           float(query(f'get_active_thread_percentage {sid}'))==100,'server or cap conflict')
    ids = set(map(int,query(f'get_client_list {sid}').split()))
    _check(all(pid>1 for pid in ids),'client list invalid')
    return ids


def _apps(short):
    # Explicit UUID filter on the host. No enumeration of physical GPUs 0-3.
    gpu = short.mps_agent.GPUS
    raw = short.mps_agent.query(['nvidia-smi','--id='+','.join(gpu),
                                 '--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'])
    pids = set()
    for row in raw.splitlines():
        if row.strip():
            pid,uuid = [x.strip() for x in row.split(',')]
            _check(uuid in gpu and int(pid)>1,'unexpected compute application')
            pids.add(int(pid))
    return pids


def _idle(short,auth,retries):
    # Driver queries can transiently time out while Ray tears contexts down.
    # Repeat the complete read-only identity test, never mask another client.
    for attempt in range(4):
        try:
            _check(not _clients(short,auth,retries) and not (_apps(short)-{auth['server']['pid']}),
                   'leased GPUs or server in use')
            return
        except subprocess.TimeoutExpired:
            if attempt==3:raise
            retries.append(dict(stage='idle',reason='query_timeout',attempt=attempt+1))
            time.sleep(2**attempt)


def _drain(short,auth,retries,proof,deadline):
    """Post-exit only. Do not confuse child exit with GPU context removal.

    Never signal, detach or reconfigure anyone. Nonempty observations are
    tolerated only for PIDs witnessed in *this* job. A vanished process may
    remain visible while the driver drains it. Reused or foreign IDs fail
    immediately. Require two consecutive fully empty readings at the end.
    """
    witnesses=[dict((w['host_pid'],w['birth_ticks'])for w in s['workers'])for s in proof.values()]
    _check(witnesses and len(witnesses[0])==8 and all(x==witnesses[0]for x in witnesses),
           'missing stable teardown identities')
    owners=witnesses[0]
    start=time.monotonic()
    limit=min(start+150.,deadline)
    reads=quiet=0
    while time.monotonic()<limit:
        reads+=1
        try:
            clients=_clients(short,auth,retries)
            _check(clients<=owners.keys(),'foreign MPS client during teardown')
            remaining=clients|(_apps(short)-{auth['server']['pid']})
            _check(remaining<=owners.keys(),'foreign compute client during teardown')
            for pid in remaining:
                ident=short.mps_agent.identity(pid)
                _check(ident is None or (ident['uid']==os.getuid()and ident['birth_ticks']==owners[pid]),
                       'changed client identity during teardown')
            if remaining:
                quiet=0
                retries.append(dict(stage='drain',reason='witnesses_exiting',
                                    attempt=reads,count=len(remaining)))
            else:
                quiet+=1
                if quiet==2:
                    elapsed=time.monotonic()-start
                    if start+elapsed>limit:break
                    return dict(reads=reads,quiet=quiet,seconds=elapsed)
        except subprocess.TimeoutExpired:
            quiet=0
            retries.append(dict(stage='drain',reason='query_timeout',attempt=reads))
        time.sleep(2)
    raise TimeoutError('MPS teardown did not reach two empty readings')


def _birth(short,pid,leader):
    """Only the current bwrap process tree can supply measurement clients."""
    node = pid
    for _ in range(128):
        entry = short.mps_agent.identity(node)
        if not entry or entry['state'] in ('Z','X'):
            raise ProcessLookupError('exiting client')
        _check(entry['uid']==os.getuid(),'foreign UID')
        if node==pid:
            birth = entry['birth_ticks']
        if node==leader:
            break
        node = entry['ppid']
        _check(node>1,'foreign process tree')
    else:
        raise ValueError('invalid MPS parent chain')
    proc = Path('/proc')/str(pid)
    ns = os.readlink(proc/'ns/pid')
    _check(ns!=os.readlink('/proc/self/ns/pid'),'MPS client outside the private PID namespace')
    local = next(int(s.split()[-1]) for s in (proc/'status').read_text().splitlines()
                 if s.startswith('NSpid:'))
    return local,birth,ns


def _workers(ready,owned,devices,uuids,caps=None):
    _check(set(ready)==set(PEERS) and len(set(uuids))==4,'missing peers or cards')
    _check(caps is None or caps in SHARE.values(),'unknown client limits')
    requested=dict(zip(('actor','infer'),caps or (100,100)))
    by_local = {v[0]:pid for pid,v in owned.items()}
    _check(len(by_local)==len(owned) and len({v[2] for v in owned.values()})==1,'mixed PID namespace')
    out = []
    for role,rank in PEERS:
        rec = ready[role,rank]
        local = rec['pid']
        cap,sm=requested[role],rec['sm_count']
        # MPS rounds down to supported SM counts. Reject a full device for a
        # capped worker even if the environment advertises the requested limit.
        _check(type(sm)is int and (sm==78 if cap==100 else
               0<sm<78 and 0<=78*cap-100*sm<400),'effective device size')
        _check(rec['role']==role and rec['rank']==rank and type(local) is int and local in by_local
               and str(rec['client_cap'])==str(cap)
               and _uuid(rec['device'])==_uuid(uuids[rank]),'role, device, client or visible SM mismatch')
        host = by_local[local]
        _check({x for x in devices if x[0]==host}=={(host,local,uuids[rank])},
               'client not registered solely on assigned GPU')
        out.append(dict(role=role,rank=rank,gpu_index=4+rank,device=uuids[rank],host_pid=host,
                        pid=local,birth_ticks=owned[host][1],namespace=owned[host][2],
                        sm_count=sm,client_cap_pct=cap))
    _check(len({x['host_pid'] for x in out})==8,'duplicate worker PID')
    _check(all(len({x['sm_count']for x in out if x['role']==role})==1
               for role in requested),'inconsistent effective SM counts by role')
    return out


def _snapshot(short,auth,retries,leader,ready,caps=None):
    """Reject direct CUDA fallback, foreign clients and torn registrations."""
    sid = auth['server']['pid']
    start = time.monotonic_ns()
    ids = _clients(short,auth,retries)
    _check(len(ids)>=8,'not all workers registered with MPS')
    owned = {pid:_birth(short,pid,leader) for pid in ids}
    ps = short.control(f'ps -p {sid}',auth,retries)
    devices = short.clients_by_device(ps,sid,{k:v[0] for k,v in owned.items()},short.mps_agent.GPUS)
    _check(not (_apps(short)-ids-{sid}),'non-MPS compute application')
    workers = _workers(ready,owned,devices,short.mps_agent.GPUS,caps)
    _check(ids==_clients(short,auth,retries) and
           all(_birth(short,pid,leader)==v for pid,v in owned.items()),'unstable client snapshot')
    return dict(start_ns=start,end_ns=time.monotonic_ns(),workers=workers,job_client_count=len(ids))


def _overlap(folder,proof):
    for tag in CONCURRENT:
        z = proof[tag]
        for w in z['workers']:
            role,rank = w['role'],w['rank']
            report = _read(folder/f'{tag}-{role}-{rank}.json')
            if role=='actor':
                begin,end = report['actor']['train_begin_ns'],report['actor']['train_end_ns']
            else:
                begin,end = report['infer'][0]['begin_ns'],report['infer'][-1]['finish_ns']
            _check((report['role'],report['rank'],report['phase'])==(role,rank,tag)
                   and _uuid(report['device'])==_uuid(w['device'])
                   and report['start_ns']<=begin<=z['start_ns']<z['end_ns']<=end<=report['end_ns'],
                   'MPS witness outside concurrent interval')


def _monitor(child,folder,short,auth,retries,deadline):
    proof = {}
    next_check = 0.
    while child.poll() is None:
        now = time.monotonic()
        if now>=deadline:
            raise TimeoutError('static diagnostic deadline')
        if folder.exists():
            _check(folder.resolve(strict=True)==folder and not any(folder.glob('abort-*.json')),
                   'invalid probe folder or aborted peer')
        if not proof:
            paths = {(role,r):folder/f'warm_train-{role}-{r}.ready' for role,r in PEERS}
            if all(x.is_file() for x in paths.values()):
                _check(not (folder/'warm_train.start').exists(),'premature launch')
                ready = {k:_read(path) for k,path in paths.items()}
                proof['warm_train'] = _snapshot(short,auth,retries,child.pid,ready)
                with (folder/'static-approved.flag').open('xb') as f:
                    f.write(b'100/100')
            elif now>=next_check:
                # During initialization only check ownership. Contexts may
                # legitimately come and go before the timed probe starts.
                for pid in _clients(short,auth,retries):
                    try:
                        _birth(short,pid,child.pid)
                    except (FileNotFoundError,ProcessLookupError):
                        pass
                next_check = now+30
        else:
            for tag in CONCURRENT:
                path = folder/(tag+'.start')
                if tag not in proof and path.is_file() and time.monotonic_ns()>_read(path)['start']+5_000_000_000:
                    _check(not any(folder.glob(tag+'-*.json')),'missed MPS timing window')
                    current = {(role,r):_read(folder/f'{tag}-{role}-{r}.ready') for role,r in PEERS}
                    _check(current==ready,'role registration changed')
                    proof[tag] = _snapshot(short,auth,retries,child.pid,current)
                    _check(proof[tag]['workers']==proof['warm_train']['workers'],'host worker changed')
        try:
            child.wait(timeout=.25 if proof else 1.)
        except subprocess.TimeoutExpired:
            pass
    if child.returncode:
        raise subprocess.CalledProcessError(child.returncode,child.args)
    _check(set(proof)=={'warm_train',*CONCURRENT},'no complete static MPS measurement')
    _overlap(folder,proof)
    return proof


def run(work,prefix,argv,env,*,log,timeout,mode=MPS100):
    """Launch exactly one approved child and write its verified MPS receipt."""
    from weaver_run.reference_site import rlinf_spatial_short as short
    deadline = time.monotonic()+timeout
    job_id = _lease(work,prefix,argv,env,short,mode)
    profile = mode==MPS100
    folder,out = work/('interference' if profile else 'joint_clients'),work/'static_mps.json'
    _check(not os.path.lexists(folder) and not os.path.lexists(out),'reused output')
    auth = short.mps_agent.mps_authorization(short.MPS_AUTH)
    pipe = Path(short.mps_agent.PIPE)
    _check(pipe.resolve(strict=True)==pipe and pipe.is_dir() and pipe.stat().st_uid==os.getuid()
           and auth['pipe']==str(pipe),'invalid authorized pipe')
    cmd,settings = _mount(prefix,env,str(pipe))
    caps=SHARE.get(mode)
    if caps:
        directory=work/'timeline'
        directory.mkdir()
        settings['WEAVER_SHARE_ROOT']=str(directory)
    retries = []
    _idle(short,auth,retries)
    with subprocess.Popen([*cmd,*argv],env=settings,stdout=log,stderr=subprocess.STDOUT) as child:
        try:
            if profile:
                proof = _monitor(child,folder,short,auth,retries,deadline)
            else:
                from .joint_mps import monitor
                target=_read(work.parent/'experiment.json')['settings']['target_step']if mode in SERIES else 9
                proof = monitor(child,folder,short,auth,retries,deadline,target,caps=caps,
                                refresh=mode==SPAN_REFRESH3,adaptive=mode in ADAPTIVE_SPANS)
        finally:
            # Only the subprocess we created. Never signal a server or client
            # selected from the MPS control listing.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    with (work/'static_witnesses.json').open('xb')as f:
        f.write(json.dumps(dict(job_id=job_id,snapshots=proof,postcheck_pending=True),
                           allow_nan=False).encode())
    teardown = _drain(short,auth,retries,proof,deadline)
    result = dict(valid=True,mps_verified=True,mode=mode,job_id=job_id,ipc='pipe-only',teardown=teardown,
                  server=auth['server']['pid'],client_cap_pct=(dict(zip(('actor','infer'),caps))if caps else 100),
                  workers=proof['warm_train' if profile else 'early']['workers'],
                  snapshots=proof,control_retries=retries,diagnostic_only=profile)
    with out.open('xb') as f:
        f.write(json.dumps(result,allow_nan=False).encode())
    return result
