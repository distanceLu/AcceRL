"""Finite four-GPU arithmetic integrity probe under the native Spatial lease.

The two clients per device use the existing MPS witnesses. Only one of them
computes at a time. All synthetic operands, logs and compiler caches are
private to the output directory. No service or model changes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

FILE=Path(__file__).resolve()
REPO=FILE.parents[2]
MODE='spatial10-profile-projection-integrity'


def admission():
    from weaver_run.reference_site import rlinf_task0_run as host,rlinf_official_eval as ev,rlinf_official_train as t
    from weaver_run.reference_site.rlinf_compact import projection as p
    code="""
from weaver_run.reference_site.rlinf_compact import projection as p
import torch,importlib.metadata as md,json
torch.set_num_threads(1)
assert not torch.cuda.is_initialized()
for how in ('linear','out','split','mm','dx','dw','fp32','tiled'):
    for pattern in (0,1):
        y,goal,_=p.operation(96,128,512,how,pattern,'cpu')
        assert p.compare(y,goal)['bad']==0
        y[0,2]=p.MARK
        assert p.compare(y,goal)['sentinel']==1
ver=md.version('nvidia-cublas-cu12')
assert ver=='12.8.4.1'and torch.__version__=='2.11.0+cu128'
print(json.dumps(dict(torch=torch.__version__,blas=ver,cuda_initialized=torch.cuda.is_initialized())))
"""
    with tempfile.TemporaryDirectory(dir=ev.BUNDLE/'tmp',prefix='projection-admit-')as tmp:
        path=Path(tmp).resolve()
        t.prepare(path,ev)
        args,env=t.namespace(path,False,ev,host)
        raw=subprocess.check_output([*args,'-c',f'import sys;sys.path.insert(0,{str(REPO)!r})\n'+code],
                                    env=env,timeout=130,text=True)
    status=json.loads(raw.strip().splitlines()[-1])
    p.need(status['cuda_initialized']is False and host.RLINF_COMMIT==ev.COMMIT,'CPU identity')
    return dict(**status,valid=True,diagnostic_only=True,rlinf_git_commit=ev.COMMIT,
                mode=MODE,client_caps=[60,75,100],green=[24,48,56],
                cases_per_lane=len(p.plan(46)),shapes=hashlib.sha256(json.dumps(p.plan(46)).encode()).hexdigest(),
                operator_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest())


# Inside the private namespace, the parent is CPU-only. Each client reads a
# distinct ordinal before its first CUDA call. Never inherit a host device set.
SPAWN="""
import os,subprocess,sys,time
from pathlib import Path
base,work,cap=sys.argv[1:]
group=[]
call='import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from weaver_run.reference_site.rlinf_compact.projection import client;client(Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))'
try:
    for role in ('infer','actor'):
        for r in range(4):
            where=Path(work)/(role+str(r)+'.blas')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(r),CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=cap if role=='infer'else '100',
                     CUBLASLT_LOG_LEVEL='5',CUBLASLT_LOG_FILE=str(where))
            group.append(subprocess.Popen([sys.executable,'-Bu','-c',call,base,work,cap,role,str(r)],env=env))
    while True:
        done=[x.poll()for x in group]
        if any(v is not None and v!=0 for v in done):raise RuntimeError('client stopped')
        if all(v==0 for v in done):break
        time.sleep(.1)
finally:
    for x in group:
        if x.poll()is None:x.terminate()
    for x in group:
        try:x.wait(timeout=4)
        except subprocess.TimeoutExpired:
            x.kill()
            x.wait()
"""


def one(work,cap,auth,finish):
    from weaver_run.reference_site import rlinf_task0_run as host,rlinf_official_eval as ev,rlinf_official_train as t
    from weaver_run.reference_site import rlinf_spatial_short as short
    from weaver_run.reference_site.rlinf_compact import static_probe as sp,projection as p
    p.need(cap in p.CLIENTS and work.resolve(strict=True)==work,'work path')
    pipe=Path(short.mps_agent.PIPE)
    p.need(pipe.resolve(strict=True)==pipe and pipe.is_dir() and pipe.stat().st_uid==os.getuid()
           and auth['pipe']==str(pipe),'unexpected MPS daemon')
    prefix,env=t.namespace(work,True,ev,host)
    inventory=subprocess.check_output([*prefix,'-c','import subprocess;print(subprocess.check_output('
         '["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True).strip())'],
         env=env,text=True,timeout=30)
    host.check_card_order(inventory)
    binding=dict(devices=inventory.splitlines())
    target=work.parent/'gpu_binding.json'
    if target.exists():p.need(sp._read(target)==binding,'device change')
    else:host.write_result(target,binding)
    cmd,env=sp._mount(prefix,env,str(pipe))
    retries=[];proof={};results=[];counters=[]
    sp._idle(short,auth,retries)
    log=work/'driver.log'
    with log.open('xb')as stream,subprocess.Popen(
            [*cmd,'-c',SPAWN,str(REPO),str(work),str(cap)],env=env,stdout=stream,stderr=subprocess.STDOUT)as child:
        def wait(paths):
            while not all(x.is_file()for x in paths):
                p.need(child.poll()is None,'client stopped, see driver.log')
                if time.monotonic()>finish:raise TimeoutError('incomplete registration or matrix grid')
                time.sleep(.15)
        try:
            paths={(role,r):work/f'{role}{r}.ready'for role in p.ROLES for r in range(4)}
            wait(paths.values())
            ready={k:sp._read(f)for k,f in paths.items()}
            for moment in ('before','after'):
                proof[moment]=sp._snapshot(short,auth,retries,child.pid,ready,caps=(100,cap))
                p.need(proof[moment]['job_client_count']==8,'unexpected MPS clients')
                if moment=='after':break
                for role in p.ROLES:
                    p.put(work/(role+'.approved'),dict(role=role,client_cap=cap if role=='infer'else 100))
                    outputs=[work/f'{role}{r}.json'for r in range(4)]
                    wait(outputs)
                    for r,f in enumerate(outputs):
                        data=sp._read(f)
                        p.need(all(data[k]==v for k,v in ready[role,r].items()),'client changed after launch')
                        counts=p.validate(data,cap,role,r)
                        counters.append(dict(rank=r,role=role,**counts))
                        results.append(data)
            p.need(proof['before']['workers']==proof['after']['workers'],'worker set changed')
            a,b=results[:4],results[4:]
            p.need(max(x['results'][-1]['finish_ns']for x in a)<=min(x['results'][0]['begin_ns']for x in b),
                   'two active tests shared a card')
            p.put(work/'verified',dict(clients=len(results)))
            p.need(child.wait(timeout=45)==0,'client shutdown')
        finally:
            if child.poll()is None:
                child.terminate()
                try:child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    teardown=sp._drain(short,auth,retries,proof,finish)
    files={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in work.iterdir()
           if f.suffix in ('.json','.blas','.ready')and f.resolve(strict=True)==f and f.is_file()}
    return dict(client_cap=cap,counts=counters,snapshots=proof,teardown=teardown,hashes=files,retries=retries)


def run(root):
    from weaver_run.reference_site import rlinf_task0_run as host,rlinf_official_eval as ev,rlinf_official_train as t
    from weaver_run.reference_site import rlinf_spatial_short as short
    from weaver_run.reference_site.rlinf_compact import projection as p
    from weaver_run.reference_site.green_probe_queue import DATABASE
    from contextlib import closing
    import sqlite3
    spec,jid=t.verify_lease(root,ev,host,mode=MODE,runner=FILE)
    p.need(os.getuid()==1004 and socket.gethostname()=='h20-xyff52ab-0001'and
           list(host.GPU_UUIDS)==short.mps_agent.GPUS and spec['job']['timeout_seconds']==900,'lease')
    with closing(sqlite3.connect(DATABASE.as_uri()+'?mode=ro',uri=True,timeout=3))as db:
        active=db.execute("SELECT id,state FROM jobs WHERE state IN ('running','blocked')").fetchall()
    p.need(active==[(jid,'running')],'not exclusive owner')
    finish=time.monotonic()+820
    out=root/'official_results.json'
    p.need(not out.exists(),'existing record')
    result=dict(state='running',phase='checks',complete=False,mode=MODE,job_id=jid,git_commit=spec['git_commit'],
                rlinf_git_commit=ev.COMMIT,started_ns=time.time_ns(),diagnostic_only=True,passes=[])
    try:
        host.write_result(out,result)
        p.need(admission()==spec['admission'],'admission drift')
        auth=short.mps_agent.mps_authorization(short.MPS_AUTH)
        for cap in p.CLIENTS:
            result.update(phase='client'+str(cap))
            host.write_result(out,result)
            work=root/f'cap{cap}'
            work.mkdir()
            t.prepare(work,ev)
            result['passes'].append(one(work,cap,auth,finish))
        groups=[k for phase in result['passes']for k in phase['counts']]
        total=sum(z['cases']for z in groups)
        p.need(total==4*6*len(p.plan(78))and len(groups)==16,'missing client or shape')
        errors=sum(z['failed_cases']for z in groups)
        result.update(state='completed',complete=True,phase='done',cases=total,failed_cases=errors,
                      all_numerically_correct=errors==0,finished_ns=time.time_ns())
        host.write_result(out,result)
        return result
    except BaseException as exc:
        result.update(state='failed',error=repr(exc)[:500],finished_ns=time.time_ns())
        host.write_result(out,result)
        raise


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode',required=True,choices=[MODE])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(REPO))
    from weaver_run.reference_site import rlinf_official_eval as ev
    root=args.output
    if root.resolve()!=root or root.parent!=ev.HOME/'experiments':raise ValueError('unexpected output directory')
    result=admission()if args.check_only else run(root)
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':main()
