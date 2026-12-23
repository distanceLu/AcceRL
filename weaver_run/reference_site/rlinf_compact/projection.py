"""Exact integer-valued BF16 checks matching the pinned OFT's linear layouts.

This is an isolated, bounded diagnostic. No samples, weights, optimizer or
model files enter the computation. Do not repair or continue a failed rollout.
"""
import os
import time
import json
from pathlib import Path
from . import pace

MARK=-4096.
CLIENTS=(60,75)
ROLES=('infer','actor')
EXPECTED={60:46,75:58,100:78}


def need(ok,message):
    if not ok:raise ValueError('projection probe: '+message)


def lanes(cap,role):
    need(cap in CLIENTS and role in ROLES,'unsupported phase')
    if role=='infer':return (EXPECTED[cap],)
    return (78,24,48)if cap==60 else (56,)


def plan(sm):
    need(sm in (46,58,78,24,48,56),'unexpected resource')
    out=[]
    def add(name,m,k,n,how='linear',pattern=0):
        out.append((name,m,k,n,how,pattern))
    # Start with the exact failure geometry. Original Linear is the primary
    # measurement. Pre-filled output and alternative implementations are
    # separately labelled, never substituted in learning.
    for method in ('linear','out','split','fp32','tiled'):
        for tag in (0,1):add('fc1',4096,2176,8704,method,tag)
    for b in (*range(1,16),32):
        add('fc1',256*b,2176,8704)
    for b in (1,3,8,16,32):
        add('fc2',256*b,8704,4096)
        add('fc3',256*b,4096,4096)
    for m in (440,1320,7040,14080):
        for name,k,n in [('q',4096,4096),('up',4096,11008),('down',11008,4096),('head',4096,32064)]:
            add(name,m,k,n,'mm')
    for name,k,n in [('fc1',2176,8704),('q',4096,4096),('up',4096,11008),('down',11008,4096)]:
        m=8192 if name=='fc1'else 14080
        add(name,m,n,k,'dx')
        add(name,n,m,k,'dw')
    return out


def operation(m,k,n,method,pattern,device):
    """Rank-one factors whose K inner product is exactly 32.

    All input values are exact signed small integers. After 32 positive
    terms, contributions alternate -1,+1. Partial sums in K order are
    small. The closed form is produced elementwise with no GEMM.
    """
    import torch
    import torch.nn.functional as F
    need(k>=32 and k%2==0 and pattern in (0,1),'invalid test dimensions')
    def seq(size):return torch.arange(size,device=device,dtype=torch.int32)
    bf=torch.bfloat16
    r,t,c=seq(m),seq(k),seq(n)
    a=((r*37+pattern*13)%251)%6-3
    a=(a+(a>=0).int()).to(bf)
    b=(1-2*(((c*43+pattern*19)%257)%2)).to(bf)
    u=(1-2*(((t*19+pattern*7)%251)%2)).to(bf)
    v=u*torch.where((t<32)|(t%2==1),1,-1).to(bf)
    bias=(((c*31+pattern*17)%127)%31-15).to(bf)
    x=a[:,None]*u
    w=b[:,None]*v
    include=method in ('linear','out','split','tiled','fp32')
    if method=='out':
        y=torch.full((m,n),MARK,dtype=bf,device=device)
        torch.addmm(bias,x,w.t(),out=y)
    elif method=='linear':
        group=256 if m%256==0 else m
        y=F.linear(x.view(-1,group,k),w,bias).view(m,n)
    elif method=='split':
        y=torch.mm(x,w.t())+bias
    elif method=='tiled':
        size=min(1024,max(32,n//2))
        y=torch.cat([F.linear(x,w[i:i+size],bias[i:i+size])for i in range(0,n,size)],dim=1)
    elif method=='fp32':
        y=F.linear(x.float(),w.float(),bias.float()).to(bf)
    elif method=='mm':y=torch.mm(x,w.t())
    elif method=='dx':y=torch.mm(x,w.t().contiguous())
    elif method=='dw':y=torch.mm(x.t().contiguous().t(),w.t().contiguous())
    else:raise ValueError('unknown projection path')
    expect=(a[:,None]*b)*32
    if include:expect=expect+bias
    return y,expect,dict(elements=m*n,bias=include)


def compare(y,reference):
    import torch
    need(reference.shape==y.shape and y.dtype==reference.dtype==torch.bfloat16,'result layout')
    need(y.ndim==2 and y.numel()>0,'empty matrix')
    bad=y!=reference
    count=int(bad.sum())
    info=dict(total=y.numel(),bad=count,nonfinite=0,sentinel=0,first=None)
    if count:
        idx=int(bad.flatten().to(torch.int8).argmax())
        info.update(nonfinite=int((~torch.isfinite(y)).sum()),sentinel=int((y==MARK).sum()),first=idx,
            first_rc=list(divmod(idx,y.shape[1])),rows=int(bad.any(1).sum()),columns=int(bad.any(0).sum()),
            affected_tiles128=int(bad.view(y.shape[0]//128,128,y.shape[1]//128,128).any(3).any(1).sum())
                              if all(n%128==0 for n in y.shape)else None)
    return info


def validate(record,cap,role,rank):
    need(role in ROLES and cap in CLIENTS and rank in range(4),'unexpected client')
    limit=cap if role=='infer'else 100
    need(record['role']==role and record['rank']==rank and record['client_cap']==limit
        and record['sm_count']==EXPECTED[limit]and record['pid']>1,'client identity or effective cap')
    keys=[(sm,list(k))for sm in lanes(cap,role)for k in plan(sm)]
    entries=record['results']
    need([(x['sm'],x['case'])for x in entries]==keys,'incomplete shape grid')
    for x in entries:
        _,m,k,n,method,_=x['case']
        need(x['total']==m*n and all(type(x[t])is int for t in ('bad','nonfinite','sentinel'))and
             0<=x['nonfinite']<=x['bad']<=m*n and 0<=x['sentinel']<=x['bad']-x['nonfinite']
             and (x['first']is None if not x['bad']else type(x['first'])is int and 0<=x['first']<m*n),
             'inconsistent mismatches')
    return dict(cases=len(entries),failed_cases=sum(x['bad']>0 for x in entries),
        numerical_errors=sum(x['bad']for x in entries),nonfinite=sum(x['nonfinite']for x in entries))


def wait_for(file,deadline):
    while not file.exists():
        if time.monotonic()>deadline:raise TimeoutError(file.name)
        time.sleep(.05)


def put(path,obj):
    raw=json.dumps(obj,allow_nan=False,sort_keys=True).encode()
    tmp=path.with_suffix('.pending')
    need(not path.exists()and not tmp.exists(),'stale client marker')
    with tmp.open('xb')as f:f.write(raw)
    tmp.rename(path)


def client(work,cap,role,rank):
    """One already leased and isolated client. The host verifies membership before every wave."""
    import torch
    key=role+str(rank)
    need(os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE']==str(cap if role=='infer'else 100)
         and os.environ['CUDA_VISIBLE_DEVICES']==str(rank)and os.environ['WEAVER_STATIC_PROBE']=='1',
         'client environment')
    need(not torch.cuda.is_initialized()and cap in CLIENTS and rank in range(4)and role in ROLES,'client')
    torch.set_num_threads(1)
    need(torch.cuda.device_count()==1,'one visible card per client')
    torch.cuda.set_device(0)
    torch.empty(1,device='cuda')
    props=torch.cuda.get_device_properties(0)
    ready=dict(role=role,rank=rank,pid=os.getpid(),device=str(props.uuid),sm_count=props.multi_processor_count,
               client_cap=int(os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE']))
    need(ready['sm_count']==EXPECTED[ready['client_cap']],'effective MPS cap')
    put(work/(key+'.ready'),ready)
    deadline=time.monotonic()+300
    wait_for(work/(role+'.approved'),deadline)
    lib=sorted(set(l.split()[-1]for l in Path('/proc/self/maps').read_text().splitlines()if 'libcublasLt.so'in l))
    need(len(lib)==1 and lib[0].endswith('libcublasLt.so.12'),'unknown BLAS library')
    import importlib.metadata
    version=importlib.metadata.version('nvidia-cublas-cu12')
    need(version=='12.8.4.1'and torch.__version__=='2.11.0+cu128','version drift')
    streams=(pace.Streams()if cap==60 else pace.Streams((56,)))if role=='actor'else None
    entries=[]
    with torch.no_grad():
        for size in lanes(cap,role):
            for case in plan(size):
                begin=time.monotonic_ns()
                def measure():
                    y,target,_=operation(*case[1:],'cuda')
                    return compare(y,target)
                if size==ready['sm_count']:
                    info=measure()
                    actual=ready['sm_count']
                else:
                    info,actual=streams.run(size,measure)
                torch.cuda.synchronize()
                entries.append(dict(case=list(case),sm=actual,begin_ns=begin,finish_ns=time.monotonic_ns(),**info))
    data=dict(ready,blas=version,torch_version=torch.__version__,library=lib[0],results=entries)
    validate(data,cap,role,rank)
    put(work/(key+'.json'),data)
    wait_for(work/'verified',deadline)
