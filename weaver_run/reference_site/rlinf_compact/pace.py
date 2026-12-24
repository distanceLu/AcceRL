"""Throttle ready OFT calls without holding a request to wait for a batch.

D8 supplies a cost curve. On D9 the frontier is the earlier of local Actor
progress and the slowest recently observed rollout. Spend any lead first on
protecting collectives from the numerous narrow calls. All controller inputs
are snapshots. Nobody waits for a peer to publish. Keep A9 and all sampling
outside the overlapping interval on the original stream.
"""
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import time

SIZES=(24,48)
FULL=78
MAX_AGE=45_000_000_000


def _check(test,why):
    if not test:raise ValueError('infer pace: '+why)


def position(wave,chunk,*,paired=False):
    """Map the logical request key to its physical dispatch ordinal."""
    _check(0<=wave<16 and 0<=chunk<64,'invalid logical request key')
    if paired:return (wave//2)*128+2*chunk+wave%2
    return wave*64+chunk


def prices(ends,*,paired=False):
    """Median D8 completion intervals within a physical wave or pair."""
    _check(len(ends)==1024 and all(x<y for x,y in zip(ends,ends[1:])),'incomplete D8 history')
    period=128 if paired else 64
    point=[median(ends[j]-ends[j-1] for j in range(k or period,1024,period))for k in range(period)]
    return [sum(point[:k])/sum(point)for k in range(period+1)]


def fraction(price,completed):
    _check(0<=completed<=1024,'progress range')
    period=len(price)-1
    _check(period in (64,128),'price table length')
    return (completed//period+price[completed%period])/(1024//period)


def choose(active,ahead_a,ahead_r,n):
    """One micro of slack buys a narrow cap. Two buy the wider cap."""
    _check(0<=active<=16 and 0<=n<=128,'batch or progress geometry')
    if active==0 or not n:return FULL
    margin=1/(4*n)
    lead=max(ahead_a,ahead_r)
    if active<=3 and lead>margin:return SIZES[0]
    if lead>2*margin:return SIZES[1]
    return FULL


def _path(root,role,r):
    return root/f'progress-{role}-{r}.json'


def _emit(root,role,r,item):
    path=_path(root,role,r)
    tmp=path.with_suffix('.writing')
    # There is exactly one writer per role and rank, inside the leased job.
    with tmp.open('x',encoding='ascii')as f:f.write(json.dumps(item,allow_nan=False))
    tmp.replace(path)


def _get(root,role,r):
    path=_path(root,role,r)
    try:data=path.read_bytes()
    except FileNotFoundError:return None
    return json.loads(data)


def actor(rec,idx,pos,n,*,lane=None):
    _check(0<=idx<4 and 0<=pos<=n and 1<=n<=128,'actor progress')
    done=idx==3 and pos==n
    msg=dict(seq=rec.index,progress=(idx+pos/n)/4,n=0 if done else n,stamp=time.monotonic_ns())
    if lane is not None:
        _check(lane in (56,FULL)and (lane==FULL or 0<pos<n-1),'unsafe compute boundary')
        msg['actor_sms']=lane
    _emit(rec.output.parent,'actor',rec.rank,msg)
    return msg


class Resource(ctypes.Structure):
    # CUdevResource_v1, CUDA 12.8 / 13.0. Read-only ABI. Only sm.smCount
    # is common to both SDKs. Extra descriptor fields remain opaque.
    _fields_=[('kind',ctypes.c_uint),('padding',ctypes.c_ubyte*92),
              ('count',ctypes.c_uint),('reserved',ctypes.c_ubyte*44)]


def bound_sms(driver,stream):
    _check(Resource.count.offset==96 and ctypes.sizeof(Resource)==144,'resource ABI')
    green=ctypes.c_void_p()
    raw=ctypes.c_void_p(stream.cuda_stream)
    _check(raw.value and driver.cuStreamGetGreenCtx(raw,ctypes.byref(green))==0 and green.value,
           'green stream identity')
    data=Resource()
    _check(driver.cuGreenCtxGetDevResource(green,ctypes.byref(data),ctypes.c_int(1))==0 and
           data.kind==1,'green SM descriptor')
    return int(data.count)


class Streams:
    """Provisioned streams. Do not change current context, weights or RNG."""
    def __init__(self,sizes=SIZES):
        import torch
        _check(sizes in (SIZES,(56,)),'unapproved stream geometry')
        self.device=torch.cuda.current_device()
        self.driver=ctypes.CDLL('libcuda.so.1')
        _check(torch.cuda.green_contexts.SUPPORTED and
               torch.cuda.get_device_properties(self.device).multi_processor_count==FULL and
               os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE')=='100','unexpected base device')
        self.ctx={};self.streams={}
        for size in sizes:
            green=torch.cuda.GreenContext.create(size,self.device)
            lane=green.Stream()
            _check(lane.device.index==self.device and bound_sms(self.driver,lane)==size,'incorrect stream size')
            self.ctx[size]=green
            self.streams[size]=lane
        _check(len({x.cuda_stream for x in self.streams.values()})==len(sizes),'aliased lanes')

    def run(self,sm,call):
        import torch
        lane=self.streams[sm]
        base=torch.cuda.current_stream()
        _check(base.device.index==self.device and base.cuda_stream!=lane.cuda_stream,'wrong parent stream')
        lane.wait_stream(base)
        try:
            with torch.cuda.stream(lane):
                current=torch.cuda.current_stream()
                actual=bound_sms(self.driver,current)
                _check(current.cuda_stream==lane.cuda_stream and actual==sm,'wrong execution lane')
                answer=call()
                _check(torch.cuda.current_stream().cuda_stream==lane.cuda_stream,'changed inference stream')
        finally:
            base.wait_stream(lane)
        _check(torch.cuda.current_stream().cuda_stream==base.cuda_stream,'did not restore stream')
        return answer,actual


class Feedback:
    def __init__(self,root,rank,*,paired=False):
        self.root,self.rank,self.paired=root,rank,paired
        self.ends=[]
        self.price=None
        self.lanes=None
        self.protector=None

    def finish(self,row):
        slot=position(row['wave'],row['chunk'],paired=self.paired)
        if row['step']==8:
            _check(len(self.ends)==row['seq']==slot,'D8 sequence')
            self.ends.append(row['end_ns'])
            if len(self.ends)==1024:self.price=prices(self.ends,paired=self.paired)
            return
        n=row['seq']-1024+1
        _check(row['step']==9 and n-1==slot,'D9 progress')
        _emit(self.root,'infer',self.rank,dict(seq=n,progress=fraction(self.price,n),stamp=row['end_ns']))

    def run(self,wave,chunk,active,call):
        _check(self.price is not None,'no preceding D8')
        start=time.monotonic_ns()
        slot=position(wave,chunk,paired=self.paired)
        if self.protector is not None:
            self.protector.prepare(slot)
        own=fraction(self.price,slot)
        a=_get(self.root,'actor',self.rank)
        peers=[_get(self.root,'infer',r)for r in range(4)if r!=self.rank]
        t=time.monotonic_ns()
        have=lambda x:x and 0<=t-x['stamp']<=MAX_AGE
        a=a if have(a)else None
        slow=min([own]+[x['progress']for x in peers if have(x)])
        selected=choose(active,own-a['progress'],own-slow,a['n'])if a else FULL
        if self.protector is not None:
            from .slack import assess
            selected,screen=assess(self.protector.curves,self.protector.model,self.rank,slot,
                                   active,selected,a,peers,t,MAX_AGE)
        setup=0
        if selected!=FULL and self.lanes is None:
            init=time.monotonic_ns()
            self.lanes=Streams()
            setup=time.monotonic_ns()-init
        record=dict(own=own,slow=slow,actor=a,peers=peers,stamp=t,selected=selected,
                    lookup_ns=t-start,setup_ns=setup)
        if self.protector is not None:
            record.update(screen=screen,lookup_ns=time.monotonic_ns()-start)
        begin=time.monotonic_ns()
        if selected==FULL:
            result=call()
            actual=FULL
        else:
            result,actual=self.lanes.run(selected,call)
        record.update(bound=actual,call_ns=time.monotonic_ns()-begin)
        return result,record


def verify(root,read,*,protect=False,actor_applied=False,paired=False):
    """Replay each decision using only the peer progress preceding the call."""
    actors=[read(root/f'actor{r}.jsonl')for r in range(4)]
    workers=[read(root/f'infer{r}.jsonl')for r in range(4)]
    if paired:
        for r,rows in enumerate(workers):
            _check(len(rows)==2048 and all(x['step']==8 and x['source']==r and
                   x['seq']==i==position(x['wave'],x['chunk'],paired=True)
                   for i,x in enumerate(rows[:1024])),'bad D8 bank ordering')
    cost=[prices([x['end_ns']for x in rows[:1024]],paired=paired)for rows in workers]
    if protect:
        from .slack import assess,confirm
        curves,model,init=confirm(root,workers,paired=paired)
    by_rank=[]
    for r,rows in enumerate(workers):
        aa={x['seq']:x['publish']for x in actors[r]if x['step']==8}
        _check(len(aa)==len([x for x in actors[r]if x['step']==8]),'missing training progress')
        for pos,item in aa.items():
            e=actors[r][pos]
            _check(item['stamp']<=e['start_ns'] and item['seq']==pos and
                   item['progress']==(e['update']+e['micro']/item['n'])/4,'training progress mismatch')
        counts=Counter()
        proposals=vetoed=0
        total=setup=0
        for i,row in enumerate(rows[1024:]):
            g=row['gate']
            _check(row['step']==9 and row['seq']==i+1024 and row['source']==r and
                   i==position(row['wave'],row['chunk'],paired=paired) and row['start_ns']<=g['stamp']<=row['end_ns'],
                   'changed order or gate outside request')
            own=fraction(cost[r],i)
            p=[own]
            t=g['stamp']
            for k,peer in zip((x for x in range(4)if x!=r),g['peers'],strict=True):
                if peer is None:continue
                n=peer['seq']
                _check(1<=n<=1024 and peer['stamp']==workers[k][1024+n-1]['end_ns']<=t and
                       peer['progress']==fraction(cost[k],n),'peer progress mismatch')
                if t-peer['stamp']<=MAX_AGE:p.append(peer['progress'])
            a=g['actor']
            if a is not None:
                _check(0<=t-a['stamp']<=MAX_AGE and (aa.get(a['seq'])==a or
                       a['seq']==len(aa) and a['progress']==1. and not a['n']),'unverified frontier')
            expected=choose(row['active'],own-a['progress'],own-min(p),a['n'])if a else FULL
            if protect:
                expected,screen=assess(curves,model,r,i,row['active'],expected,a,g['peers'],t,MAX_AGE)
                _check(g['screen']==screen,'changed slack decision')
                proposals+=int(screen is not None)
                vetoed+=int(screen is not None and not screen['allowed'])
            _check(expected==g['selected']==g['bound']and own==g['own']and min(p)==g['slow']and
                   0<g['call_ns']<=row['predict_ns'],'mismatched replay, time or descriptor')
            counts[str(expected)]+=1
            setup+=g['setup_ns'];total+=g['lookup_ns']
        _check(sum(counts.values())==1024 and counts[str(FULL)]>0
               and (protect or counts[str(FULL)]<1024),
               'inert controller or missing unconstrained work')
        by_rank.append(dict(rank=r,decisions=dict(counts),setup_s=setup/1e9,lookup_s=total/1e9))
        if protect:
            _check(proposals-vetoed==1024-counts[str(FULL)],'unexplained throttling')
            by_rank[-1].update(proposals=proposals,vetoed=vetoed,fit_s=init[r])
    if protect:
        used=sum(x['proposals']-x['vetoed']for x in by_rank)
        # With an independently verified applied Actor cap, a fully
        # released Infer is a meaningful one-sided outcome. Never call it
        # two-sided. The original Infer-only arm still has to switch.
        _check(actor_applied or (sum(x['vetoed']for x in by_rank)>0 and used>0),
               'no interventions or no vetoes')
        result=dict(valid=True,ranks=by_rank,forecast=model)
        if actor_applied:result['both_used']=used>0
        return result
    return dict(valid=True,ranks=by_rank)
