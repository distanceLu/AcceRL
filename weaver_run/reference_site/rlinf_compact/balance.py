"""Four-rank transport of already selected GRPO rows within one Adam update.

One fixed denominator (4096 rows/rank) and a common number of microbatches.
Only overflow from ranks above the new B32 boundary moves. No new process
group, host socket, filesystem payload, deserialization, or RPC. All tensor
leaves (including image, sampler statistics and loss weights) move together.
This is an opt-in change to the gradient accumulation order.
"""
import hashlib
import json
from .compact import _gather_counts, _rank_gate, _select, _check, _digest, MICRO, RANKS, ROWS


def plan(counts):
    _check(len(counts)==RANKS and all(type(n) is int and 0<=n<=ROWS for n in counts),
           'invalid source counts')
    width=max(1,(sum(counts)+RANKS*MICRO-1)//(RANKS*MICRO))
    limit=width*MICRO
    state=list(counts)
    moves=[]
    for src in sorted(range(RANKS),key=lambda i:-counts[i]):
        while state[src]>limit:
            dst=min(range(RANKS),key=state.__getitem__)
            n=min(state[src]-limit,limit-state[dst])
            _check(n>0,'no receiving rank')
            moves.append((src,dst,n))
            state[src]-=n
            state[dst]+=n
    return width,moves


def routes(counts):
    width,moves=plan(counts)
    prefix=[min(n,width*MICRO) for n in counts]
    for src,dst,n in moves:
        yield src,dst,prefix[src],prefix[src]+n,prefix[dst]
        prefix[src]+=n
        prefix[dst]+=n


def _leaves(tree,path=()):
    if isinstance(tree,dict):
        for name in sorted(tree):
            yield from _leaves(tree[name],path+(name,))
    else:
        yield path,tree


def schema(tree):
    import torch
    description=[]
    size=0
    rows=len(tree['loss_mask'])
    for key,x in _leaves(tree):
        if x is None:
            description.append([key,None])
            continue
        _check(torch.is_tensor(x) and x.ndim and x.shape[0]==rows and rows and
               x.device.type=='cpu' and x.layout==torch.strided and not x.requires_grad,
               'unexpected transfer tensor '+str(key))
        description.append([key,str(x.dtype),list(x.shape[1:])])
        size+=x.element_size()*(x.numel()//rows)
    h=hashlib.sha256(json.dumps(description,separators=(',',':')).encode()).hexdigest()
    return size,int(h[:15],16)


def encode(tree,index):
    import torch
    parts=[x.index_select(0,index).reshape(-1).view(torch.uint8)
           for _,x in _leaves(tree) if x is not None]
    return torch.cat(parts)


def decode(tree,start,n,wire):
    _check(0<=start<=start+n<=len(tree['loss_mask']) and wire.numel()==n*schema(tree)[0],
           'transfer shape')
    offset=0
    import torch
    for _,x in _leaves(tree):
        if x is None:continue
        view=x[start:start+n]
        target=view.contiguous()
        buf=target.reshape(-1).view(torch.uint8)
        buf.copy_(wire.narrow(0,offset,buf.numel()))
        if target is not view:view.copy_(target)
        offset+=buf.numel()
    _check(offset==len(wire),'short or extra data')


def active(tree):
    # Same order as the training wrapper consumes after reshape and masking.
    mask=tree['loss_mask']
    return dict(actions=int(mask.sum()),rows=int(mask.any(1).sum()),
                logp=_digest(tree['prev_logprobs'].reshape(-1,8,7)[mask]))


def _prepare(batch,selected,counts,rank,width,moves):
    import torch
    source=active(batch)
    _check(counts[rank]==source['rows']==len(selected)
           and torch.equal(torch.where(batch['loss_mask'].any(1))[0],selected),
           'unexpected pre-transfer row set')
    nbytes,signature=schema(batch)
    n=width*MICRO
    kept=min(len(selected),n)
    take=torch.zeros(n,dtype=torch.long)
    take[:kept]=selected[:kept]
    out=_select(batch,take,len(batch['loss_mask']))
    # Any unused physical slot has a legal donor for all model inputs.
    out['loss_mask'][kept:]=False
    out['loss_mask_ratio'][kept:]=1.
    out['advantages'][kept:]=0.
    info=dict(rank=rank,source=source,kept=kept,row_bytes=nbytes,schema=signature,sent=[],received=[])
    # A single byte on all edges keeps every participant in the same
    # collective even for ranks which have no payload in either direction.
    send=[1]*RANKS
    recv=[1]*RANKS
    for s,d,left,right,_ in moves:
        if s==rank:send[d]+=(right-left)*nbytes
        if d==rank:recv[s]+=(right-left)*nbytes
    buffer=torch.zeros(sum(send),dtype=torch.uint8)
    for s,d,left,right,_ in moves:
        if s!=rank:continue
        wire=encode(batch,selected[left:right])
        start=sum(send[:d])+1
        buffer.narrow(0,start,send[d]-1).copy_(wire)
        info['sent'].append(dict(src=s,dst=d,rows=right-left,sha256=_digest(wire)))
    return out,info,send,recv,buffer


def pack(actor,batch,selected,counts):
    import torch
    from torch import distributed as dist
    rank=int(actor._rank)
    width,_=plan(counts)
    moves=list(routes(counts))
    with _rank_gate(actor,'build exchange'):
        packed,info,send,recv,wire=_prepare(batch,selected,counts,rank,width,moves)
        if moves:
            sendbuf=wire.to(actor.device)
            recvbuf=torch.empty(sum(recv),dtype=torch.uint8,device=actor.device)
    _check(len(set(_gather_counts(actor,info['schema'])))==1,'incompatible rank tensor layouts')
    if moves:
        dist.all_to_all_single(recvbuf,sendbuf,output_split_sizes=recv,input_split_sizes=send,
                               group=actor._dp_group)
    with _rank_gate(actor,'receive rows'):
        if moves:
            payload=recvbuf.cpu()
            for s,d,left,right,start in moves:
                if d!=rank:continue
                piece=payload.narrow(0,sum(recv[:s])+1,recv[s]-1)
                decode(packed,start,right-left,piece)
                check=encode(packed,torch.arange(start,start+right-left))
                _check(torch.equal(check,piece),'payload changed while unpacking')
                info['received'].append(dict(src=s,dst=d,rows=right-left,sha256=_digest(check)))
        target=active(packed)
        used=info['kept']+sum(e['rows'] for e in info['received'])
        _check(target['rows']==used and not packed['loss_mask'][used:].any() and
               not packed['advantages'][used:].any() and (packed['loss_mask_ratio'][used:]==1.).all(),
               'nonzero padding or empty live row')
        info.update(target=target)
    _check(sum(_gather_counts(actor,info['source']['actions']))==
           sum(_gather_counts(actor,info['target']['actions'])),'effective actions lost')
    return packed,info


def verify(infos,counts,physical):
    """Cross-check sender-owned and receiver-owned records before admitting a result."""
    width,moves=plan(counts)
    _check(len(infos)==RANKS and physical==width*MICRO and len({r['schema']for r in infos})==1
           and len({r['row_bytes']for r in infos})==1 and infos[0]['row_bytes']>0,'transport geometry')
    sent=[]
    received=[]
    for i,v in enumerate(infos):
        source,target=v['source'],v['target']
        _check(v['rank']==i and source['rows']==counts[i] and v['kept']==min(physical,counts[i])
               and source['rows']==v['kept']+sum(e['rows']for e in v['sent'])
               and target['rows']==v['kept']+sum(e['rows']for e in v['received'])
               and target['rows']<=physical,'transfer totals')
        for item in (source,target):
            _check(0<=item['rows']<=item['actions']<=item['rows']*8 and len(item['logp'])==64,
                   'invalid transferred action statistics')
        for group,records,owner in [('sent',sent,'src'),('received',received,'dst')]:
            for e in v[group]:
                _check(e[owner]==i and len(e['sha256'])==64,'missing payload proof')
                records.append((e['src'],e['dst'],e['rows'],e['sha256']))
    _check(sorted(sent)==sorted(received) and sorted(moves)==sorted(x[:3]for x in sent) and
           sum(v['source']['actions']for v in infos)==sum(v['target']['actions']for v in infos),
           'inconsistent transfer records')
    return sum(x[2]for x in moves)
