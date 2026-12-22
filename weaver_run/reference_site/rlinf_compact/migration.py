"""Independent checks of data and token alignment across four FSDP ranks.

The numerical probe compares original local compaction to balanced compaction.
A reference row is addressed by its original rank and pre-padding ordinal.
All input leaves must match before training and every active token is compared
on the same logical row, even when its physical destination changed.
"""
import hashlib
import torch
import torch.distributed as dist
from . import balance
from .compact import MICRO, RANKS, ROWS


def _all(grid,tensor):
    peers=[torch.empty_like(tensor)for _ in range(RANKS)]
    dist.all_gather(peers,tensor.contiguous(),group=grid.group)
    return torch.stack(peers)


def _rows(batches):
    desc=[]
    mask=[]
    for b in batches:
        fields=list(balance._leaves(b))
        assert len(b['loss_mask'])==MICRO
        mask.append(b['loss_mask'])
        for i in range(MICRO):
            h=hashlib.sha256()
            for k,v in fields:
                h.update(repr(k).encode())
                if v is not None:
                    h.update(repr((tuple(v.shape[1:]),str(v.dtype))).encode())
                    h.update(v[i:i+1].contiguous().reshape(-1).view(torch.uint8).numpy())
            desc.append(list(h.digest()))
    return torch.tensor(desc,dtype=torch.uint8),torch.cat(mask)


class Layout:
    def __init__(self,counts):
        self.counts=counts

    def prepare(self,before,after,grid):
        width,moves=balance.plan(self.counts)
        cap=width*MICRO
        rank=grid.rank
        grid.check(grid.world==4 and len(after)==width and bool(moves),'no migration to validate')
        orig,source=grid.local(lambda:_rows(before),'hash source')
        dest,target=grid.local(lambda:_rows(after),'hash destination')
        local=min(cap,self.counts[rank])
        refs=[(rank,i)for i in range(local)]
        for s,d,a,b,c in balance.routes(self.counts):
            if d==rank:
                refs.extend((s,i)for i in range(a,b))
        grid.check(torch.equal(source.any(1),torch.arange(len(source))<self.counts[rank])
                   and torch.equal(target.any(1),torch.arange(len(target))<len(refs)),
                   'non-prefix padding')
        targets=torch.tensor(refs,dtype=torch.long,device=grid.device).reshape(-1,2)
        owners,indices=targets.unbind(1)
        gathered=_all(grid,orig.to(grid.device))
        expected=gathered[owners,indices]
        grid.check(torch.equal(expected,dest[:len(refs)].to(grid.device)),'transported inputs differ')
        self.owners,self.indices=owners,indices
        self.source=source.to(grid.device)
        self.target=target[:len(refs)].to(grid.device)
        return dict(rows=ROWS,original_width=len(before),target_width=len(after),
                    source_live=self.counts[rank],target_live=len(refs),verified_input_rows=True,
                    source_counts=self.counts,rank_moved_total=sum(n for _,_,n in moves),
                    destination_sha256=hashlib.sha256(dest[:len(refs)].numpy()).hexdigest())

    def matched(self,original_logprobs,grid):
        grid.check(original_logprobs.shape==(int(self.source.sum()),7),'reference token layout')
        out=original_logprobs.new_zeros((*self.source.shape,7))
        out[self.source]=original_logprobs
        all_tokens=_all(grid,out)
        return all_tokens[self.owners,self.indices][self.target].contiguous()
