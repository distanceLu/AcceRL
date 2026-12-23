"""Ablate the geometry of the attention operation without restoring dead MLP rows.

This is a private per-job import overlay. The longer reference path remains
unaltered. Only the pinned OFT Llama SDPA call with 352 rows is expanded,
after RoPE and immediately before SDPA. Padding keys are fully masked and
the outputs for inserted queries are discarded. Neither the installed
Transformers package nor any eval process is modified.
"""
import hashlib
from pathlib import Path

from . import oft_window

CUT=257  # BOS plus 256 patches
WIDTH=88
SHORT=352
ORIGINAL=440


def check(value,message):
    if not value:raise ValueError('OFT SDPA shape: '+message)


def restore(x):
    import torch
    check(x.ndim==4 and x.shape[2]==SHORT,'layout')
    zeros=x.new_zeros(x.shape[0],x.shape[1],WIDTH,x.shape[3])
    return torch.cat((x[:,:,:CUT],zeros,x[:,:,CUT:]),dim=2)


def compact(x):
    import torch
    check(x.ndim==4 and x.shape[2]==ORIGINAL,'original layout')
    return torch.cat((x[:,:,:CUT],x[:,:,CUT+WIDTH:]),dim=2)


def restore_mask(mask,batch):
    import torch
    check(mask is not None and tuple(mask.shape)==(batch,1,SHORT,SHORT) and
          mask.is_floating_point()and mask.stride(2)==0,'expected shared bidirectional mask')
    last=mask[:,:,-1,:]
    fill=last.new_full((batch,1,WIDTH),torch.finfo(mask.dtype).min)
    expanded=torch.cat((last[:,:,:CUT],fill,last[:,:,CUT:]),dim=2)
    return expanded.unsqueeze(2).expand(-1,-1,ORIGINAL,-1)


def attention(q,k,v,*,attn_mask,dropout_p,is_causal):
    import torch
    stock=torch.nn.functional.scaled_dot_product_attention
    tally=oft_window.TALLY
    if q.shape[2]!=SHORT:
        if q.shape[2]==ORIGINAL:
            tally['original_sdpa']+=1
        return stock(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal)
    check(q.shape==k.shape==v.shape and not is_causal and dropout_p==0. and q.ndim==4,
          'only aligned OFT attention with zero dropout')
    mask=restore_mask(attn_mask,len(q))
    expanded=stock(restore(q),restore(k),restore(v),attn_mask=mask,dropout_p=0.,is_causal=False)
    tally['restored_sdpa']+=1
    tally['restored_rows']+=len(q)
    return compact(expanded)


def patch(raw):
    check(hashlib.sha256(raw).hexdigest()==oft_window.SHA,'different SDPA source')
    anchor='        attn_output = torch.nn.functional.scaled_dot_product_attention(\n'
    src=raw.decode('utf8')
    check(src.count(anchor)==1 and src.index('class LlamaSdpaAttention')<src.index(anchor) and
          'last_row.unsqueeze(2).expand(-1, -1, D, -1)'in src,'expected final-row expansion')
    root=Path(__file__).resolve().parent.parent
    src=src.replace(anchor,'        attn_output = _weaver_oft_attention(\n')+(
        f'\n\nimport sys as _weaver_sys\n_weaver_sys.path.insert(0,{str(root)!r})\n'
        'try:\n    from rlinf_compact.sdpa_shape import attention as _weaver_oft_attention\n'
        'finally:\n    _weaver_sys.path.pop(0)\n'
        'LlamaSdpaAttention._weaver_sdpa_shape=(352,440)\n')
    compile(src,str(oft_window.HF),'exec')
    return src.encode()
