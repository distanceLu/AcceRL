"""Reproducible OpenVLA-OFT training draws for the four-rank Spatial pairing.

The pinned policy calls torch.multinomial on its logits device without an
explicit generator. Reset *that device* immediately before each keyed action
request. The training step and logical source, not arrival order, determine
the random stream. A batch still contains 16 independently sampled rows.
This does not force equal actions for differing logits, nor deterministic
FSDP reductions, trajectory routing or simulation. The reader is CPU-only.
"""
from functools import wraps
import hashlib
import json
from pathlib import Path
import struct

ROLLOUT = 'rlinf/workers/rollout/hf/huggingface_worker.py'
ROLLOUT_SHA = 'd33a2bdb46ea383335fd5127fcf3c730b7135933700d24b49a7b641bf50dbc47'
MODEL = 'rlinf/models/embodiment/openvla_oft/rlinf/openvla_oft_action_model.py'
MODEL_SHA = '4d1a891fcdd2bc837d4659b9461d0b57530ac5be67ef044c9f6433f65deb7f42'
RANKS, EPOCHS, CHUNKS, BATCH = 4, 16, 64, 16
PROTOCOL = 'spatial-source-rng-v1'


def _check(ok, message):
    if not ok:
        raise ValueError('seeded rollout: ' + message)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def stream_seed(seed, step, env_rank, epoch, chunk):
    """Stage zero only. A reproducible nonnegative 63-bit integer, independent of Python hash."""
    payload = struct.pack('>6Q',seed,step,env_rank,0,epoch,chunk)
    return int.from_bytes(hashlib.sha256(PROTOCOL.encode()+payload).digest()[:8],'big') >> 1


def _tensor_digest(*values):
    import torch
    h = hashlib.sha256()
    for v in values:
        _check(torch.is_tensor(v) and v.shape[0]==BATCH,'unexpected model tensor')
        h.update(repr((str(v.dtype),tuple(v.shape))).encode())
        h.update(v.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def _record_outputs(event, result):
    # Only the reset observation of each wave needs its full image sent to host.
    # CPU syncs for action tokens are after the original model called .cpu().
    fields = result['forward_inputs']
    tokens, logp = fields['action_tokens'], result['prev_logprobs']
    _check(tuple(tokens.shape)==(BATCH,8,7) and logp.numel()==BATCH*56,'wrong policy layout')
    event['tokens'] = _tensor_digest(tokens)
    event['logp'] = _tensor_digest(logp)
    if event['chunk']==0:
        event['input'] = _tensor_digest(fields['input_ids'],fields['attention_mask'],fields['pixel_values'])


def _write(worker, trace):
    base = Path(worker.cfg.runner.logger.log_path).parent/'seeded_rollout'
    base.mkdir(exist_ok=True)
    path = base/('rank'+str(trace['rank'])+'.jsonl')
    _check(path.resolve()==path, 'redirected log path')
    with path.open('a',encoding='utf-8') as dest:
        dest.write(json.dumps(trace,separators=(',',':'),allow_nan=False)+'\n')


def install(cls,seed,*,draw_step_offset=0):
    """Called at the end of the isolated HF worker module, never during evaluation."""
    import torch
    from .variants import SFT_DRAW_OFFSET
    _check(type(draw_step_offset)is int and draw_step_offset in (0,SFT_DRAW_OFFSET),'unknown draw stream offset')
    _check(type(seed) is int and 0<=seed<2**63, 'invalid master seed')
    _check(not hasattr(cls,'_weaver_rollout_seed'),'already installed')
    generate = cls.generate_one_step
    predict = cls._predict_rollout_actions

    @wraps(generate)
    async def capture(self,*args,**kwargs):
        _check(self._world_size==RANKS and self.num_pipeline_stages==1 and not self.env_decoupled_mode,
               'requires one fixed route per logical source')
        _check(getattr(self,'_weaver_draws',None) is None,'concurrent training steps')
        trace = dict(protocol=PROTOCOL,seed=seed,rank=int(self._rank),step=int(self.global_step)+1,
                     draws=[],unkeyed=0,warnings=[],complete=False)
        if draw_step_offset:
            _check(1<=trace['step']<=6,'offset only applies to initial SFT training')
            trace['draw_step_offset']=draw_step_offset
        self._weaver_draws = trace
        try:
            result = await generate(self,*args,**kwargs)
            trace['complete'] = True
            return result
        finally:
            self._weaver_draws = None
            _write(self,trace)

    @wraps(predict)
    def keyed(self,request,mode='train',stage_id=0,policy_kwargs=None,dagger_beta=None):
        def call():
            return predict(self,request,mode=mode,stage_id=stage_id,
                           policy_kwargs=policy_kwargs,dagger_beta=dagger_beta)
        if mode!='train':
            return call()
        trace = getattr(self,'_weaver_draws',None)
        _check(trace is not None,'action outside training capture')
        if not request.sources:
            # Upstream _predict_bootstrap constructs PolicyInput(obs=...) without
            # sources. No such forward can advance the *next* keyed stream.
            trace['unkeyed']+=1
            return call()
        _check(len(request.sources)==1,'merged source layout')
        src = request.sources[0]
        key = src.key
        step,rank,e,c = map(int,(key.step_id,key.env_rank,key.epoch_id,key.chunk_id))
        _check(src.size==BATCH and src.offset==0 and key.stage_id==stage_id==0 and
               step+1==trace['step'] and 0<=rank<RANKS and 0<=e<EPOCHS and 0<=c<CHUNKS,
               'unexpected split, step, source or chunk')
        _check(torch.cuda.current_device()==self.device,'worker changed device')
        # Match the random-number stream used by D8..D13 in the warm
        # controls without offsetting policy, request or optimizer versions.
        expected = stream_seed(seed,step+draw_step_offset,rank,e,c)
        torch.cuda.manual_seed(expected)
        actual = torch.cuda.initial_seed()
        _check(actual==expected,'CUDA seed readback mismatch')
        before = _hash(torch.cuda.get_rng_state().numpy())
        live_row = None
        if getattr(self,'_weaver_live',False):
            from .live import predict as restricted
            result,live_row = restricted(self,request,trace,rank,e,c,call)
        else:
            result = call()
        after = _hash(torch.cuda.get_rng_state().numpy())
        _check(before!=after and torch.cuda.initial_seed()==actual,'policy did not advance requested CUDA stream')
        event = dict(source=rank,epoch=e,chunk=c,applied=actual,before=before,after=after)
        if live_row is not None:event['live']=live_row
        trace['draws'].append(event)
        try:
            _record_outputs(event,result[1])
        except Exception as exc:
            # Identity, seed and count checks are mandatory. Diagnostic tensors
            # can be missing without invalidating the real optimizer result.
            if len(trace['warnings'])<5:
                trace['warnings'].append([rank,e,c,type(exc).__name__])
        return result

    cls.generate_one_step = capture
    cls._predict_rollout_actions = keyed
    cls._weaver_draw_step_offset = draw_step_offset
    cls._weaver_rollout_seed = seed


def _valid_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def evidence(work,steps,seed,draw_step_offset=0):
    """Validate all logical draws and return per-step, route-independent digests."""
    _check(type(seed) is int and 0<=seed<2**63,'invalid master seed')
    from .variants import SFT_DRAW_OFFSET
    _check(type(draw_step_offset)is int and draw_step_offset in (0,SFT_DRAW_OFFSET),'invalid draw offset')
    expected = [s['step']for s in steps]
    if draw_step_offset:
        _check(expected==list(range(1,len(steps)+1)) and len(steps)in (2,4,6),'invalid offset schedule')
    _check(expected and expected[0]>=1 and expected==list(range(expected[0],expected[0]+len(expected))),
           'invalid expected step sequence')
    root = Path(work)/'seeded_rollout'
    files = [root/f'rank{i}.jsonl'for i in range(RANKS)]
    _check(set(root.glob('rank*.jsonl'))==set(files),'missing worker receipts')
    grouped = {step:[] for step in expected}
    digests = []
    for rank,path in enumerate(files):
        _check(path.resolve()==path,'redirected receipt')
        payload = path.read_bytes()
        digests.append(_hash(payload))
        entries = [json.loads(line)for line in payload.splitlines()]
        _check([entry['step']for entry in entries]==expected,'wrong outer steps')
        for row in entries:
            _check(row.get('draw_step_offset',0)==draw_step_offset, 'wrong draw step offset')
            _check(row['protocol']==PROTOCOL and row['seed']==seed and row['rank']==rank
                   and row['complete'] is True and len(row['draws'])==EPOCHS*CHUNKS,
                   'wrong seed, rank or count')
            grouped[row['step']].append(row)
    report = dict(protocol=PROTOCOL,seed=seed,rank_log_sha256=digests,diagnostics_ok=True,cycles=[])
    if draw_step_offset:report['draw_step_offset']=draw_step_offset
    for step,rows in grouped.items():
        draws = {}
        warnings = sum(len(row['warnings'])for row in rows)
        for row in rows:
            for v in row['draws']:
                key = (v['source'],v['epoch'],v['chunk'])
                _check(key not in draws and 0<=key[0]<RANKS and 0<=key[1]<EPOCHS and 0<=key[2]<CHUNKS,
                       'duplicate or invalid request key')
                _check(v['applied']==stream_seed(seed,step-1+draw_step_offset,*key) and _valid_hash(v['before']) and
                       _valid_hash(v['after']) and v['before']!=v['after'],'unverified CUDA stream')
                draws[key] = v
        _check(len(draws)==RANKS*EPOCHS*CHUNKS,'missing action requests')
        ordered = [draws[k] for k in sorted(draws)]
        _check(len({v['before']for v in ordered})==len(ordered),'repeated CUDA initial state')

        def combine(field):
            hashes = [v.get(field)for v in ordered if field!='input' or v['chunk']==0]
            return _hash(''.join(hashes).encode()) if all(map(_valid_hash,hashes)) else None

        cycle = dict(step=step, requests=len(ordered), unkeyed=sum(r['unkeyed']for r in rows),
                     stream_sha256=_hash(b''.join(struct.pack('>Q',v['applied'])for v in ordered)),
                     cuda_states_sha256=_hash((combine('before')+combine('after')).encode()),
                     first_inputs_sha256=combine('input'), action_tokens_sha256=combine('tokens'),
                     logprobs_sha256=combine('logp'), warning_count=warnings)
        if warnings or None in cycle.values():
            report['diagnostics_ok'] = False
        report['cycles'].append(cycle)
    return report
