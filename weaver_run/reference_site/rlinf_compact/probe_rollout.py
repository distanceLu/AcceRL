"""Exact OFT behavior logits on the first lane of each matched group.

A record includes terminal padding for identity checks. Only 'active' lanes
represent observations. The final live chunk may itself end early, so the
consumer must also intersect it with its action mask. No RNG is consumed.
"""
from pathlib import Path

from .seeded_rollout import BATCH, CHUNKS, EPOCHS, MODEL, RANKS


LANES = (0, 8)
ROWS = CHUNKS * EPOCHS * len(LANES)


def _require(ok, reason):
    if not ok:
        raise ValueError('fixed rollout probe: ' + reason)


def patch(payload):
    """Apply after live.patch has verified and instrumented the pinned model."""
    text = payload.decode('utf8')
    start = text.index('    def predict_action_batch(')
    stop = text.index('    def preprocess_for_train(', start)
    method = text[start:stop]
    call = '        chunk_logprobs = compute_logprobs_from_logits(logits=action_logits, target=idxs)'
    _require(method.count(call) == 1 and '_weaver_live.restore(' in method
             and 'probe_logits' not in method and method.index('torch.multinomial(') < method.index(call),
             'unexpected OFT sampler')
    # This tiny copy observes the actual post-temperature, post-mask tensor.
    # The logical B16 matrix has already been restored; no indexing of the
    # compacted model rows or of the trailing extra vocabulary slots.
    hook = ('        if _weaver_live is not None:\n'
            '            _weaver_live.probe_logits = action_logits[\n'
            '                ::8, :, self.vocab_size - self.config.n_action_bins:self.vocab_size\n'
            '            ].detach().clone()\n')
    out = text[:start] + method.replace(call, hook + call) + text[stop:]
    compile(out, MODEL, 'exec')
    return out.encode('utf8')


def _path(work, step, rank):
    _require(type(step) is int and step > 0 and type(rank) is int and rank in range(RANKS),
             'invalid step or source')
    file = Path(work) / 'fixed_probe' / f'rollout-{step}-{rank}.pt'
    _require(file.resolve() == file, 'redirected path')
    return file


def _layout():
    import torch
    return dict(active=((ROWS,), torch.bool), actions=((ROWS,8,7), torch.long),
                logits=((ROWS,8,7,256), torch.float32), logp=((ROWS,8,7), torch.float32))


def _ids():
    import torch
    # The flattened actor pool is time-major, independent of rollout order.
    return torch.arange(0, CHUNKS*EPOCHS*BATCH, 8, dtype=torch.long, device='cpu')


def record(worker, step, source, wave, chunk, frame, result):
    """Receive exactly one keyed call per logical chunk, excluding shadows."""
    import torch
    logits = getattr(frame, 'probe_logits', None)
    _require(torch.is_tensor(logits) and tuple(logits.shape)==(2,56,256), 'missing policy logits')
    _, left, right, _ = frame.cache
    _require(type(left) is int and left >= 0 and right-left==256 and
             0 <= source < RANKS and 0 <= wave < EPOCHS and 0 <= chunk < CHUNKS, 'request layout')
    work = Path(worker.cfg.runner.logger.log_path).parent
    pending = getattr(worker, '_weaver_rollout_panel', None)
    if pending is None:
        panel = {k:torch.empty(size,dtype=dtype,device='cpu') for k,(size,dtype) in _layout().items()}
        panel.update(ids=_ids(), left=left)
        pending = (step, source, set(), panel)
        worker._weaver_rollout_panel = pending
    prev_step, prev_source, seen, panel = pending
    _require((step,source,left)==(prev_step,prev_source,panel['left']), 'changed step, source or vocabulary')
    key = chunk * EPOCHS + wave
    _require(key not in seen, 'duplicate chunk')
    row = slice(2*key,2*key+2)
    # Clone into a preallocated CPU panel. The learner receives the original
    # action IDs and probabilities unchanged, including the full B16 shape.
    actions = result['forward_inputs']['action_tokens'].detach().reshape(16,8,7)
    logp = result['prev_logprobs'].detach().reshape(16,8,7)
    panel['actions'][row].copy_(actions[::8]).sub_(left)
    panel['logp'][row].copy_(logp[::8])
    panel['logits'][row].copy_(logits.reshape(2,8,7,256))
    for index, lane in enumerate(LANES):
        panel['active'][2*key+index] = lane in frame.take
    seen.add(key)
    if len(seen)==CHUNKS*EPOCHS:
        file = _path(work,step,source)
        file.parent.mkdir(exist_ok=True)
        # The runner joins the whole rollout before handing Dk to Ak.
        with file.open('xb') as f:
            torch.save(dict(step=step,source=source,panel=panel), f)
        del worker._weaver_rollout_panel


def read(work: Path, step: int, rank: int):
    """Read one complete CPU panel by environment source, not HF worker ID."""
    import torch
    raw = torch.load(_path(work, step, rank), weights_only=True, map_location='cpu')
    _require((raw['step'],raw['source'])==(step,rank), 'wrong stored step or source')
    panel = raw['panel']
    _require(type(panel['left']) is int and panel['left'] >= 0 and
             panel['ids'].dtype==torch.long and torch.equal(panel['ids'],_ids()), 'invalid vocabulary or order')
    for name, (size,dtype) in _layout().items():
        t = panel[name]
        _require(t.dtype==dtype and tuple(t.shape)==size, 'invalid '+name)
    active = panel['active'].view(CHUNKS,-1)
    _require(active[0].all() and not (active[1:] & ~active[:-1]).any(), 'reactivated trajectory')
    _require(panel['actions'].amin() >= 0 and panel['actions'].amax() < 256, 'invalid action ID')
    _require(torch.isfinite(panel['logp']).all() and torch.isfinite(panel['logits']).all(),
             'nonfinite data')
    return panel
