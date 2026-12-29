"""Behavior-policy and optimizer-age receipts for bounded runs starting at S7.

The actor and rollout hooks use only the CPU copies already present on the
trajectory path. No extra model pass or gradient reduction. Only Adam scalar
counters may need a device read at optimizer boundaries. The queue-side
evidence reader deliberately requires only Python's standard library.
"""
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import time


from .lag_runner import (FRESH, REFRESH3, MODES, WARM_MODES, SFT_FRESH,
                         origin, valid_end, _transmit, _work, _version as expected_version)


def _check(ok, why):
    if not ok:
        raise ValueError('lag trace: ' + why)


def _version(mode, step, work=None):
    _check(mode in MODES and type(step) is int and origin(mode)<step<=origin(mode)+6, 'unknown mode or data step')
    return expected_version(mode,step,work)


def _write(worker, role, mode, row):
    directory = Path(worker.cfg.runner.logger.log_path).parent / 'lag'
    directory.mkdir(exist_ok=True)
    rank = int(worker._rank)
    path = directory / f'{role}{rank}.jsonl'
    _check(rank in range(4) and path.resolve() == path, 'rank or receipt path')
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(dict(row, role=role, rank=rank, mode=mode),
                                allow_nan=False, separators=(',', ':')) + '\n')


def _sync(cls, role, mode):
    name = 'sync_model_to_rollout' if role == 'actor' else 'sync_model_from_actor'
    original = getattr(cls, name)

    @wraps(original)
    async def observed(self, *args, **kwargs):
        start = time.time_ns()
        result = await original(self, *args, **kwargs)
        # On the HF worker this is the version returned by weight_syncer.apply,
        # independent from set_global_step and the logical request key.
        _write(self, role, mode, dict(event='sync', version=self.version,
                                      start_ns=start, end_ns=time.time_ns()))
        return result

    setattr(cls, name, observed)


def _cpu(tensor):
    _check(tensor.device.type == 'cpu', 'expected CPU trajectory tensor')
    return tensor.detach().numpy()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _versions(x, expected, rows):
    v = _cpu(x)
    _check(v.shape == (rows, 56) and str(v.dtype) == 'float32' and (v == expected).all(),
           'wrong version or shape on policy statistics')


def install_worker(cls, mode):
    _check(mode in MODES and not getattr(cls, '_weaver_lag_worker', False), 'worker install')
    _sync(cls, 'worker', mode)
    generate = cls.generate_one_step
    output = cls._build_policy_output

    @wraps(generate)
    async def observed(self, *args, **kwargs):
        step = int(self.global_step) + 1
        _check(self.version == _version(mode, step, _work(self)), 'incorrect applied version')
        row = dict(event='generate', step=step, version=self.version, requests=0,
                   start_ns=time.time_ns())
        self._weaver_lag_pass = row
        try:
            result = await generate(self, *args, **kwargs)
            row['end_ns'] = time.time_ns()
            _check(row['requests'] == 1024 and self.version == row['version'] and
                   self.global_step + 1 == step, 'changed behavior policy or request count')
            _write(self, 'worker', mode, row)
            return result
        finally:
            self._weaver_lag_pass = None

    @wraps(output)
    def published(self, *args, **kwargs):
        result = output(self, *args, **kwargs)
        row = self._weaver_lag_pass
        _check(self.version == row['version'], 'version changed during generation')
        _versions(result.versions, row['version'], 16)
        row['requests'] += 1
        return result

    cls.generate_one_step = observed
    cls._build_policy_output = published
    cls._weaver_lag_worker = True


def _adam(actor):
    """FSDP1 flattened counters. Named parameter counts come from the DCP."""
    import torch
    opt = actor.optimizer
    counters = [opt.state[p]['step'] for group in opt.param_groups for p in group['params']]
    _check(counters and all(t.numel() == 1 for t in counters), 'missing Adam counters')
    values = torch.stack(counters).detach().cpu().reshape(-1).tolist()
    _check(len(set(values)) == 1 and float(values[0]).is_integer(), 'mixed Adam counters')
    return int(values[0])


def _draw_digest(logp):
    """Undo time-major flattening to match seeded_rollout's 1024 request hashes."""
    from .seeded_rollout import _tensor_digest
    _check(logp.shape == (16384, 56), 'unexpected flattened logp')
    chunks = logp.reshape(64, 16, 16, 56).transpose(0, 1)
    return _sha(''.join(_tensor_digest(x) for wave in chunks for x in wave).encode())


def _ordered(actor, mode, original, args, kwargs):
    import numpy as np
    step = int(actor.version) + 1
    behavior = _version(mode, step, _work(actor))
    cfg = actor.cfg.algorithm
    _check(not cfg.get('recompute_logprobs', False) and
           not cfg.get('importance_sampling_fix', False) and cfg.logprob_type == 'token_level'
           and cfg.adv_type == 'grpo' and cfg.loss_type == 'actor', 'unsupported old-logp path')
    pool, = actor.rollout_batches
    _versions(pool['versions'], behavior, 16384)
    raw = _cpu(pool['prev_logprobs'])
    _check(str(raw.dtype) == 'float32' and np.isfinite(raw).all(), 'nonfinite behavior logp')
    source_digest = _draw_digest(pool['prev_logprobs'])
    result = original(actor, *args, **kwargs)
    pool, = actor.rollout_batches
    ids = _cpu(actor._weaver_row_ids)
    shuffled = _cpu(pool['prev_logprobs'])
    mask = _cpu(pool['loss_mask'])
    _check(actor._training_round == step - origin(mode) and np.array_equal(shuffled, raw[ids])
           and mask.shape == (16384, 8) and mask.dtype == np.bool_, 'shuffle changed logp or mask')
    batches = []
    for index in range(4):
        s = slice(index * 4096, (index + 1) * 4096)
        active = shuffled[s].reshape(4096, 8, 7)[mask[s]]
        batches.append(dict(event='update', step=step, index=index, actor_version=actor.version,
                            behavior_version=behavior, source_logp_sha256=source_digest,
                            order_sha256=_sha(ids[s].tobytes()), mask_sha256=_sha(mask[s].tobytes()),
                            old_logp_sha256=_sha(shuffled[s].tobytes()),
                            valid_logp_sha256=_sha(active.tobytes()), valid_actions=len(active),
                            micro=[]))
    actor._weaver_lag_batches = batches
    return result


def install_actor(cls, mode, *, observe_rows=False, gipo_sigma=None):
    _check(mode in MODES and not getattr(cls, '_weaver_lag_actor', False), 'actor install')
    _sync(cls, 'actor', mode)
    if observe_rows:
        from . import row_measure
    cls._weaver_row_measurement = observe_rows
    use_gipo = gipo_sigma is not None
    if use_gipo:
        from . import gipo
        _check(not observe_rows, 'incompatible loss measurements')
        cls._weaver_gipo = gipo.spec(gipo_sigma)
    order = cls._order_training_batch
    train = cls.train_micro_batch
    update = cls.optimizer_step

    @wraps(order)
    def ordered(self, *args, **kwargs):
        _check(not getattr(self, '_weaver_lag_batches', None), 'unfinished update')
        return _ordered(self, mode, order, args, kwargs)

    @wraps(train)
    def measured(self, micro_batch, metrics, *, is_last, global_batch_rows=None):
        row = self._weaver_lag_batches[0]
        if not row['micro']:
            row['adam_before'] = _adam(self)
            row['start_ns'] = time.time_ns()
            self._weaver_lag_hash = hashlib.sha256()
        _check(self.version == row['actor_version'] and global_batch_rows is not None
               and 32 * (len(row['micro']) + 1) <= global_batch_rows and
               is_last == (32 * (len(row['micro']) + 1) == global_batch_rows), 'micro boundary')
        # Upstream put_tensor_device mutates the incoming container. Read the
        # original CPU values before calling it; omit every masked padding slot.
        _versions(micro_batch['versions'], row['behavior_version'], 32)
        mask = _cpu(micro_batch['loss_mask'])
        active = _cpu(micro_batch['prev_logprobs']).reshape(32, 8, 7)[mask]
        self._weaver_lag_hash.update(active.tobytes())
        observe = observe_rows and row['index'] in row_measure.UPDATES
        if observe:
            original_mask = mask.copy()
            with row_measure.capture() as sink:
                result = train(self, micro_batch, metrics, is_last=is_last, global_batch_rows=global_batch_rows)
        else:
            result = train(self, micro_batch, metrics, is_last=is_last, global_batch_rows=global_batch_rows)
        item = dict(valid_actions=len(active), approx_kl=float(metrics['actor/approx_kl'][-1]),
                    clip_fraction=float(metrics['actor/clip_fraction'][-1]))
        if use_gipo:
            item.update({k:float(metrics['actor/'+k][-1]) for k in gipo.METRICS})
        if observe:
            item['rows'] = row_measure.summarize(sink, original_mask, item)
        row['micro'].append(item)
        if is_last:
            row['last_micro_ns'] = time.time_ns()
            row['consumed_logp_sha256'] = self._weaver_lag_hash.hexdigest()
            self._weaver_lag_hash = None
        return result

    @wraps(update)
    def stepped(self, *args, **kwargs):
        row = self._weaver_lag_batches.pop(0)
        result = update(self, *args, **kwargs)
        row.update(end_ns=time.time_ns(), adam_after=_adam(self))
        _write(self, 'actor', mode, row)
        return result

    cls._order_training_batch = ordered
    cls.train_micro_batch = measured
    cls.optimizer_step = stepped
    cls._weaver_lag_actor = True


def _read(path, hashes):
    _check(path.resolve() == path, 'redirected input')
    data = path.read_bytes()
    hashes[f'{path.parent.name}/{path.name}'] = _sha(data)
    return [json.loads(line) for line in data.splitlines()]


def _events(work, role, mode, rank, hashes, target=9):
    rows = _read(work / 'lag' / f'{role}{rank}.jsonl', hashes)
    kind = 'update' if role == 'actor' else 'generate'
    expected = []
    for step in range(origin(mode)+1,target+1):
        # Actor publishes v(k-1) before updating Ak. A lagged worker applies
        # it after finishing Dk, so the worker-side record precedes D(k+1).
        if role=='actor' and _transmit(mode,step,target,work):
            expected.append(('sync',step-1))
        if role=='worker' and (step==origin(mode)+1 or _version(mode,step,work)!=_version(mode,step-1,work)):
            expected.append(('sync',_version(mode,step,work)))
        expected.extend([(kind, step)] * (4 if role == 'actor' else 1))
    _check([(r['event'], r.get('step', r.get('version'))) for r in rows] == expected,
           'wrong number or order of synchronizations or phases')
    end = 0
    for row in rows:
        _check((row['role'], row['rank'], row['mode']) == (role, rank, mode) and
               end <= row['start_ns'] < row['end_ns'], 'invalid worker identity or timing')
        end = row['end_ns']
    return rows


def _draws(work, hashes, target=9, *, start=7):
    table = {}
    for rank in range(4):
        source = _read(work / 'seeded_rollout' / f'rank{rank}.jsonl', hashes)
        _check([x['step'] for x in source] == list(range(start+1,target+1)), 'missing behavior receipts')
        for row in source:
            _check(row['rank'] == rank and row['complete'] is True and len(row['draws']) == 1024,
                   'missing behavior requests')
            for x in row['draws']:
                key = row['step'], x['source'], x['epoch'], x['chunk']
                _check(key not in table and len(x['logp']) == 64, 'duplicate or invalid request')
                table[key] = x['logp']
    # The trained source is the env rank, not necessarily the inference worker
    # rank. Compare all 16x64 request digests in their original epoch order.
    return {(step, rank): ''.join(table[step, rank, e, c] for e in range(16) for c in range(64))
            for step in range(start+1,target+1) for rank in range(4)}


def _weighted(rows):
    """Upstream metrics are means over active tokens in each micro-batch."""
    actions = sum(x['valid_actions'] for x in rows)
    norm = 7 * actions
    result = dict(valid_actions=actions, valid_tokens=norm)
    for key in ('approx_kl', 'clip_fraction'):
        total = math.fsum(7 * x['valid_actions'] * x[key] for x in rows)
        result[key] = total / norm if norm else 0.
    return result


def _verify_update(row, batch, source, mode, rank, step, index, balanced=False, work=None):
    before = 4 * (step - 1) + index
    _check(row['index'] == index and row['actor_version'] == step - 1 and
           row['behavior_version'] == _version(mode, step, work) and
           (row['adam_before'], row['adam_after']) == (before, before + 1) and
           row['start_ns'] <= row['last_micro_ns'] <= row['end_ns'], 'invalid actor clock')
    _check(('exchange' in batch) == balanced, 'unexpected exchange mode')
    before_exchange = after_exchange = dict(actions=row['valid_actions'], logp=row['valid_logp_sha256'])
    if balanced:
        before_exchange = batch['exchange']['source']
        after_exchange = batch['exchange']['target']
    _check(row['source_logp_sha256'] == _sha(source.encode()) and
           row['valid_logp_sha256'] == before_exchange['logp'] and
           row['valid_actions'] == before_exchange['actions'] and
           row['consumed_logp_sha256'] == after_exchange['logp'] and
           batch['valid_actions'] == after_exchange['actions'] and
           len(row['valid_logp_sha256']) == 64, 'behavior logp changed')
    _check((batch['rank'], batch['training_round'], batch['index'], batch['original_rows']) ==
           (rank, step - origin(mode), index, 4096) and
           all(row[k] == batch[k] for k in ('old_logp_sha256', 'order_sha256', 'mask_sha256')),
           'actor partition or probability mismatch')
    micro = row['micro']
    _check(0 < len(micro) == batch['micro_batches'] and len(micro) * 32 == batch['physical_rows'] and
           sum(m['valid_actions'] for m in micro) == after_exchange['actions'] and
           all(type(m['valid_actions']) is int and 0 <= m['valid_actions'] <= 256 and
               math.isfinite(m['approx_kl']) and 0 <= m['clip_fraction'] <= 1 for m in micro),
           'invalid per-microbatch statistics')


def _audit(work, steps, mode, balanced=False, series_end=None):
    """CPU-only validation, returning per-update and per-step token means."""
    work = Path(work)
    target=9 if series_end is None else series_end
    start=origin(mode)
    _check(mode in MODES and valid_end(start,target) and
           [x['step'] for x in steps]==list(range(start+1,target+1)), 'missing or unexpected outer step')
    hashes = {}
    draws = _draws(work, hashes, target, start=start)
    actor = [_events(work, 'actor', mode, r, hashes, target) for r in range(4)]
    workers = [_events(work, 'worker', mode, r, hashes, target) for r in range(4)]
    compact = [[x for x in _read(work / 'compact' / f'rank{r}.jsonl', hashes)
                if x['event'] == 'batch'] for r in range(4)]
    _check(all(len(b) == 4*len(steps) for b in compact), 'incorrect number of compact batches')
    cycles = []
    for step, native in enumerate(steps,start+1):
        behavior = _version(mode, step, work)
        gen = [x for stream in workers for x in stream if x.get('step') == step]
        _check(len(gen) == 4 and all(x['version'] == behavior and x['requests'] == 1024 for x in gen),
               'inconsistent rollout versions or counts')
        per_rank = [[x for x in stream if x.get('step') == step] for stream in actor]
        updates = []
        for u in range(4):
            part = [stream[u] for stream in per_rank]
            for r, row in enumerate(part):
                _verify_update(row, compact[r][4 * (step - start - 1) + u], draws[step, r], mode, r, step, u, balanced, work)
            if balanced:
                from .balance import verify
                group = [v[4*(step-start-1)+u] for v in compact]
                verify([v['exchange'] for v in group], [v['selected_rows'] for v in group], group[0]['physical_rows'])
            _check(len({len(x['micro']) for x in part}) == 1, 'rank microbatch counts differ')
            before = part[0]['adam_before']
            summary = _weighted([m for x in part for m in x['micro']])
            updates.append(dict(index=u, adam_before=before, adam_after=before + 1,
                                lag=before - 4 * behavior, micro_batches_per_rank=len(part[0]['micro']),
                                start_ns=min(x['start_ns'] for x in part),
                                end_ns=max(x['end_ns'] for x in part), **summary))
        totals = _weighted(updates)
        _check(0 < totals['valid_actions'] == native['metrics']['post_filter_actions'],
               'actor and environment effective action counts differ')
        raw = ''.join(draws[step, rank] for rank in range(4))
        cycles.append(dict(step=step, behavior_version=behavior, actor_version=step-1,
                           requests=4096, trajectories=1024, groups=128, original_rows=65536,
                           lags=[x['lag'] for x in updates], updates=updates,
                           logprobs_sha256=_sha(raw.encode()), **totals,
                           first_micro_ns=updates[0]['start_ns'], last_update_ns=updates[-1]['end_ns'],
                           generate_start_ns=min(x['start_ns'] for x in gen),
                           generate_end_ns=max(x['end_ns'] for x in gen)))
    return dict(valid=True, errors=[], mode=mode, cycles=cycles,
                sync_versions=sorted({_version(mode,s,work)for s in range(start+1,target+1)}),
                clock='time.time_ns', log_sha256=hashes)


def evidence(work, steps, mode, *, balanced=False, series_end=None):
    """Failed post-training diagnostics exclude the run but retain its checkpoint."""
    try:
        return _audit(work, steps, mode, balanced, series_end)
    except Exception as exc:
        return dict(valid=False, mode=mode, cycles=[], errors=[f'{type(exc).__name__}: {exc}'[:500]])
