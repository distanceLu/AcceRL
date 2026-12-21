"""Replay real B16 policy requests during the four-rank interference probe.

Capture only the CPU inputs to predict and small identities from the existing
keyed rollout log. The probe starts after that log has closed and returns
before the native generate() can offload the policy. No replayed action is
published to an environment or Actor.
"""
from copy import deepcopy
from functools import wraps
import time

from . import seeded_rollout, terminal


WAVES = (0, 4, 8, 12)


def _check(ok, why):
    if not ok:
        raise ValueError('interference inference: ' + why)


def _cpu_copy(value):
    import torch
    if torch.is_tensor(value):
        _check(value.device.type == 'cpu', 'non-CPU policy input')
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return deepcopy(value)


def _predict(worker, obs, kwargs):
    """Time the actual policy call through CUDA completion, without hashing."""
    import torch
    # Worker.timer('predict') accumulates in this mapping. Keep the native
    # request timer separate even if the probe raises. No await in this scope.
    timers = getattr(worker, '_timer_metrics', None)
    if timers is not None:
        worker._timer_metrics = {}
    try:
        torch.cuda.synchronize(worker.device)
        start = time.perf_counter()
        actions, result = worker.predict(obs, **kwargs)
        torch.cuda.synchronize(worker.device)
        elapsed = time.perf_counter() - start
    finally:
        if timers is not None:
            worker._timer_metrics = timers
    return actions, result, elapsed


def _replay(worker, item):
    import torch
    device = worker.device
    _check(worker.version == item['version'], 'policy version changed')
    _check(worker._weaver_draws is None and torch.cuda.current_device() == device,
           'training capture active or device changed')
    obs, kwargs = _cpu_copy(item['inputs'])
    ref = item['draw']
    with torch.random.fork_rng(devices=[device]):
        torch.cuda.manual_seed(ref['applied'])
        _check(torch.cuda.initial_seed() == ref['applied'] and
               seeded_rollout._hash(torch.cuda.get_rng_state().numpy()) == ref['before'],
               'wrong initial CUDA stream')
        actions, result, seconds = _predict(worker, obs, kwargs)
        _check(seeded_rollout._hash(torch.cuda.get_rng_state().numpy()) == ref['after'],
               'CUDA stream advanced differently')
        # Peaks belong to this process since the controller's last reset.
        memory = dict(allocated_bytes=torch.cuda.memory_allocated(device),
                      reserved_bytes=torch.cuda.memory_reserved(device),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        observed = {'chunk': 0}
        seeded_rollout._record_outputs(observed, result)
        _check(observed['input'] == ref['input'], 'different model input')
        action_hash = seeded_rollout._tensor_digest(actions)
        return dict(source_key=item['key'], seconds=seconds, input_sha256=observed['input'],
                    tokens_sha256=observed['tokens'], logp_sha256=observed['logp'],
                    actions_sha256=action_hash, tokens_match=observed['tokens'] == ref['tokens'],
                    logp_match=observed['logp'] == ref['logp'],
                    actions_match=action_hash == item['actions'], **memory)


def install(cls):
    """Call after the seeded rollout and headless terminal overlays."""
    seed = getattr(cls, '_weaver_rollout_seed', None)
    _check(type(seed) is int and getattr(cls, '_weaver_terminal', False)
           and not hasattr(cls, '_weaver_interference_infer'), 'missing prerequisite or duplicate hook')
    generate = cls.generate_one_step
    keyed = cls._predict_rollout_actions

    @wraps(keyed)
    def observe(self, request, mode='train', stage_id=0, policy_kwargs=None, dagger_beta=None):
        kwargs = dict(mode=mode, policy_kwargs=policy_kwargs, dagger_beta=dagger_beta)
        source = request.sources[0] if mode == 'train' and request.sources else None
        if source is None or source.key.chunk_id != 0 or source.key.epoch_id not in WAVES:
            return keyed(self, request, stage_id=stage_id, **kwargs)
        key = source.key
        step, rank, wave = int(key.step_id), int(key.env_rank), int(key.epoch_id)
        cache = self._weaver_infer_cache
        _check(wave not in cache and self._infer_env_batch_size(request.obs) == seeded_rollout.BATCH,
               'duplicate wave or incorrect observation batch')
        # Do not retain the request itself (it may include previous transitions).
        inputs = _cpu_copy((request.obs, kwargs))
        output = keyed(self, request, stage_id=stage_id, **kwargs)
        event = self._weaver_draws['draws'][-1]
        _check((event['source'], event['epoch'], event['chunk']) == (rank, wave, 0)
               and event['applied'] == seeded_rollout.stream_seed(seed, step, rank, wave, 0)
               and all(seeded_rollout._valid_hash(event.get(k))
                       for k in ('before', 'after', 'input', 'tokens', 'logp')), 'incomplete keyed record')
        cache[wave] = dict(key=f'{step}:{rank}:0:{wave}:0', version=self.version, inputs=inputs,
                           draw=dict(event), actions=seeded_rollout._tensor_digest(output[0]))
        return output

    @wraps(generate)
    async def captured(self, *args, **kwargs):
        from .interference import run_infer
        _check(not hasattr(self, '_weaver_infer_cache') and terminal.eligible(self, seed),
               'concurrent capture or incompatible policy')
        cache = self._weaver_infer_cache = {}

        def replay(index):
            _check(type(index) is int and index >= 0, 'invalid replay index')
            return _replay(self, cache[WAVES[index % len(WAVES)]])

        try:
            result = await generate(self, *args, **kwargs)
            _check(set(cache) == set(WAVES), 'missing real B16 observations')
            await run_infer(self, replay)
            return result
        finally:
            cache.clear()
            del self._weaver_infer_cache

    cls._predict_rollout_actions = observe
    cls.generate_one_step = captured
    cls._weaver_interference_infer = True
