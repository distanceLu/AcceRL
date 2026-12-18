"""Bounded, order-preserving reconstruction of preassigned LIBERO simulators.

The original worker process still performs close -> create -> seed -> ACK.
Only the parent of an already selected vector changes its in-flight count.
No policy, trajectory, observation, trial ID or seed is generated here.
The controller and the receipt reader depend only on the standard library.
"""
from collections import Counter
from builtins import id as object_id
from contextvars import ContextVar
from functools import wraps
from multiprocessing.connection import wait
from pathlib import Path
import hashlib
import json
import math
import operator
import os
import threading
import time


VENV = 'rlinf/envs/sim/libero/venv.py'
VENV_SHA = 'cd8f648bcb276d7bdeabf1a37d409112c24c394a12a0a2be0f3b935f8620b11e'
ENV = 'rlinf/envs/sim/libero/libero_env.py'
ENV_SHA = '08f6c48fd930ef2d123b69ade0a8e19fb47c308b31cf3552c0200240522bc7f4'
MODES = ('observe', 'fixed2', 'fixed4', 'adaptive')
_WORKERS = 16
_EPOCHS = 16
_TRACE = ContextVar('weaver_reset_trace', default=None)


def preflight(source):
    files = {VENV: VENV_SHA, ENV: ENV_SHA}
    for name, expected in files.items():
        if hashlib.sha256((Path(source)/name).read_bytes()).hexdigest() != expected:
            raise ValueError('LIBERO reset protocol changed: ' + name)
    return files


class Window:
    """Choose a cap per completed vector, never per trajectory or task.

    Prime both caps, then minimize exponentially averaged seconds per vector.
    Every eighth vector rechecks the less recently measured cap. Outcomes and
    the environment RNG never enter this decision. Ties favor the smaller cap.
    """
    def __init__(self):
        self.cost = {}
        self.last = {}
        self.count = 0

    def width(self):
        for w in (2, 4):
            if w not in self.cost:
                return w
        if (self.count + 1) % 8 == 0:
            return min(self.last, key=self.last.get)
        return min(self.cost, key=lambda w: (self.cost[w], w))

    def update(self, width, seconds):
        if width not in (2, 4) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('invalid reset timing')
        self.count += 1
        self.last[width] = self.count
        self.cost[width] = (self.cost.get(width, seconds) + seconds) / 2


def _record(index, start, sent, done):
    return dict(worker=index, issued_s=(sent-start)/1e9, completed_s=(done-start)/1e9,
                latency_s=(done-sent)/1e9)


def _pump(links, configs, width, start, deadline, stop):
    """At most one unacknowledged command per child. No retries or reassignment."""
    if wait(links, timeout=0):
        raise RuntimeError('nonempty or closed pipe before vector reconstruction')
    pending, events = {}, []
    cursor = 0
    while cursor < len(links) or pending:
        while cursor < len(links) and len(pending) < width:
            if stop.is_set() or time.monotonic() >= deadline:
                raise TimeoutError('reset deadline reached before dispatch')
            pipe = links[cursor]
            sent = time.monotonic_ns()
            pipe.send(['reconfigure', configs[cursor]])
            pending[pipe] = cursor, sent
            cursor += 1
        left = deadline-time.monotonic()
        ready = wait(list(pending), timeout=left) if left>0 else []
        if not ready:
            raise TimeoutError('missing reset ACK')
        for pipe in ready:
            i, sent = pending.pop(pipe)
            if pipe.recv() is not None:
                raise RuntimeError('unexpected reset ACK')
            events.append(_record(i, start, sent, time.monotonic_ns()))
    return events


def _rebuild(links, configs, width, start, timeout):
    """Bound the entire call, including a stalled send or partially written frame.

    Any error invalidates the vector. The caller aborts the experiment; an
    incomplete stream must never be used for a second reset or a policy step.
    """
    if (not links or len(links) != len(configs) or width not in (2, 4)
            or not math.isfinite(timeout) or timeout<=0):
        raise ValueError('invalid reset plan')
    if len({pipe.fileno() for pipe in links}) != len(links):
        raise ValueError('multiple workers share a pipe')
    deadline = time.monotonic()+timeout
    events, failure = [], []
    stop = threading.Event()

    def io():
        try:
            events.extend(_pump(links, configs, width, start, deadline, stop))
        except BaseException as exc:
            failure.append(exc)

    thread = threading.Thread(target=io, daemon=True, name='libero-reconfigure')
    thread.start()
    thread.join(max(0., deadline-time.monotonic()))
    if thread.is_alive():
        stop.set()
        raise TimeoutError('LIBERO reset IPC timeout; retire the incomplete vector')
    if failure:
        raise failure[0]
    if len(events) != len(links):
        raise RuntimeError('incomplete reset wave')
    return events


def _observe_workers(worker_cls):
    # Preserve the stock vector method and its exact per-worker send/recv.
    original = worker_cls.reconfigure_env_fn
    if getattr(original, '_weaver_observer', False):
        return

    @wraps(original)
    def observed(self, env_fn_param):
        trace = _TRACE.get()
        if trace is None:
            return original(self, env_fn_param)
        start, worker_ids, events = trace
        sent = time.monotonic_ns()
        ret = original(self, env_fn_param)
        events.append(_record(worker_ids[object_id(self)], start, sent, time.monotonic_ns()))
        return ret

    observed._weaver_observer = True
    worker_cls.reconfigure_env_fn = observed


def _output(directory):
    if directory is not None:
        return Path(directory)
    return Path(os.environ['LIBERO_CONFIG_PATH']).parent/'compact'


def _write(folder, rank, record):
    folder.mkdir(exist_ok=True)
    with (folder/f'reset{rank}.jsonl').open('a', encoding='utf8') as log:
        log.write(json.dumps(record, allow_nan=False)+'\n')


def install(cls, mode, seed_base, directory=None, *, timeout=120.):
    """Applied only to the experiment-specific read-only venv.py overlay."""
    if mode not in MODES or type(seed_base) is not int or not math.isfinite(timeout) or timeout<=0:
        raise ValueError('invalid LIBERO reconstruction policy')
    if getattr(cls, '_weaver_reset_schedule', None) is not None:
        raise RuntimeError('duplicate reconstruction policy')
    stock = cls.reconfigure_env_fns
    worker_cls = stock.__globals__['ReconfigureSubprocEnvWorker']
    _observe_workers(worker_cls)
    policies = [Window() for _ in range(4)]
    counters = Counter()

    @wraps(stock)
    def reconfigure(self, env_fns, id=None):
        if getattr(self, '_weaver_incomplete_vector', False):
            raise RuntimeError('do not reuse an incomplete vector')
        self._assert_is_not_closed()
        ids = [operator.index(i) for i in self._wrap_id(id)]
        if not ids or len(ids)!=len(env_fns):
            return stock(self, env_fns, id)
        seeds = [operator.index(cfg['seed']) for cfg in env_fns]
        rank = seeds[0]-seed_base
        if not 0<=rank<4:
            return stock(self, env_fns, id)
        policy = policies[rank]
        tasks = [Path(cfg['bddl_file_name']).name for cfg in env_fns]
        # Other geometries keep the original path and are flagged for audit.
        supported = (not self.is_async and len(self.workers)==_WORKERS
                     and ids==list(range(_WORKERS)) and len(set(seeds))==1
                     and len(set(tasks[:8]))==len(set(tasks[8:]))==1)
        width = 1
        if supported and mode!='observe':
            width = policy.width() if mode=='adaptive' else int(mode[-1])
        folder = _output(directory)
        index = counters[rank]
        counters[rank] += 1
        names = json.dumps([ids,seeds,tasks],separators=(',',':')).encode()
        data = dict(event='reset_schedule', rank=rank, index=index, seed=seeds[0],
                    mode=mode, width=width, count=len(ids), eligible=supported,
                    requests_sha256=hashlib.sha256(names).hexdigest(), tasks=tasks[::8],
                    cost_s=dict(policy.cost), started_ns=time.time_ns())
        events = []
        start = time.monotonic_ns()
        try:
            if width == 1:
                workers = {object_id(worker):i for i,worker in enumerate(self.workers)}
                token = _TRACE.set((start, workers, events))
                try:
                    result = stock(self, env_fns, id)
                finally:
                    _TRACE.reset(token)
            else:
                links = [self.workers[i].parent_remote for i in ids]
                events = _rebuild(links, env_fns, width, start, timeout)
                result = None
        except BaseException as exc:
            self._weaver_incomplete_vector = True
            data.update(error=type(exc).__name__, finished_ns=time.time_ns())
            _write(folder,rank,data)
            raise
        elapsed = (time.monotonic_ns()-start)/1e9
        data.update(seconds=elapsed, finished_ns=time.time_ns(), workers=events)
        if mode=='adaptive' and width>1:
            policy.update(width,elapsed)
        _write(folder, rank, data)
        return result

    cls.reconfigure_env_fns = reconfigure
    cls._weaver_reset_schedule = mode


def evidence(work, steps, mode, seed_base):
    """Nonfatal audit of rank-local timings; summed rank maxima are not wall time."""
    if mode not in MODES:
        raise ValueError('unknown reset mode')
    size = len(steps)*_EPOCHS
    folder = Path(work)/'compact'
    issues, files, digests, ranks, by_width = [], {}, {}, [], Counter()
    for rank in range(4):
        path = folder/f'reset{rank}.jsonl'
        records = []
        try:
            payload = path.read_bytes()
            files[path.name] = hashlib.sha256(payload).hexdigest()
            policy = Window()
            for i,line in enumerate(payload.splitlines()):
                e = json.loads(line)
                cap = {'observe':1, 'fixed2':2, 'fixed4':4}.get(mode,policy.width())
                workers = e['workers']
                ids = [x['worker'] for x in sorted(workers,key=lambda x:x['issued_s'])]
                if not (e['event']=='reset_schedule' and e['rank']==rank and e['seed']==seed_base+rank
                        and e['mode']==mode and e['eligible'] is True and e['index']==i
                        and e['count']==_WORKERS and ids==list(range(_WORKERS)) and e['width']==cap
                        and math.isfinite(e['seconds']) and e['seconds']>0 and
                        all(0<=x['issued_s']<=x['completed_s']<=e['seconds'] for x in workers)):
                    issues.append(f'unexpected reset layout on rank {rank} batch {i}')
                if mode=='adaptive' and e['width'] in (2,4):
                    policy.update(e['width'],e['seconds'])
                by_width[e['width']] += 1
                records.append(e)
            digests[path.name] = hashlib.sha256(''.join(e['requests_sha256'] for e in records).encode()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(f'{path.name}: {type(exc).__name__}')
        if len(records)!=size:
            issues.append(f'rank {rank} recorded {len(records)} reset waves, expected {size}')
        ranks.append(records)
    rounds=[]
    if not issues:
        for i,step in enumerate(steps):
            rows=[r[i*_EPOCHS:(i+1)*_EPOCHS] for r in ranks]
            totals=[sum(x['seconds']for x in r)for r in rows]
            rounds.append(dict(step=step['step'], rank_seconds=totals, max_rank_s=max(totals),
                               sum_wave_max_s=sum(max(x['seconds']for x in wave)for wave in zip(*rows))))
    return dict(mode=mode, valid=not issues, issues=issues, rank_counts=[len(r)for r in ranks],
                widths={str(k):v for k,v in by_width.items()}, per_step=rounds,
                rank_log_sha256=files, request_order_sha256=digests)
