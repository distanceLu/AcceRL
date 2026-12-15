"""Ephemeral single-host counters for the opt-in Spatial training supply experiment.

All actors use the same file on the experiment data disk. The critical section
only stamps the event and updates a single memory page, never an RPC or SQLite.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import mmap
import os
from pathlib import Path
import threading
import time

MODES = ('forecast-shadow', 'forecast')
PAGE = 'ACCERL_SUPPLY_PROGRESS_PAGE'
THRESHOLD_SECONDS = 2.5
YIELD_SECONDS = 0.175
YIELD_BOUNDARY = 2  # after third of six microbatches, zero-based


def forecast(stock, slots, active, chunks, closed):
    if (any(type(x) is not int for x in (stock, slots, active, chunks)) or type(closed) is not bool
            or not (0 <= stock <= slots <= 2 * stock and 0 <= active <= 12 and active <= chunks <= 28 * active)):
        raise ValueError('Invalid Spatial supply counters')
    if closed or not active:
        return None
    return max(0., 19.373574947048255 - 0.017783592334651984 * (slots + 2 * chunks))


def eligible(step, stock, seconds):
    # The first nine updates and the high-inventory regime are out of scope.
    return step >= 10 and stock < 576 and seconds is not None and seconds >= THRESHOLD_SECONDS


def configure(env, pipeline, benchmark, sampling, *, validating):
    env.pop(PAGE, None)
    if env.get('ACCERL_TRAINER_YIELD_CONTROL') not in MODES:
        return
    if (not pipeline.model_free or benchmark != 'libero_spatial'
            or tuple(pipeline.train_task_ids or ()) != (5, 7, 8)
            or pipeline.real_workers != 12 or sampling != 'uniform_blocks'
            or env.get('ACCERL_ROLLOUT_INVENTORY_GATE') != '1'
            or env.get('ACCERL_EARLY_REFILL', 'off') != 'off'):
        raise ValueError('Supply forecast requires gated T5/T7/T8 training with 12 real workers')
    if validating:
        return
    data = Path(env['ACCERL_DATA_DIR']).resolve(strict=True)
    if not data.is_dir() or data.is_relative_to(Path('/home')):
        raise ValueError('Use the experiment data directory on the single training host')
    tag = hashlib.sha256(env['ACCERL_RUN_ID'].encode()).hexdigest()[:24]
    path = data / ('supply_' + tag + '.page')
    create(path)
    env[PAGE] = str(path)


def create(path):
    # Exclusive per-run identity. Reusing stale counters would leak other runs.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.ftruncate(fd, 4096)
        os.write(fd, b'{"episodes":{},"closed":false,"clock":0}\n')
    finally:
        os.close(fd)


class Progress:
    def __init__(self, path):
        self.file = open(path, 'r+b', buffering=0)
        self.page = mmap.mmap(self.file.fileno(), 4096)
        self.thread = threading.Lock()

    def close(self):
        self.page.close()
        self.file.close()

    @contextmanager
    def locked(self):
        with self.thread:
            if os.name == 'nt':
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    self.file.seek(0)
                    msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(self.file, fcntl.LOCK_UN)

    @contextmanager
    def update(self):
        with self.locked():
            self.page.seek(0)
            state = json.loads(self.page.readline())
            ts = time.time_ns()
            if ts <= state['clock']:
                raise RuntimeError('Supply event clock moved backwards or repeated')
            state['clock'] = ts
            yield state
            raw = json.dumps(state, separators=(',', ':'), allow_nan=False).encode() + b'\n'
            if len(raw) > self.page.size():
                raise RuntimeError('Supply progress page exhausted')
            self.page[:len(raw)] = raw

    def request(self, eid):
        if not isinstance(eid, str) or not eid:
            raise ValueError('Missing real episode identity')
        with self.update() as state:
            episodes = state['episodes']
            episodes[eid] = episodes.get(eid, 0) + 1
            if len(episodes) > 12 or episodes[eid] > 28:
                raise RuntimeError('Unexpected live episode or chunk count')
            return state['clock']

    def added(self, eid, count):
        with self.update() as state:
            if type(count) is not int or count <= 0 or state['episodes'].pop(eid, None) != count:
                raise RuntimeError('Real segment does not match the submitted action requests')
            return state['clock']

    def gate(self, closed):
        with self.update() as state:
            state['closed'] = bool(closed)
            return state['clock']

    def admit(self, token, step):
        with self.update() as state:
            episodes = state['episodes']
            state['admission'] = dict(t0_ns=state['clock'], token=token, step=step, active=len(episodes),
                                      chunks=sum(episodes.values()), closed=state['closed'])
            return state['admission']

    def decide(self, token, inventory, mode):
        with self.update() as state:
            record = state.pop('admission', None)
            if (not record or record['token'] != token or record['step'] != inventory['policy_version']+1
                    or inventory['batch_size'] != 576 or mode not in MODES):
                raise RuntimeError('Missing or mismatched admitted forecast window')
            now = state['clock']
        stock, slots = inventory['eligible_next'], inventory['two_version_slots']
        seconds = forecast(stock, slots, record['active'], record['chunks'], record['closed'])
        candidate = eligible(record['step'], stock, seconds)
        return dict(record, stock=stock, slots=slots, predicted_s=seconds, mode=mode,
                    at_ns=now, candidate=candidate, yield_once=mode == 'forecast' and candidate,
                    threshold_s=THRESHOLD_SECONDS, cap_s=YIELD_SECONDS)


@lru_cache(maxsize=1)
def _get(path, pid):
    return Progress(path)


def current():
    return _get(os.environ[PAGE], os.getpid())
