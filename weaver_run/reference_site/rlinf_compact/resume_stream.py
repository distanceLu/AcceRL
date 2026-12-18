"""Continue the pinned Spatial training reset stream created at checkpoint 7.

The Actor checkpoint does not include a LiberoEnv. Its constructor chooses
wave zero and finish_rollout preselects the next wave after every epoch.
Skip only consumed waves on restart, before the constructor initializes the
simulator. This leaves both the selected IDs and the generator at the same
position as in uninterrupted training. Frozen evaluation is untouched.
"""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path


ORIGIN, RANKS, WAVES, GROUPS, TRIALS = 7, 4, 16, 2, 50
PROTOCOL = 'spatial-reset-stream-v1'


def _check(ok, reason):
    if not ok:
        raise ValueError('reset stream: ' + reason)


def _offset(seed, start):
    _check(type(seed) is int and 0 < seed <= 1_000_000, 'invalid training seed')
    _check(type(start) is int and start >= ORIGIN, 'invalid source checkpoint')
    return (start - ORIGIN) * WAVES


def _check_env(env, seed):
    import numpy as np

    cfg = env.cfg
    _check(cfg.task_suite_name == 'libero_spatial' and cfg.rollout_epoch == WAVES
           and os.environ.get('LIBERO_TYPE', getattr(cfg, 'libero_variant', 'standard'))
           not in ('pro', 'plus'), 'unexpected environment')
    _check(env.total_num_processes == RANKS and 0 <= env.seed_offset < RANKS
           and cfg.seed == seed and env.seed == seed + env.seed_offset, 'unexpected rank or seed')
    _check(env.num_envs == 16 and env.group_size == 8 and env.num_group == GROUPS
           and env.total_num_group_envs == 10 * TRIALS and list(env.trial_id_bins) == [TRIALS]*10,
           'unexpected Spatial geometry')
    _check(env.use_fixed_reset_state_ids and not cfg.use_ordered_reset_state_ids
           and not env.auto_reset and env.specific_reset_id is None
           and env._valid_reset_state_ids is None, 'unsupported reset policy')
    _check(not hasattr(env, 'reset_state_ids') and
           env._generator.bit_generator.state == np.random.default_rng(env.seed).bit_generator.state,
           'reset generator already used')


def install(cls, seed, start):
    """Activate on the pinned LiberoEnv class. start is the absolute source step."""
    skip = _offset(seed, start)
    _check(not hasattr(cls, '_weaver_reset_stream'), 'already installed')
    original = cls.update_reset_state_ids

    @wraps(original)
    def update(self):
        if not self.is_eval and not getattr(self, '_weaver_stream_positioned', False):
            _check_env(self, seed)
            # Preserve NumPy bounded-integer rejection and buffering semantics.
            # Advancing the bit generator by a raw-word count is not equivalent.
            for _ in range(skip):
                self._get_random_reset_state_ids(self.num_group)
            self._weaver_stream_positioned = True
        return original(self)

    cls.update_reset_state_ids = update
    cls._weaver_reset_stream = (seed, start)


def _digest(rows):
    # Same ordered keys and encoding as group_trace._summary.
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def _receipts(work, count):
    folder = Path(work)/'groups'
    paths = [folder/f'env{rank}.jsonl' for rank in range(RANKS)]
    _check(set(folder.glob('env*.jsonl')) == set(paths), 'missing or extra environment logs')
    for path in paths:
        _check(path.resolve() == path, 'redirected environment log')
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        _check(len(records) == count, 'unexpected row count in ' + path.name)
        yield records


def evidence(work, steps, seed, start):
    """Replay expected draws with NumPy, then verify all recorded groups.

    Historical digests are predictions from the seed. Callers can compare them
    against earlier jobs' group_trace cycle digests without copying those logs.
    Sampling is with replacement. Individual repeated trials are allowed.
    """
    out = dict(protocol=PROTOCOL, valid=False, errors=[], cycles=[],
               previous_schedule_sha256=[], no_replayed_rank_cycles=False)
    try:
        import numpy as np

        skip = _offset(seed, start)
        _check(steps and all(type(s['step']) is int and s['step'] == start+i+1
                             for i, s in enumerate(steps)), 'nonconsecutive steps')
        out.update(seed=seed, source_step=start, origin_step=ORIGIN, skipped_waves_per_rank=skip)
        size = WAVES * GROUPS
        records = list(_receipts(work, len(steps)*size))
        generators = [np.random.default_rng(seed+rank) for rank in range(RANKS)]
        seen = set()
        verified = []
        fields = ('cycle', 'rank', 'wave', 'group', 'task_id', 'trial_id', 'seed')
        for step in range(ORIGIN+1, start+len(steps)+1):
            cycle = step-start
            rows = []
            for rank, gen in enumerate(generators):
                ids = tuple(int(x) for _ in range(WAVES)
                            for x in gen.integers(0, 10*TRIALS, size=(GROUPS,)))
                _check(ids not in seen, f'replayed rank schedule at step {step} rank {rank}')
                seen.add(ids)
                for j, reset_id in enumerate(ids):
                    wave, group = divmod(j, GROUPS)
                    task, trial = divmod(reset_id, TRIALS)
                    key = (rank, wave, group, task, trial)
                    if cycle > 0:
                        entry = records[rank][(cycle-1)*size + j]
                        observed = tuple(entry.get(k) for k in fields)
                        expected = (cycle, *key, seed+rank)
                        _check(entry.get('event') == 'group' and all(type(v) is int for v in observed)
                               and observed == expected,
                               f'step {step} expected {expected}, observed {observed}')
                    rows.append(key)
            if cycle <= 0:
                out['previous_schedule_sha256'].append(_digest(rows))
            else:
                verified.extend(rows)
                out['cycles'].append(dict(step=step, groups=len(rows), schedule_sha256=_digest(rows)))
        out.update(valid=True, groups=len(verified), schedule_sha256=_digest(verified),
                   no_replayed_rank_cycles=True)
    except Exception as exc:
        out['errors'].append(f'{type(exc).__name__}: {exc}'[:500])
    return out
