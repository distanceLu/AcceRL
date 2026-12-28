"""Bounded four-GPU GRPO pipeline. Original D8/D9 trials stay two rounds.

In a longer opt-in series, D8 always uses v7. Dk uses v(k-1) for fresh,
v(k-2) for the fixed-lag arms. REFRESH3 restarts from the latest policy at D11.
Public-SFT controls use D1--D6 and real version/optimizer clocks starting at zero.
Only prefetched data overlaps generation with the prior update.
Every weight transfer waits for all workers to finish the preceding rollout.
"""
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import time

from .variants import (FRESH, DELAY, PREFETCH, REFRESH3, ADAPTIVE, MID_REFRESH_DATA,
                       SFT_PROTOCOLS, SFT_FRESH, origin, valid_end)

WARM_MODES = (FRESH, DELAY, PREFETCH, REFRESH3)
MODES = (*WARM_MODES, *SFT_PROTOCOLS, ADAPTIVE)


def _check(ok, why):
    if not ok:
        raise ValueError('lag runner: ' + why)


def _work(obj):
    return Path(obj.cfg.runner.logger.log_path).parent


def _write(path, row):
    path.parent.mkdir(exist_ok=True)
    _check(path.resolve() == path, 'redirected receipt')
    with path.open('x', encoding='utf-8') as stream:
        json.dump(row, stream, allow_nan=False)


def fresh(mode, step, schedule=None):
    """Only the adaptive arm consumes the per-run admission ledger."""
    if mode == ADAPTIVE:
        from .freshness import admitted
        return not admitted(schedule, step)
    return (step == origin(mode)+1 or mode in (FRESH,SFT_FRESH)
            or (mode == REFRESH3 and step == MID_REFRESH_DATA))


def prefetched(mode, data_step, schedule=None):
    return mode in (PREFETCH, REFRESH3, ADAPTIVE) and not fresh(mode, data_step, schedule)


def _version(mode, step, schedule=None):
    return step - 1 if fresh(mode, step, schedule) else step - 2


def _transmit(mode, step, end, schedule=None):
    # Publish current weights for this step, or after consuming Dk if D(k+1)
    # needs them. A fresh generation shares its version with its next prefetch.
    return fresh(mode, step, schedule) or (step < end and not fresh(mode, step+1, schedule))


@contextmanager
def _span(worker, key, mode, series):
    # Both roles are on the same host. Record actual worker execution, not
    # when the driver happened to call wait() on an already finished handle.
    version = int(worker.version)
    rank = int(worker._rank)
    step = (version if key == 'actor' else int(worker.global_step)) + 1
    row = dict(mode=mode, role=key, rank=rank, step=step, version=version,
               wall_start_ns=time.time_ns(), start_ns=time.monotonic_ns())
    yield
    row.update(end_ns=time.monotonic_ns(), wall_end_ns=time.time_ns())
    start = origin(mode)
    _check(0 <= rank < 4 and start < step <= start+(6 if series else 2) and worker.version == version
           and (key == 'actor' or worker.global_step == step-1)
           and version == (step-1 if key == 'actor' else _version(mode, step, _work(worker))),
           'worker rank, step or policy version')
    _write(_work(worker)/'lag_runner'/f'{key}-{rank}-{step}.json', row)


def install_worker(cls, key, mode, *, series=False):
    """Install after the policy/trajectory audit wrappers in matched.activate."""
    _check(key in ('actor', 'worker') and mode in MODES and not hasattr(cls, '_weaver_lag_runner_peer'),
           'unexpected or duplicate peer')
    if key == 'actor':
        train = cls.run_training

        @wraps(train)
        def measured_train(self, *args, **kwargs):
            with _span(self, key, mode, series):
                return train(self, *args, **kwargs)

        cls.run_training = measured_train
    else:
        generate = cls.generate

        @wraps(generate)
        async def measured_generate(self, *args, **kwargs):
            with _span(self, key, mode, series):
                return await generate(self, *args, **kwargs)

        cls.generate = measured_generate
    cls._weaver_lag_runner_peer = (key, mode)
    cls._weaver_lag_series = series


class _Snapshot:
    """consume_durations drains the worker group's counters, across all RPCs."""
    def __init__(self, handle):
        self.result = handle.wait()
        self.times = handle.consume_durations(return_per_rank=True)

    def wait(self):
        return self.result

    def consume_durations(self, return_per_rank=False):
        return self.times if return_per_rank else self.times[0]


def _launch(runner, step):
    # This advances trajectory/RNG keys only. HF set_global_step does not
    # assign the published policy version. Only update_rollout_weights does.
    runner.env.set_global_step(step-1).wait()
    runner.rollout.set_global_step(step-1).wait()
    dispatched = time.monotonic_ns()
    env = runner.env.interact(input_channel=runner.env_channel, rollout_channel=runner.rollout_channel,
                              reward_channel=runner.reward_channel)
    rollout = runner.rollout.generate(input_channel=runner.rollout_channel,
                                      output_channel=runner.env_channel,
                                      actor_channel=runner.actor_channel)
    return dispatched, env, rollout


def _run(runner, mode, series=False):
    cfg = runner.cfg.runner
    end=runner.max_steps
    start_step=origin(mode)
    _check(mode in MODES and runner.global_step == start_step and
           valid_end(start_step,end) and (series or (start_step,end)==(7,9)) and
           cfg.save_interval == (2 if end-start_step>2 else end)
           and cfg.val_check_interval <= 0 and runner.weight_sync_interval == 1
           and not runner.overlap_env_bootstrap and runner.reward is None
           and not cfg.get('use_training_pipeline', False)
           and not any(runner._should_profile_step(i) for i in range(start_step,end)),
           'unsupported training origin, schedule, validation or auxiliary pipeline')
    start = time.time()
    summary = dict(mode=mode, wall_start_ns=time.time_ns(), start_ns=time.monotonic_ns(), cycles=[])
    pending = None
    plan = {}
    adaptive = mode == ADAPTIVE
    if adaptive:
        from . import freshness
        _check(series, 'adaptive admission requires a bounded series')
        summary.update(admission_seed=int(runner.cfg.actor.seed), admissions=plan)
    if series:summary['series_end']=end
    for index in range(start_step,end):
        step = index + 1
        current_fresh = fresh(mode, step, plan)
        row = dict(step=step, version=_version(mode, step, plan),
                   transmitted=current_fresh if adaptive else _transmit(mode,step,end),
                   start_ns=time.monotonic_ns())
        def transmit():
            row['sync_start_ns']=time.monotonic_ns()
            runner.update_rollout_weights()
            row['sync_end_ns']=time.monotonic_ns()
        # Only D(step+1) can require a transmission after collection.
        # Do not speculate about a still-open generation.
        after = not current_fresh and (step < end if adaptive else row['transmitted'])
        _check((pending is not None) == prefetched(mode, step, plan), 'unexpected pending generation')
        with runner.timer('step', trace_args={'step_idx': index}):
            # The Actor already holds the next policy. Never overwrite a
            # pending rollout's weights while that version is still in use.
            if after:
                runner.actor.set_global_step(index).wait()
            else:
                with runner.timer('sync_weights'):
                    runner.actor.set_global_step(index).wait()
                    if row['transmitted']:transmit()
            # For prefetch D9 this is the residual wait and receive time only.
            # Full generation times are recorded by the peer spans above.
            with runner.timer('generate_rollouts'):
                dispatched, eh, rh = pending if pending is not None else _launch(runner, step)
                pending = None
                row.update(dispatch_ns=dispatched, receive_ns=time.monotonic_ns())
                runner.actor.recv_rollout_trajectories(input_channel=runner.actor_channel).wait()
                env = _Snapshot(eh)
                rollout = _Snapshot(rh)
                row['collected_ns'] = time.monotonic_ns()
            if adaptive and step < end:
                flag, begin, finish = freshness.publish(_work(runner), summary['admission_seed'], step+1, plan)
                plan[str(step+1)] = flag
                row.update(decision_start_ns=begin, decision_end_ns=finish)
                if after:
                    row['transmitted'] = flag
            if after:
                with runner.timer('sync_weights'):
                    if row['transmitted']:transmit()
            with runner.timer('cal_adv_and_returns'):
                rm = runner.actor.compute_advantages_and_returns().wait()
            if step < end and prefetched(mode, step+1, plan):
                pending = _launch(runner,step+1)
            with runner.timer('actor_training'):
                row['train_ns'] = time.monotonic_ns()
                ah = runner.actor.run_training()
                tm = ah.wait()
                row['trained_ns'] = time.monotonic_ns()
            runner.global_step += 1
            save=(step-start_step)%2==0
            if series:row['saved']=save
            if save:
                if series:row['save_start_ns']=time.monotonic_ns()
                runner._save_checkpoint()
                if series:row['save_end_ns']=time.monotonic_ns()
        row.update(end_ns=time.monotonic_ns(), wall_end_ns=time.time_ns())
        summary['cycles'].append(row)
        runner._log_step_metrics(step=index, start_time=start, start_step=start_step, env_handle=env,
                                 rollout_handle=rollout, actor_training_handle=ah, reward_handle=None,
                                 actor_rollout_metrics=rm, actor_training_metrics=tm, eval_metrics={})
    summary.update(end_ns=row['end_ns'], wall_end_ns=row['wall_end_ns'], saved_step=runner.global_step)
    runner._finish_run()
    _write(_work(runner)/'lag_runner.json', summary)


def install(cls, mode, *, series=False):
    _check(mode in MODES and not hasattr(cls, '_weaver_lag_runner'), 'unexpected or duplicate runner')
    original = cls.run

    @wraps(original)
    def run(self):
        return _run(self, mode, series)

    cls.run = run
    cls._weaver_lag_runner = mode
    cls._weaver_lag_series = series


def _union(rows):
    spans = []
    for left, right in sorted((r['start_ns'], r['end_ns']) for r in rows):
        if spans and left <= spans[-1][1]:
            spans[-1][1] = max(right, spans[-1][1])
        else:
            spans.append([left, right])
    return spans


def _read(path):
    _check(path.resolve() == path and path.is_file(), 'missing or redirected ' + path.name)
    return json.loads(path.read_bytes())


def evidence(work, mode, *, series_end=None, seed=None):
    """Verify driver order, policy barriers, every rank and every overlap window."""
    out = dict(valid=False, errors=[])
    try:
        root = Path(work)
        d = _read(root/'lag_runner.json')
        target=9 if series_end is None else series_end
        start_step=origin(mode)
        _check(valid_end(start_step,target) and d.get('series_end')==series_end and
               mode in MODES and d['mode']==mode and d['saved_step']==target,'mode or endpoint')
        _check(len(d['cycles'])==target-start_step and d['end_ns']==d['cycles'][-1]['end_ns'],'driver length')
        plan = None
        if mode == ADAPTIVE:
            from . import freshness
            _check(series_end is not None, 'unbounded adaptive plan')
            plan = freshness.verify(root, d, expected_seed=seed)
        workers = []
        paths = set()
        previous=None
        for step, cycle in enumerate(d['cycles'], start_step+1):
            _check(cycle['step'] == step and cycle['version'] == _version(mode, step, plan)
                   and cycle['transmitted'] is _transmit(mode,step,target,plan), 'wrong policy control')
            _check((previous['end_ns']if previous else d['start_ns'])<=cycle['start_ns'],'driver order')
            _check(cycle['start_ns'] <= cycle['receive_ns'] < cycle['collected_ns']
                   <= cycle['train_ns'] < cycle['trained_ns'] <= cycle['end_ns'], 'driver phase order')
            if series_end is not None:
                if cycle['transmitted']:
                    left,right=(('start_ns','dispatch_ns') if fresh(mode,step,plan)
                                else ('collected_ns','train_ns'))
                    _check(cycle[left]<=cycle['sync_start_ns']<cycle['sync_end_ns']<=cycle[right],
                           'weight transfer raced rollout or training')
                else:
                    _check('sync_start_ns'not in cycle and 'sync_end_ns'not in cycle,'extra transfer')
                _check(cycle['saved'] is ((step-start_step)%2==0),'checkpoint schedule')
                if cycle['saved']:
                    _check(cycle['trained_ns']<=cycle['save_start_ns']<cycle['save_end_ns']<=cycle['end_ns'],
                           'checkpoint outside update boundary')
                else:
                    _check('save_start_ns'not in cycle and 'save_end_ns'not in cycle,'extra checkpoint')
            if previous and prefetched(mode,step,plan):
                _check(max(previous['collected_ns'],previous.get('sync_end_ns',0)) <=
                       cycle['dispatch_ns'] <= previous['train_ns'],'prefetch before publication or after training')
            else:
                _check(cycle['start_ns'] <= cycle['dispatch_ns'] <= cycle['receive_ns'],
                       'unexpected early dispatch')
            for role, left, right in (('actor', 'train_ns', 'trained_ns'),
                                      ('worker', 'dispatch_ns', 'collected_ns')):
                for rank in range(4):
                    path = root/'lag_runner'/f'{role}-{rank}-{step}.json'
                    paths.add(path)
                    r = _read(path)
                    _check((r['mode'], r['role'], r['rank'], r['step']) == (mode, role, rank, step)
                           and r['version'] == (step-1 if role == 'actor' else cycle['version']),
                           'unexpected peer identity or version')
                    _check(cycle[left] <= r['start_ns'] < r['end_ns'] <= cycle[right],
                           'worker outside dispatch interval')
                    workers.append(r)
            previous=cycle
        _check(paths == set((root/'lag_runner').glob('*.json')), 'extra peer receipts')
        intervals=[]; windows=[]
        for step in range(start_step+2,target+1):
            a = [r for r in workers if r['role']=='actor' and r['step']==step-1]
            b = [r for r in workers if r['role']=='worker' and r['step']==step]
            spans = [[max(x,u),min(y,v)]for x,y in _union(a)for u,v in _union(b)if max(x,u)<min(y,v)]
            duration=sum(y-x for x,y in spans)/1e9
            all_peers=max(0,min(r['end_ns']for r in a+b)-max(r['start_ns']for r in a+b))/1e9
            _check((all_peers>0 if prefetched(mode,step,plan) else duration==0),'unexpected overlap')
            intervals.extend(spans)
            windows.append(dict(rollout_step=step,actor_step=step-1,overlap_s=duration,
                                all_peers_overlap_s=all_peers))
        overlap = sum(end-begin for begin, end in intervals) / 1e9
        common = sum(w['all_peers_overlap_s']for w in windows)
        if series_end is not None:out['windows']=windows
        out.update(d, workers=workers, wall_s=(d['end_ns']-d['start_ns'])/1e9,
                   overlap_s=overlap, all_peers_overlap_s=common, overlap_intervals_ns=intervals, valid=True)
    except Exception as exc:
        out['errors'].append(f'{type(exc).__name__}: {exc}'[:500])
    return out
