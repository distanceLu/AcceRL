"""Exercise the real driver and peer wrappers with host-only async handles."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import time
from types import SimpleNamespace as NS
import unittest

from . import lag_runner as lag


class Config(NS):
    def get(self, name, default):
        return getattr(self, name, default)


class Handle:
    def __init__(self, tasks=(), group=None):
        self.tasks, self.group = tasks, group

    def wait(self):
        return [f.result(timeout=8) for f in self.tasks]

    def consume_durations(self, return_per_rank=False):
        self.wait()
        assert return_per_rank and len(self.group.times) == 1
        result, = self.group.times
        self.group.times.clear()
        return {'step': result}, [{'step': result}]*4


def scenario(root, pool, mode, *, actor_first=False, fail=False, end=9, series=False, windows=None):
    origin = lag.origin(mode)
    cfg = NS(runner=Config(save_interval=2 if end>9 or not origin else 9, max_steps=end,
                           val_check_interval=-1, logger=NS(log_path=str(root/'results'))))
    barrier, started = Barrier(8), Event()
    pre = mode in (lag.PREFETCH,lag.REFRESH3,lag.ADAPTIVE)
    if mode == lag.ADAPTIVE:
        assert 9 in windows
        cfg.actor = NS(seed=401)
    def shared(d):
        if mode == lag.ADAPTIVE:
            return d in windows
        return pre and 9 <= d <= end and not (mode==lag.REFRESH3 and d==11)

    class Peer:
        def __init__(self, rank):
            self.cfg, self._rank = cfg, rank
            self.global_step = self.version = -1

    class Worker(Peer):
        async def generate(self, **kw):
            assert kw == dict(input_channel='Rollout', output_channel='Env', actor_channel='Actor')
            if shared(self.global_step+1):
                if not actor_first:
                    started.set()
                barrier.wait(timeout=4)
            if fail and self.global_step == 8:
                raise RuntimeError('generation failed')
            return self.version

    class Actor(Peer):
        def run_training(self):
            if shared(self.version+2):
                if actor_first:
                    started.set()
                barrier.wait(timeout=4)
            return {'trained': self.version}

    lag.install_worker(Worker, 'worker', mode, series=series)
    lag.install_worker(Actor, 'actor', mode, series=series)

    class Group:
        def __init__(self, cls):
            self.peers = [cls(rank) for rank in range(4)]
            self.times = []

        def set_global_step(self, step):
            assert not self.times, 'previous step timers not drained before dispatch'
            self.index = step
            for p in self.peers:
                p.global_step = step
                if isinstance(p, Actor):
                    p.version = step
            return Handle()

        def interact(self, **kwargs):
            assert kwargs == dict(input_channel='Env', rollout_channel='Rollout', reward_channel=None)
            self.times.append(self.index)
            return Handle([pool.submit(dict, epoch=self.index)]*4, self)

        def generate(self, **kwargs):
            self.times.append(self.index)

            def call(p):
                if pre and actor_first and p.global_step == 8:
                    assert started.wait(4)
                return asyncio.run(p.generate(**kwargs))

            self.current = Handle([pool.submit(call, p) for p in self.peers], self)
            return self.current

        def recv_rollout_trajectories(self, input_channel):
            assert input_channel == 'Actor' and not self.times
            assert self.index == runner.rollout.index == runner.env.index
            self.behavior = runner.rollout.current.wait()
            runner.received.append(self.behavior)
            return Handle()

        def compute_advantages_and_returns(self):
            return Handle([pool.submit(dict, policy=v) for v in self.behavior])

        def run_training(self):
            self.times.append(self.index)

            def call(p):
                if pre and not actor_first and p.version == 7:
                    assert started.wait(4)
                return p.run_training()

            return Handle([pool.submit(call, p) for p in self.peers], self)

    class Runner:
        global_step, max_steps, weight_sync_interval = origin, end, 1
        overlap_env_bootstrap = False
        reward = reward_channel = None
        actor_channel, env_channel, rollout_channel = 'Actor', 'Env', 'Rollout'

        def run(self):
            raise AssertionError('unpatched')

        def _should_profile_step(self, i):
            return False

        @contextmanager
        def timer(self, name, **kwargs):
            t = time.monotonic_ns()
            yield
            assert name not in self.timers
            self.timers[name] = time.monotonic_ns()-t

        def update_rollout_weights(self):
            self.syncs.append(self.global_step)
            for a, r in zip(self.actor.peers, self.rollout.peers):
                assert self.global_step == a.version
                r.version = a.version

        def _save_checkpoint(self):
            self.saves.append(self.global_step)

        def _log_step_metrics(self, **kw):
            step = kw['step']
            for name in ('env', 'rollout', 'actor_training'):
                h = kw[name+'_handle']
                assert h.consume_durations(return_per_rank=True)[0]['step'] == step
            assert kw['env_handle'].wait() == [dict(epoch=step)]*4
            assert kw['actor_training_metrics'] == [dict(trained=step)]*4
            assert kw['actor_rollout_metrics'] == [dict(policy=v) for v in self.received[-1]]
            assert not kw['eval_metrics'] and kw['reward_handle'] is None
            assert all(self.timers[k] > 0 for k in ('step', 'sync_weights', 'generate_rollouts',
                                                     'cal_adv_and_returns', 'actor_training'))
            self.logs.append(step)
            self.timers.clear()

        def _finish_run(self):
            self.done = True

    lag.install(Runner, mode, series=series)
    runner = Runner()
    runner.cfg, runner.timers = cfg, {}
    runner.syncs, runner.saves, runner.logs, runner.received = [], [], [], []
    runner.actor, runner.rollout, runner.env = Group(Actor), Group(Worker), Group(Peer)
    return runner


class LagRunner(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.pool = ThreadPoolExecutor(max_workers=12)
        self.addCleanup(self.pool.shutdown)

    def check_run(self, mode, actor_first=False):
        runner = scenario(self.root, self.pool, mode, actor_first=actor_first)
        runner.run()
        report = lag.evidence(self.root, mode)
        self.assertTrue(report['valid'], report)
        json.dumps(report, allow_nan=False)
        self.assertEqual(runner.syncs, [7, 8] if mode == lag.FRESH else [7])
        self.assertEqual(runner.received, [[7]*4, [8 if mode == lag.FRESH else 7]*4])
        self.assertEqual(runner.saves, [9])
        self.assertTrue(runner.done)
        self.assertEqual(runner.logs, [7, 8])
        self.assertEqual(len(report['workers']), 16)
        self.assertLess(report['overlap_s'], report['wall_s'])
        self.assertEqual(report['all_peers_overlap_s'] > 0, mode == lag.PREFETCH)
        self.assertGreaterEqual(report['overlap_s'], report['all_peers_overlap_s'])
        return report

    def test_fresh_serial(self):
        self.check_run(lag.FRESH)

    def test_series_does_not_accumulate_lag(self):
        for mode in lag.WARM_MODES:
            for end in (9,11,13):
                with self.subTest(mode=mode,end=end), TemporaryDirectory() as td:
                    folder=Path(td).resolve()
                    r=scenario(folder,self.pool,mode,end=end,series=True)
                    r.run()
                    report=lag.evidence(folder,mode,series_end=end)
                    self.assertTrue(report['valid'],report)
                    self.assertEqual(r.logs,list(range(7,end)))
                    self.assertEqual(r.saves,list(range(9,end+1,2)))
                    expected=[s-1 if mode==lag.FRESH or (mode==lag.REFRESH3 and s==11) else max(7,s-2)for s in range(8,end+1)]
                    self.assertEqual(r.received,[[i]*4 for i in expected])
                    self.assertEqual(r.syncs,sorted(set(expected)))
                    self.assertEqual(report['all_peers_overlap_s']>0,mode in (lag.PREFETCH,lag.REFRESH3))
                    self.assertEqual(len(report['windows']),end-8)
                    for i,window in enumerate(report['windows'],9):
                        self.assertEqual(window['rollout_step'],i)
                        self.assertEqual(window['all_peers_overlap_s']>0,mode==lag.PREFETCH or (mode==lag.REFRESH3 and i!=11))
                    self.assertEqual(len(report['workers']),8*(end-7))
                    self.assertFalse(lag.evidence(folder,mode)['valid'])
                    self.assertFalse(lag.evidence(folder,mode,series_end=10)['valid'])

    def test_cannot_skip_refresh_or_save(self):
        r=scenario(self.root,self.pool,lag.PREFETCH,end=13,series=True)
        r.run()
        path=self.root/'lag_runner.json'
        for idx,key,value in ((2,'version',7),(3,'transmitted',False),
                              (3,'saved',False),(5,'dispatch_ns',1),(2,'sync_end_ns',1)):
            original=path.read_bytes()
            d=json.loads(original)
            d['cycles'][idx][key]=value
            path.write_text(json.dumps(d))
            self.assertFalse(lag.evidence(self.root,lag.PREFETCH,series_end=13)['valid'])
            path.write_bytes(original)

    def test_delay_serial(self):
        self.check_run(lag.DELAY)

    def test_prefetch_immediate_rollout(self):
        self.check_run(lag.PREFETCH)

    def test_prefetch_actor_starts_first(self):
        self.check_run(lag.PREFETCH, actor_first=True)

    def test_generation_failure_never_emits_success_or_saves(self):
        runner = scenario(self.root, self.pool, lag.PREFETCH, fail=True)
        with self.assertRaisesRegex(RuntimeError, 'generation failed'):
            runner.run()
        self.assertFalse(runner.saves)
        self.assertFalse(lag.evidence(self.root, lag.PREFETCH)['valid'])

    def test_reject_changed_or_missing_peer(self):
        self.check_run(lag.DELAY)
        path = self.root/'lag_runner/worker-1-9.json'
        row = json.loads(path.read_bytes())
        for k, v in (('version', 8), ('end_ns', 1), ('role', 'actor'), ('rank', 0)):
            path.write_text(json.dumps(dict(row, **{k:v})), encoding='utf-8')
            self.assertFalse(lag.evidence(self.root, lag.DELAY)['valid'])
        path.unlink()
        self.assertFalse(lag.evidence(self.root, lag.DELAY)['valid'])

    def test_invalid_settings_rejected_before_first_rpc(self):
        for k, v in (('save_interval', 1), ('val_check_interval', 9), ('use_training_pipeline', True)):
            runner = scenario(self.root, self.pool, lag.DELAY)
            setattr(runner.cfg.runner, k, v)
            with self.assertRaises(ValueError):
                runner.run()
            self.assertFalse(runner.syncs)
        with self.assertRaises(ValueError):
            lag.install(type(runner), lag.DELAY)
        with self.assertRaises(ValueError):
            lag.install(type('Empty', (), {}), 'unknown')
