"""No devices required. Exercise cross-process progress, the real replay draw and the trainer yield."""
import asyncio
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import supply_progress as sp
import jit_gae_runtime as jit
from test_bidirectional_ddp_cpu import _make_cohort, _make_ddp_owner
from test_fresh_policy_replay_cpu import Ledger, Writer, runtime_replay_class
from test_model_free_critic_pruning_cpu import real_segment


def submit_requests(path, eid, n):
    with closing(sp.Progress(path)) as p:
        for _ in range(n):
            p.request(eid)


class ProgressTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'counters'
        sp.create(self.path)
        self.p = sp.Progress(self.path)
        self.addCleanup(self.p.close)
        self.inv = dict(eligible_next=412, two_version_slots=650, batch_size=576, policy_version=9)

    def test_concurrent_exact_actions_and_stale_tokens(self):
        children = [multiprocessing.get_context('spawn').Process(target=submit_requests,
            args=(self.path,str(i),12+i)) for i in range(3)]
        for child in children:
            child.start()
        for child in children:
            child.join(timeout=60)
            if child.is_alive():
                child.terminate()
                child.join()
            self.assertEqual(child.exitcode, 0)
        self.p.added('0', 12)
        state = self.p.admit('first', 10)
        self.assertEqual((state['active'],state['chunks']), (2,27))
        self.p.added('1', 13)
        self.p.request('2')
        with self.assertRaises(RuntimeError):
            self.p.decide('another', self.inv, 'forecast')
        record = self.p.decide('first', self.inv, 'forecast')
        self.assertEqual(record['active'],2)
        self.assertEqual(record['chunks'],27)
        self.assertTrue(record['yield_once'])
        with self.assertRaises(RuntimeError):
            self.p.decide('first', self.inv, 'forecast')
        with self.assertRaises(RuntimeError):
            self.p.added('2',14)
        self.p.added('2',15)
        self.assertEqual(self.p.admit('last',11)['active'],0)

    def test_guard_scope_and_rounding(self):
        env = dict(ACCERL_DATA_DIR=str(self.path.parent),ACCERL_RUN_ID='one',
                   ACCERL_ROLLOUT_INVENTORY_GATE='1',ACCERL_TRAINER_YIELD_CONTROL='forecast')
        cfg = SimpleNamespace(model_free=True, train_task_ids=[5,7,8],real_workers=12)
        sp.configure(env,cfg,'libero_spatial','uniform_blocks',validating=True)
        self.assertNotIn(sp.PAGE,env)
        sp.configure(env,cfg,'libero_spatial','uniform_blocks',validating=False)
        self.assertTrue(Path(env[sp.PAGE]).is_file())
        with self.assertRaises(FileExistsError):
            sp.configure(env,cfg,'libero_spatial','uniform_blocks',validating=False)
        cfg.train_task_ids = None
        with self.assertRaises(ValueError):
            sp.configure(env,cfg,'libero_spatial','uniform_blocks',validating=False)
        self.assertIsNone(sp.forecast(1,1,0,0,False))
        self.assertIsNone(sp.forecast(1,1,1,2,True))
        self.assertFalse(sp.eligible(9,10,4))
        self.assertTrue(sp.eligible(10,420,2.5))
        self.assertFalse(sp.eligible(10,420,2.499))
        self.assertFalse(sp.eligible(10,576,3))
        for xs in [(0,1,1,5,False),(10,9,0,0,False),(1,2,13,14,False),(1,2,1,29,False)]:
            with self.assertRaises(ValueError):
                sp.forecast(*xs)

    def test_same_stock_can_change_decision_and_one_midpoint_only(self):
        for mode, chunks, expected in [('forecast-shadow', 1, 0), ('forecast', 1, 1), ('forecast', 23, 0)]:
            with self.subTest(mode=mode,chunks=chunks):
                for n in range(10):
                    for _ in range(chunks):
                        self.p.request(str(n))
                self.p.admit('fresh', 10)
                dec = self.p.decide('fresh',self.inv,mode)
                inv = dict(self.inv, supply_prediction=dec)
                ids, batch, denoms = _make_cohort(144, version=9)
                obs, actions, _, logits, _ = batch
                owner,engine = _make_ddp_owner(ids, version=9, admission_inventory=inv)
                owner.capture_policy_metadata['fresh_reservation_token']='fresh'
                env=dict(ACCERL_FAST_JIT_BOUNDARIES='1', ACCERL_JIT_TRAIN_MICRO='24',
                         ACCERL_TRAINER_YIELD_GATE='0', ACCERL_TRAINER_YIELD_CONTROL=mode,ACCERL_MF_H2D_PREFETCH='0')
                events=[]
                with patch.dict(os.environ,env),patch.object(jit.time,'sleep',side_effect=events.append):
                    jit.run_jit_policy_update(owner,obs,actions,logits,original_denominators=denoms,
                        micro_begin=lambda *args,**kw:events.append('begin'),micro_end=lambda *a,**kw:None,
                        trim=lambda *a:None)
                self.assertEqual(engine.global_steps, 1)
                self.assertEqual(events,['begin']*3+[0.175]*expected+['begin']*3)
                record = next(e['details'] for k,e in owner._events if k=='jit_gae_optimizer_window')
                self.assertEqual(record['trainer_yield_micro_count'], expected)
                self.assertEqual(record['supply_prediction'], dec)
                dec['yield_once']=not dec['yield_once']
                with self.assertRaises(ValueError):
                    jit.compute_trainer_yield_plan(inv,enabled=False,num_micros=6,control=mode)
                for n in range(10):
                    self.p.added(str(n),chunks)

    def test_replay_admission_distinct_from_later_stock(self):
        with patch.dict(os.environ,ACCERL_TRAJECTORY_JIT='1',ACCERL_TRAINER_YIELD_CONTROL='forecast',
                        ACCERL_SUPPLY_PROGRESS_PAGE=str(self.path)), patch.object(sp,'current',return_value=self.p):
            replay = runtime_replay_class()(2400, dict(real_only=True, real_fraction=1., real_policy_replay=True,
                    refresh_gae=True, signal_telemetry=True, replay_age_limits=True))
        replay.capture_ledger,replay.telemetry=Ledger(),Writer()
        replay.configure_fresh([object()]*4)
        replay.set_fresh_versions(5,0)
        for i in range(100):
            seg=real_segment(i,9)
            for _ in range(seg.count):
                self.p.request(seg.episode_id)
            replay.add_segment(seg)
        replay.fresh_store.rng=random.Random(11)
        token=replay.admit_model_free_batch(576)['reservation_token']
        self.p.request('inflight')
        self.p.admit(token,6)
        self.p.request('inflight')
        shards=asyncio.run(replay.trajectory_jit_shards(576))
        record=next(row['details']['supply_shadow_v1']['prediction'] for kind,row in replay.telemetry.events
                    if kind=='trajectory_jit_placement')
        self.assertEqual(record['chunks'],1)
        self.assertFalse(record['yield_once'])
        for shard in shards:
            self.assertEqual(shard[-1]['admission_inventory']['supply_prediction'],record)
