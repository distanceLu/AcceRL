"""CPU-only group trace contract tests with no training or remote I/O."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch

from . import group_trace as trace


def env_type():
    class Env:
        num_envs, group_size = 16, 8
        is_eval = auto_reset = ignore_terminations = False
        cfg = SimpleNamespace(task_suite_name='libero_spatial', max_episode_steps=512)
        seed, seed_offset = 28, 0

        def reset(self):
            self.elapsed_steps = np.zeros(16, dtype=np.int32)
            self.task_ids = np.repeat([5, 0], 8)
            self.trial_ids = np.repeat([1, 2], 8)
            self.obs = ({'states':torch.arange(48).reshape(16,3),
                         'main_images':torch.ones(16,2,2,3,dtype=torch.uint8),
                         'wrist_images':torch.ones(16,2,2,3,dtype=torch.uint8)}, {})
            return self.obs

        def chunk_step(self, commands):
            self.elapsed_steps += 8
            self.success_once = (self.won > 0) & (self.elapsed_steps >= self.won)
            self.success_episode_len = np.where(self.success_once, self.won, 0)
            return commands
    trace.install_env(Env)
    return Env


def actor_type():
    class Actor:
        def _process_received_rollout_batch(self, batch, spec):
            return batch, spec
    trace.install_actor(Actor)
    return Actor


def actor_batch(won):
    # Include one terminal action at 512 alongside failures of the same length.
    n = torch.as_tensor(won).long()
    lengths = torch.where(n>0, n, 512)
    mixed = ((n > 0).reshape(-1,8).sum(1) % 8 != 0).repeat_interleave(8)
    index = torch.arange(1,513).reshape(64,1,8)
    lengths = lengths[None,:,None].expand(64,256,8)
    first = n[None,:,None]==index
    return dict(loss_mask_sum=lengths, loss_mask=(index<=lengths) & mixed[None,:,None],
                rewards=5.0 * first.float())


def emit(work, ambiguous=False, rounds=1):
    env_cls, actor_cls = env_type(), actor_type()
    commands = torch.empty(16,8,7)
    actors = []
    for rank in range(4):
        a = actor_cls()
        a._rank = 3-rank
        a.cfg = SimpleNamespace(runner=SimpleNamespace(logger=SimpleNamespace(log_path=str(work/'results'))))
        actors.append(a)
    ref=[]
    with patch.dict(os.environ, LIBERO_CONFIG_PATH=str(work/'libero-config')):
        for r in range(rounds):
            wins, valid = 0, 0
            for rank in range(4):
                env = env_cls() if not r else envs[rank]
                if rank==0 and not r:
                    envs=[]
                if not r:
                    envs.append(env)
                env.seed_offset, env.seed = rank, 28+rank
                outcomes=[]
                for k in range(16):
                    first = 1+r if ambiguous else 1+r+rank
                    env.won=np.array([first, 8, 9, 511, 512, 0, 0, 0]+[0 if k%2 else 16]*8)
                    outcomes.extend(env.won.tolist())
                    hits=int((env.won>0).sum())
                    wins += hits
                    valid += int(np.where(env.won[:8]>0,env.won[:8],512).sum())
                    assert env.reset() is env.obs
                    for _ in range(64):
                        assert env.chunk_step(commands) is commands
                a=actors[rank]
                a._training_round = r
                batch=actor_batch(outcomes)
                snap={k:v.clone() for k,v in batch.items()}
                result=a._process_received_rollout_batch(batch,None)
                assert result[0] is batch
                assert all(torch.equal(batch[k],v)for k,v in snap.items())
            ref.append(dict(step=8+r,metrics=dict(kept_groups=64,post_filter_actions=valid,
                scalars={'env/success_once':wins/1024,'env/num_trajectories':1024})))
    return ref


class GroupTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads,old)
        torch.set_num_threads(1)

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work=Path(tmp.name).resolve()

    def test_trace_two_rounds_and_dynamic_routing(self):
        state=torch.get_rng_state()
        steps=emit(self.work,rounds=2)
        report=trace.evidence(self.work,steps)
        self.assertTrue(report['valid'],report['errors'])
        self.assertEqual(report,trace.evidence(self.work,steps))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertEqual(report['cycles'][0]['source_to_actor_candidates'],[[3],[2],[1],[0]])
        self.assertEqual([v['step']for v in report['cycles']],[8,9])
        self.assertEqual(len(report['hashes']),8)
        self.assertEqual(report['by_task'][5]['groups'],128)
        self.assertEqual(report['by_task'][5]['successes'],640)
        self.assertEqual(report['by_task'][5]['kept_groups'],128)
        self.assertEqual(report['by_task'][0]['kept_groups'],0)
        self.assertEqual(report['by_task'][0]['valid_actions'],0)
        self.assertEqual(report['by_task'][5]['valid_actions'],
                         sum(s['metrics']['post_filter_actions']for s in steps))
        self.assertEqual(report['by_task'][5]['live_rows'],128*(1+1+2+64+64*4))
        self.assertEqual(report['by_task'][5]['unique_trials'],1)
        self.assertEqual(report['by_task'][9]['groups'],0)
        self.assertTrue(json.dumps(report,allow_nan=False))

    def test_equal_outcomes_never_guessed(self):
        report=trace.evidence(self.work,emit(self.work,ambiguous=True))
        self.assertTrue(report['valid'],report['errors'])
        self.assertEqual(report['cycles'][0]['source_to_actor_candidates'],[[0,1,2,3]]*4)

    def test_reject_missing_and_wrong_order(self):
        steps=emit(self.work)
        path=self.work/'groups'/'env0.jsonl'
        original=path.read_bytes()
        for changed in [original.splitlines()[0], original+original, original.replace(b'"task_id":5',b'"task_id":99'), b'{']:
            path.write_bytes(changed)
            report=trace.evidence(self.work,steps)
            self.assertFalse(report['valid'])
            self.assertTrue(report['errors'])
        path.unlink()
        self.assertFalse(trace.evidence(self.work,steps)['valid'])

    def test_actor_and_rollout_checks(self):
        steps=emit(self.work)
        steps[0]['metrics']['post_filter_actions']+=1
        report=trace.evidence(self.work,steps)
        self.assertFalse(report['valid'])
        self.assertIn('actions',str(report['errors']))
        steps[0]['metrics']['post_filter_actions']-=1
        path=self.work/'groups'/'actor0.jsonl'
        path.write_bytes((self.work/'groups'/'actor1.jsonl').read_bytes().replace(b'"rank":1',b'"rank":0'))
        self.assertFalse(trace.evidence(self.work,steps)['valid'])

    def test_diagnostics_do_not_break_training(self):
        env=env_type()()
        env.won=np.zeros(16,dtype=int)
        with patch.dict(os.environ,LIBERO_CONFIG_PATH=str(self.work/'libero-config')):
            self.assertIs(env.reset(),env.obs)
            env.trial_ids[7]=10
            x=torch.empty(16,8,7)
            for _ in range(64):
                self.assertIs(env.chunk_step(x),x)
        self.assertIn('error',(self.work/'groups/env0.jsonl').read_text())
        a=actor_type()()
        a._rank=0
        a.cfg=SimpleNamespace(runner=SimpleNamespace(logger=SimpleNamespace(log_path=str(self.work/'results'))))
        self.assertEqual(a._process_received_rollout_batch({},'unchanged'),({},'unchanged'))
        self.assertIn('error',(self.work/'groups/actor0.jsonl').read_text())

    def test_skip_evaluation_and_propagate_real_exceptions(self):
        with patch.dict(os.environ,LIBERO_CONFIG_PATH=str(self.work/'libero-config')):
            e=env_type()()
            e.is_eval=True
            e.won=np.zeros(16,dtype=int)
            e.reset()
            for _ in range(64):
                e.chunk_step(None)
            self.assertFalse((self.work/'groups').exists())
        class Fail:
            def reset(self):
                raise RuntimeError('real error')
            def chunk_step(self,actions):
                raise RuntimeError('sim error')
        trace.install_env(Fail)
        with self.assertRaisesRegex(RuntimeError,'real error'):
            Fail().reset()
        with self.assertRaisesRegex(RuntimeError,'sim error'):
            Fail().chunk_step(None)

    @unittest.skipUnless(os.environ.get("RLINF_UPSTREAM_ROOT"), "requires pinned RLinf source")
    def test_pinned_reward_and_actor_masks(self):
        # Load the exact source functions without importing Ray or the simulator.
        # The initial all-false chunk and post-success negative reward exercise
        # the boundaries relevant to the first success and the horizon.
        source = Path(os.environ['RLINF_UPSTREAM_ROOT'])/'rlinf'
        ns = dict(torch=torch, np=np, to_tensor=lambda data:data)
        methods = [
            ('utils/nested_dict_process.py', None,
             ('process_nested_dict_for_adv',),
             'debd52a72ce02bb177db41ff30f6fef69363206565b8181ae3144e8d0927227c'),
            ('utils/metric_utils.py', None,
             ('compute_group_success_metrics','compute_loss_mask'),
             '9cce71c1f46b7733f942039c0c62bfe0174e25eeac2f7f40a4b705c2b11cff7e'),
            ('utils/utils.py', None, ('compute_trajectory_loss_mask',),
             'a8537a9bbc289e0bc9181cabec25bdc326bd25fc6029d88a83f51d80fc98d9d5'),
            ('envs/sim/libero/libero_env.py', 'LiberoEnv',
             ('_calc_step_reward','_record_metrics'),
             '08f6c48fd930ef2d123b69ade0a8e19fb47c308b31cf3552c0200240522bc7f4'),
            ('workers/actor/embodied_fsdp_actor_worker.py','EmbodiedFSDPActor',
             ('_process_received_rollout_batch',),
             '43fe0fe9283879e046302925bfcb562fb178e4ecf3e7654d448fac60de1af53e'),
        ]
        for file, cls, funcs, sha in methods:
            raw=(source/file).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),sha)
            tree=ast.parse(raw,file)
            if cls:
                tree=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls)
            selected=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in funcs]
            self.assertEqual(len(selected),len(funcs))
            exec(compile(ast.Module(body=selected,type_ignores=[]),file,'exec'),ns)

        won=np.array([1,8,9,511,512,0,0,0, *([0]*8),
                      *([7]*8), *([0]*8)]*8)
        env=SimpleNamespace(cfg=SimpleNamespace(reward_coef=5.0), use_rel_reward=True,
                            use_step_penalty=False,prev_step_reward=np.zeros(256),
                            returns=np.zeros(256),success_once=np.zeros(256,dtype=bool),
                            success_episode_len=np.zeros(256,dtype=np.int32))
        rewards=[]
        dones=[]
        for now in range(1,513):
            env.elapsed_steps=np.full(256,now)
            terminations=won==now
            reward=ns['_calc_step_reward'](env,terminations)
            ns['_record_metrics'](env,reward,terminations,{})
            rewards.append(reward)
            dones.append(terminations | (now==512))
        np.testing.assert_array_equal(won,env.success_episode_len)

        def chunks(array,initial=False):
            z=torch.as_tensor(np.stack(array).T.copy()).reshape(16,16,64,8).transpose(1,2)
            if initial:
                z=torch.cat([torch.zeros_like(z[:,:1]),z],dim=1)
            return z.flatten(0,1)

        class Algo(dict):
            __getattr__=dict.__getitem__
        cfg=Algo(filter_rewards=True,group_size=8,reward_type='action_level',
                 log_group_success_metrics=True,rewards_lower_bound=0.5,rewards_upper_bound=4.5)
        actor=SimpleNamespace(_env_algorithm_cfgs={'spatial':cfg})
        spec=SimpleNamespace(name='spatial',cfg=SimpleNamespace(rollout_epoch=16),has_loss_mask=True)
        batch=dict(rewards=chunks(rewards).float(),dones=chunks(dones,True))
        out,_=ns['_process_received_rollout_batch'](actor,batch,spec)
        row=trace._actor_sample(out,1)
        groups=[dict(first_success=x,**trace._group(x))for x in won.reshape(-1,8).tolist()]
        a,b,c=trace._signature(groups)
        self.assertEqual(row['first_success'],list(a))
        self.assertEqual(row['valid_actions'],list(b))
        self.assertEqual(row['live_rows'],list(c))


if __name__=='__main__':
    unittest.main()
