"""Task-restricted collection keeps original global IDs and a ten-task frozen evaluation."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_libero10_support_cpu import (ENGINE, WEAVER_RUN, FakeLibero10Env, FakeLibero10Suite,
                                       SpatialTrainingEnvs, launch, site, training)
from initial_state_env import set_real_training_action_horizon
from initial_state_scheduler import CheckpointMismatchError, InitialStateScheduler
from model_free_completion import validate_automatic_completion
from model_free_control import collection_budget
from pipeline_budget import PipelineBudgetConfig
from real_collection import RealCollectionCoordinator


class TaskScopeTests(unittest.TestCase):
    def test_old_pinned_checkout_rejects_new_scope_before_claiming_label(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve()
            pinned=root/'.git-runtime'
            wrapper=pinned/'weaver_run/reference_site/queue_wrapper/queue_entry.py'
            wrapper.parent.mkdir(parents=True)
            wrapper.write_text("import argparse\np=argparse.ArgumentParser()\np.parse_args()\n")
            args=dict(source_commit='b'*40,model_free=True,all_spatial_tasks=True,benchmark='libero_10')
            with patch.multiple(site,HOME=root,EXPERIMENTS=root,CHECKOUT=root/'code',RUNTIME=pinned,PYTHON=sys.executable), \
                 patch.object(site,'ready'),patch.object(site,'lookup',return_value=None),patch.object(site,'latest'), \
                 patch.object(site,'published',return_value='b'*40),patch.object(site,'source_revision',return_value='b'*40), \
                 patch.object(site,'pin_worktree'),patch.object(site,'make_spec',side_effect=AssertionError('staging')) as staged:
                with self.assertRaisesRegex(ValueError,'train-task-id'):
                    site.start('restore','unclaimed',train_task_id=8,**args)
                self.assertFalse((root/'unclaimed').exists())
                staged.assert_not_called()
                with self.assertRaisesRegex(AssertionError,'staging'):
                    site.start('restore','ordinary',**args)
                wrapper.write_text("import argparse\np=argparse.ArgumentParser()\np.add_argument('--train-task-id')\np.parse_args()\n")
                with self.assertRaisesRegex(AssertionError,'staging'):
                    site.start('restore','supported',train_task_id=8,**args)

    def test_shuffled_cycles_retries_and_wal_replay_only_selected_global_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'queue.json'
            opts=dict(state_count=500,train_task_id=8,max_env_steps=100000,
                      checkpoint_path=path,wal_compact_interval_seconds=3600)
            q=InitialStateScheduler(**opts)
            control=InitialStateScheduler(state_count=50,max_env_steps=100000)
            seen=[]
            for n in range(62):
                lease=q.acquire(str(n%3)); baseline=control.acquire(str(n%3))
                self.assertEqual((lease['initial_state_id']-400,lease['env_seed']),
                                 (baseline['initial_state_id'],baseline['env_seed']))
                seen.append(lease['initial_state_id'])
                for queue,item in ((q,lease),(control,baseline)):
                    queue.finish(item['token'],action_steps=1,reset_steps=10,success=True,
                                 task_id=8,task_initial_state_id=lease['initial_state_id']-400,task_suite='libero_10')
            self.assertEqual(sorted(seen[:50]),list(range(400,450)))
            self.assertEqual(len(set(seen[50:])),12)
            in_flight=q.acquire('external')
            self.assertTrue(Path(str(path)+'.wal').is_file())
            replay=InitialStateScheduler(**opts)
            self.assertEqual(replay.status()['recovery_required_tokens'],[in_flight['token']])
            self.assertEqual(replay.status()['known_action_steps'],62)
            self.assertEqual(replay.status()['completed_initial_state_ids'],list(range(400,450)))
            with self.assertRaises(CheckpointMismatchError):
                InitialStateScheduler(**dict(opts,train_task_id=7))
            journal=replay.snapshot()
            for mutate in ('permutation','allocations','terminal'):
                edited=copy.deepcopy(journal)
                if mutate=='permutation':edited['permutation'][0]=0
                elif mutate=='allocations':edited['allocations'][0]['initial_state_id']=0
                else:next(iter(edited['terminal'].values()))['metadata']['task_id']=7
                with self.subTest(mutate=mutate),self.assertRaises(CheckpointMismatchError):
                    InitialStateScheduler.from_snapshot(edited)

            # A corrupted durable terminal record must also fail before it is accepted from WAL.
            wal=Path(str(path)+'.wal')
            q.finish(in_flight['token'],action_steps=1,reset_steps=10,success=True,
                     task_suite='libero_10',task_id=8,task_initial_state_id=in_flight['initial_state_id']-400)
            lines=[json.loads(line) for line in wal.read_text().splitlines()]
            next(rec for rec in lines if rec['op']=='finalize')['result']['initial_state_id']=1
            wal.write_text(''.join(json.dumps(rec)+'\n' for rec in lines))
            with self.assertRaises(CheckpointMismatchError):InitialStateScheduler(**opts)

    def test_real_collection_keeps_full_pool_and_proves_scope_at_completion(self):
        suite=FakeLibero10Suite(); first=FakeLibero10Env(0,suite);set_real_training_action_horizon(first,520)
        scenes=SpatialTrainingEnvs(first,suite,lambda t:FakeLibero10Env(t,suite),[520]*10)
        cfg=PipelineBudgetConfig.from_json(launch.effective_pipeline(True,all_spatial_tasks=True,benchmark='libero_10',
                                                real_env_step_budget=60,train_task_id=8))
        with patch.dict(os.environ,{},clear=True):
            owner=RealCollectionCoordinator(cfg)
            for n in range(3):
                lease=owner.acquire_real('actor',scenes.pool);_,info=scenes.reset(lease['initial_state'])
                self.assertEqual(info['task_id'],8)
                payload=dict(episode_id=str(n),metadata=dict(info,action_steps=10,success=True,termination_reason='success'))
                wrong=copy.deepcopy(payload);wrong['metadata']['task_id']=7
                with self.assertRaises(ValueError):owner.finish_real_episode(lease['token'],wrong)
                owner.finish_real_episode(lease['token'],payload)
            snapshot=owner.initial_state_checkpoint()
            self.assertEqual(snapshot['pool'],scenes.pool)
            self.assertEqual(snapshot['pool']['count'],500)
            self.assertEqual(snapshot['scheduler']['config']['train_task_id'],8)
            budget=collection_budget(owner.pipeline_status())
            details=dict(model_free=True,stop_reason='real_budget_exhausted',budget_status=budget)
            state=dict(model_free=True,all_spatial_tasks=True,benchmark='libero_10',train_task_id=8,pipeline_config=cfg.to_dict())
            result=validate_automatic_completion(details,state)
            self.assertEqual(result['train_task_scope']['completed_episodes'],3)
            self.assertEqual((result['train_task_scope']['action_steps'],result['train_task_scope']['settling_steps']),(30,30))
            invalid=copy.deepcopy(details)
            invalid['budget_status']['train_task_scope']['completed_state_counts']['0']=1
            with self.assertRaises(RuntimeError):validate_automatic_completion(invalid,state)
            from model_free_completion import audit_checkpoint_training_task
            state['automatic_completion']=result
            self.assertEqual(audit_checkpoint_training_task(snapshot,state),result['train_task_scope'])
            tampered=copy.deepcopy(snapshot);tampered['pool']['task_pools'].pop('9')
            with self.assertRaises(ValueError):audit_checkpoint_training_task(tampered,state)
            tampered=copy.deepcopy(snapshot)
            next(iter(tampered['scheduler']['terminal'].values()))['metadata']['task_id']=0
            with self.assertRaises(CheckpointMismatchError):audit_checkpoint_training_task(tampered,state)

    def test_cli_manifest_training_environment_and_full_frozen_eval_scope(self):
        import queue_entry
        parser=argparse.ArgumentParser();launch.add_rollout_arguments(parser)
        self.assertEqual(parser.parse_args(['--train-task-id','0']).train_task_id,0)
        for task,all_tasks,suite in ((True,True,'libero_10'),(10,True,'libero_10'),
                                     (8,False,'libero_10'),(8,True,'libero_spatial')):
            with self.subTest(task=task,all_tasks=all_tasks,suite=suite),self.assertRaises((ValueError,RuntimeError)):
                launch.rollout_options(True,all_spatial_tasks=all_tasks,benchmark=suite,train_task_id=task)
        self.assertNotIn('train_task_id',launch.effective_pipeline(True,all_spatial_tasks=True,benchmark='libero_10'))
        with patch.dict(os.environ,{'ACCERL_TRAIN_TASK_ID':'8'}):
            # A submitter's stale environment must not silently select the next run's training task.
            self.assertNotIn('train_task_id',launch.effective_pipeline(True,all_spatial_tasks=True,benchmark='libero_10'))
        opts=dict(model_free=True,num_eval_workers=0,all_spatial_tasks=True,benchmark='libero_10',train_task_id=8)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'mps.json').write_bytes(b'{}')
            with patch.object(site,'PARENT',root),patch.object(site,'revision',return_value='a'*40), \
                 patch.object(site,'PROFILES',{'restore':{'mps_receipt':site.digest(b'{}')}}):
                record=site.make_spec('restore','selected',root,root,checkout=WEAVER_RUN.parent,**opts)
            self.assertEqual((record['train_task_id'],record['pipeline']['train_task_id']),(8,8))
            self.assertIn('--train-task-id',record['job']['argv'])
            args=argparse.Namespace(source=ENGINE,root=root,**opts)
            kwargs=training.mode_kwargs(args)
            self.assertEqual(kwargs['train_task_id'],8)
            self.assertEqual(training.launch_environment(root,ENGINE,{},**kwargs)['ACCERL_TRAIN_TASK_ID'],'8')
            self.assertIn('--train-task-id',training.runner_command(args))
            cmd=training.runner_command(args)
            with patch.dict(os.environ,{'ACCERL_PIPELINE_CONFIG':'p','ACCERL_FINAL_CHECKPOINT':'w'},clear=True), \
                 patch.object(os,'chdir'),patch.object(os,'execve') as execute:
                launch.exec_managed_driver(cmd[cmd.index('--model-free'):])
            _,native,env=execute.call_args.args
            self.assertNotIn('--train-task-id',native)
            self.assertEqual(env['ACCERL_TRAIN_TASK_ID'],'8')
            from model_free_mode import pipeline_configuration
            with patch.dict(os.environ,env,clear=True):
                loaded=pipeline_configuration(argparse.Namespace(model_free=True,pipeline_config=record['pipeline'],
                                                                benchmark='libero_10'))
                self.assertEqual(loaded.train_task_id,8)
            args.git_commit='a'*40;args.evaluation_modes='greedy,stochastic';args.evaluation_seed=20261026
            args.evaluation_repeats=1;args.baseline_checkpoint=None;args.final_checkpoint=None
            argv=queue_entry.evaluation_command(args,7200)
            self.assertIn('--all-spatial-tasks',argv)
            self.assertNotIn('--train-task-id',argv)
