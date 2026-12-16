"""No production jobs, trainer imports, CUDA, or Ray."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from weaver_run.reference_site import rlinf_official_train as t, rlinf_official_eval as ev


class Config(dict):
    __getattr__ = dict.__getitem__


def config(work, model):
    return Config(
        runner=Config(task_type='embodied', only_eval=False, max_steps=1, max_epochs=1000, resume_dir=None,
                      ckpt_path=None, val_check_interval=-1, save_interval=25,
                      logger=Config(log_path=str(work/'results'), experiment_name=t.NAME, logger_backends=['tensorboard'])),
        cluster=Config(num_nodes=1, component_placement={'actor,env,rollout':'all'}),
        rollout=Config(pipeline_stage_num=1, enable_offload=True, model=Config(model_path=str(model)),
                       sampling_params=Config(do_sample=True, temperature_train=1.6, top_k=-1, top_p=1.0)),
        env=Config(train=Config(task_suite_name='libero_spatial', seed=0, use_fixed_reset_state_ids=True,
                                is_eval=False, specific_reset_id=None, auto_reset=False, ignore_terminations=False,
                                reset_gripper_open=False, total_num_envs=64, rollout_epoch=16,
                                max_episode_steps=512, max_steps_per_rollout_epoch=512, group_size=8,
                                reward_coef=5, video_cfg=Config(save_video=False)),
                   eval=Config(video_cfg=Config(save_video=False))),
        actor=Config(enable_offload=True, training_backend='fsdp', seed=1234, global_batch_size=16384,
                     micro_batch_size=32, optim=Config(lr=2e-5, critic_warmup_steps=0),
                     fsdp_config=Config(strategy='fsdp', sharding_strategy='full_shard', gradient_checkpointing=True),
                     model=Config(model_type='openvla_oft', implement_version='rlinf', is_lora=False,
                                  add_value_head=False, use_proprio=False, num_images_in_input=1, max_prompt_length=128,
                                  unnorm_key='libero_spatial_no_noops', precision='bf16', num_action_chunks=8,
                                  action_dim=7, model_path=str(model))),
        algorithm=Config(adv_type='grpo', loss_type='actor', group_size=8, filter_rewards=True,
                         log_group_success_metrics=True, reward_type='action_level', logprob_type='token_level',
                         reward_coef=5, rewards_lower_bound=0.5, rewards_upper_bound=4.5,
                         clip_ratio_low=0.2, clip_ratio_high=0.28))


class OfficialTraining(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work = Path(d.name)
        self.model = ev.model_dir(t.SFT)
        self.cfg = config(self.work, self.model)
        self.plan = t.recipe(self.cfg, self.work, self.model)

    def test_budget_from_untouched_shape(self):
        self.assertEqual((self.plan['trajectories'], self.plan['groups'], self.plan['nominal_actions'],
                          self.plan['optimizer_steps']), (1024, 128, 524288, 4))
        options = dict(s.split('=',1) for s in t.overrides(self.work, self.model))
        self.assertEqual(options['runner.max_steps'], '1')
        self.assertEqual(options['actor.model.model_path'], str(self.model))
        self.assertEqual(set(options), {'runner.max_steps', 'actor.model.model_path', 'runner.logger.log_path',
                                      'runner.logger.experiment_name', 'env.train.video_cfg.save_video',
                                      'env.eval.video_cfg.save_video', '+algorithm.log_group_success_metrics'})

    def test_no_local_recipe_drift(self):
        for path, value in [('actor.micro_batch_size',8), ('actor.model.is_lora',True), ('runner.max_steps',2),
                            ('runner.resume_dir','old'), ('actor.enable_offload',False), ('env.train.rollout_epoch',1),
                            ('env.train.num_steps_wait',10), ('env.train.task_id_filter',[5,7,8]),
                            ('env.train.reset_gripper_open',True), ('algorithm.update_epoch',2),
                            ('rollout.model.model_path','grpo'), ('algorithm.filter_rewards',False)]:
            cfg = config(self.work, self.model)
            field = cfg
            for name in path.split('.')[:-1]:
                field = field[name]
            field[path.split('.')[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                t.recipe(cfg, self.work, self.model)

    def test_exact_first_step_and_training_evidence(self):
        raw = {'time/step':7000., 'time/sync_weights':12., 'time/generate_rollouts':3000.,
               'time/actor_training':3900., 'env/episode_len':512., 'env/num_trajectories':1024.,
               'env/success_once':0.5, 'rollout/loss_mask_fraction':0.25,
               'rollout/group_filter_keep_fraction':0.75, 'train/actor/grad_norm':1.25,
               'train/actor/lr':2e-5, 'train/actor/approx_kl':0.01, 'train/actor/clip_fraction':0.15}
        events = {k:[(0,v)] for k,v in raw.items()}
        out = t.metrics(events, self.plan)
        self.assertEqual(out['kept_groups'], 96)
        self.assertEqual(out['post_filter_actions'], 131072)
        for k,rows in [('time/step',[]), ('time/step',[(1,99.)]), ('time/step',[(0,99.),(0,99.)]),
                       ('env/num_trajectories',[(0,32.)]), ('train/actor/grad_norm',[(0,float('nan'))]),
                       ('rollout/group_filter_keep_fraction',[(0,0.)]), ('rollout/loss_mask_fraction',[(0,0.)])]:
            with self.subTest(tag=k), self.assertRaises(ValueError):
                t.metrics({**events,k:rows}, self.plan)

    def test_no_inherited_project_hooks(self):
        host = Mock(VENV=Path('venv'))
        host.environment.return_value = dict(PYTHONPATH='old', RLINF_SPATIAL_MODEL_DIR='old', ROBOT_PLATFORM='LIBERO')
        host.namespace_argv.return_value = ['wrapper']
        prefix, env = t.namespace(self.work, False, ev, host)
        self.assertNotIn('RLINF_SPATIAL_MODEL_DIR', env)
        self.assertEqual(env['PYTHONPATH'].split(os.pathsep), [str(ev.SOURCE),str(ev.DIST)])
        self.assertEqual(prefix[0], 'wrapper')
        host.namespace_argv.assert_called_once_with(self.work, enable_gpu=False)

    def test_reject_missing_optimizer_update_or_unchanged_weights(self):
        out = dict(recipe=self.plan, checkpoint=dict(tensor_count=7, changed_tensors=1,
                                                      optimizer_step_histogram={'4':7}))
        t.validate_result(out, self.plan)
        for changes in (dict(optimizer_step_histogram={'3':1,'4':6}),dict(changed_tensors=0),
                        dict(optimizer_step_histogram={'4':6})):
            with self.assertRaises(ValueError):
                t.validate_result(dict(out,checkpoint=dict(out['checkpoint'],**changes)), self.plan)

    def test_dcp_extents_and_step_counters(self):
        for n in range(4):
            (self.work/f'__{n}_0.distcp').write_bytes(b'4')
        key = SimpleNamespace(fqn='fsdp_checkpoint.optimizers.state.embed.weight.step')
        part = SimpleNamespace(relative_path='__0_0.distcp', offset=0, length=1)
        storage = Mock()
        storage.items.return_value = [(key,part)]
        md = SimpleNamespace(storage_data=storage)
        fake_torch = SimpleNamespace(load=lambda f,**kw:float(f.read()))
        with patch.dict(sys.modules,torch=fake_torch):
            result = t.optimizer_steps(self.work, md, {'embed.weight'})
            self.assertEqual(result['optimizer_step_histogram'],{'4':1})
            with self.assertRaises(ValueError):
                t.optimizer_steps(self.work, md, {'embed.weight','missing'})
            part.length=2
            with self.assertRaises(ValueError):
                t.optimizer_steps(self.work, md, {'embed.weight'})
            part.length=1
            (self.work/'__1_0.distcp').unlink()
            with self.assertRaises(ValueError):
                t.optimizer_steps(self.work, md, {'embed.weight'})

    def test_lease_requires_actual_live_birth_and_command(self):
        from weaver_run.reference_site import green_probe_queue as gp
        from weaver_run.reference_site.dispatcher import worker
        root=self.work/'experiments/run'
        root.mkdir(parents=True)
        commit='e'*40
        repo = self.work/'library/rlinf-spatial10-code'/commit
        job=dict(name='test',submission_id='weaver-rlinf-sp10-run', manual=False, cwd=str(repo),
                 argv=['python','-I','-B',str(t.FILE),'--mode',t.MODE,'--output',str(root)],timeout_seconds=14400)
        spec=dict(label='run',output=str(root),job=job,mode=t.MODE,profile='rlinf_spatial10',
                  git_commit=commit,rlinf_git_commit=ev.COMMIT)
        (root/'experiment.json').write_text(json.dumps(spec))
        dbpath=self.work/'lease.sqlite'
        identity=dict(pid=100, uid=5, birth_ticks=7)
        db=sqlite3.connect(dbpath)
        try:
            db.execute('create table jobs(id,state,launch_claim,identity_json,argv_json,name,submission_id,cwd,manual,timeout_seconds)')
            db.execute('insert into jobs values(?,?,?,?,?,?,?,?,?,?)',
                       ('one','running','claim',json.dumps(identity),json.dumps(job['argv']),'test',
                        job['submission_id'],str(repo),0,14400))
            db.commit()
        finally:
            db.close()
        with patch.object(gp,'DATABASE',dbpath), patch.object(ev,'HOME',self.work), patch.object(t,'REPO',repo), \
                patch.object(Path,'cwd',return_value=repo), patch.object(worker,'process_identity',return_value=identity) as pid, \
                patch.dict(os.environ,EXPERIMENT_QUEUE_JOB_ID='one', EXPERIMENT_QUEUE_MANUAL='0',
                           EXPERIMENT_QUEUE_TIMEOUT_SECONDS='14400', CUDA_VISIBLE_DEVICES=','.join(worker.GPU_UUIDS)):
            self.assertEqual(t.verify_lease(root,ev,worker)[1], 'one')
            pid.return_value=dict(identity,birth_ticks=9)
            with self.assertRaises(ValueError):
                t.verify_lease(root,ev,worker)
            os.environ['CUDA_VISIBLE_DEVICES']='0,1,2,3'
            with self.assertRaises(ValueError):
                t.verify_lease(root,ev,worker)


if __name__ == '__main__':
    unittest.main()
