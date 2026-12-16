"""Synthetic CPU checks for the bounded native GRPO job. No live queue or GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_official_eval as ev
from weaver_run.reference_site import rlinf_task0_run as host
from weaver_run.reference_site.test_official_train_cpu import config

t = r.t


class ResumeChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.label = 'synthetic316'
        self.src = self.base/'experiments'/self.label
        self.work = self.base/'new'/'train1'
        self.work.mkdir(parents=True)
        self.model = ev.model_dir(t.SFT)
        self.parent = r.directory(self.src,1)
        self.parent.mkdir(parents=True)
        self.source = dict(root=self.src, target_step=1, job_id='one', git_commit='a'*40, needs_recheck=False)
        self.p = r.plan(self.label,6,self.source)
        self.cfg = config(self.work,self.model)
        self.shape = t.recipe(self.cfg,self.work,self.model)

    def test_cold_start_and_resume_settings(self):
        cold = r.plan(r.COLD,5)
        self.assertEqual((cold['env_seed'],cold['source_step'],cold['resume_dir']), (0,0,None))
        self.assertFalse(cold['environment_rng_restored'])
        for p in (cold,self.p):
            args = r.arguments(self.work,self.model,p)
            flags = dict(z.split('=',1) for z in args)
            self.assertEqual(len(args),len(flags))
            self.assertEqual(flags['runner.max_steps'],str(p['target_step']))
            self.assertEqual(flags['runner.save_interval'],'1')
            self.assertEqual(flags.get('runner.resume_dir'),p['resume_dir'])
            self.assertEqual(int(flags.get('env.train.seed','0')), p['source_step']*4)
            self.assertNotIn('runner.ckpt_path',flags)
            self.assertNotIn('actor.seed',flags)
            self.assertNotIn('env.train.rollout_epoch',flags)
        self.assertEqual(self.p['resume_dir'],str(self.parent))
        self.assertEqual(self.p['env_seed'],4)
        self.assertEqual(t.overrides(self.work,self.model)[1], 'runner.max_steps=1')

    def test_limits_and_parent_isolation(self):
        for n in (1,0,-1,8,1001,True,3.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                r.plan(self.label,n,self.source)
        for label,record in ((r.COLD,self.source),('another',self.source),('missing',None)):
            with self.assertRaises(ValueError):
                r.plan(label,6,record)
        with self.assertRaises(ValueError):
            r.plan(r.COLD,7)
        self.assertEqual(r.plan(self.label,7,self.source)['target_step'],7)
        self.assertEqual(r.plan(r.COLD,6)['target_step'],6)

    def test_actual_recipe_requires_dcp_seed_and_no_new_algorithm(self):
        cfg = self.cfg
        cfg.runner.update(max_steps=6,resume_dir=str(self.parent),save_interval=1)
        cfg.env.train['seed'] = 4
        self.assertEqual(t.recipe(cfg,self.work,self.model,**r.checks(self.p)),self.shape)
        with self.assertRaises(ValueError):
            t.recipe(cfg,self.work,self.model)
        for section, field, wrong in ((cfg.runner,'resume_dir',None),(cfg.env.train,'seed',0),
                                      (cfg.actor,'seed',1238),(cfg.runner,'max_steps',5),
                                      (cfg.runner,'save_interval',25),(cfg.actor,'global_batch_size',2048)):
            with self.subTest(field=field), patch.dict(section,{field:wrong}), self.assertRaises(ValueError):
                t.recipe(cfg,self.work,self.model,**r.checks(self.p))

    def test_no_zero_based_restart_or_missing_or_duplicate_tb_rows(self):
        raw = {'time/step':7000., 'time/sync_weights':12., 'time/generate_rollouts':3000.,
               'time/actor_training':3900., 'env/episode_len':512., 'env/num_trajectories':1024.,
               'env/success_once':0.5, 'rollout/loss_mask_fraction':0.25,
               'rollout/group_filter_keep_fraction':0.75, 'train/actor/grad_norm':1.25,
               'train/actor/lr':2e-5, 'train/actor/approx_kl':0.01, 'train/actor/clip_fraction':0.15}
        events = {k:[(i,v) for i in range(1,6)] for k,v in raw.items()}
        rows = r.per_step_metrics(events,self.shape,1,6)
        self.assertEqual(list(rows),[2,3,4,5,6])
        self.assertEqual(rows[6]['kept_groups'],96)
        for tag,x in [('time/step',[(i,1.) for i in range(5)]),('env/episode_len',[(1,512.)]),
                      ('train/actor/lr',events['train/actor/lr']*2)]:
            with self.subTest(tag=tag),self.assertRaises(ValueError):
                r.per_step_metrics({**events,tag:x},self.shape,1,6)

    def test_each_outer_step_adds_four_optimizer_steps(self):
        for step in (1,2,4,5,6):
            data=dict(tensor_count=37,optimizer_step_histogram={str(4*step):37})
            r.check_updates(data,step,full=False)
            with self.assertRaises(ValueError):
                r.check_updates(data,step+1,full=False)
            r.check_updates(dict(data,changed_tensors=1,sha256='a'*64),step,full=True)
            with self.assertRaises(ValueError):
                r.check_updates(dict(data,changed_tensors=0,sha256='a'*64),step,full=True)

    def write_source(self):
        common=dict(git_commit='a'*40, rlinf_git_commit=ev.COMMIT, mode=t.MODE)
        job_id=dict(job_id='one')
        identity=dict(label=self.label, output=str(self.src))
        sid='weaver-rlinf-sp10-'+self.label
        release=dict(repo=ev.MODELS[t.SFT][0],revision=ev.MODELS[t.SFT][1])
        admission=dict(mode=t.MODE,rlinf_git_commit=ev.COMMIT,valid=True,cuda_initialized=False,
                       recipe=self.shape,release=release)
        files={
            'experiment.json':dict(**common,**identity,job=dict(submission_id=sid),
                                   profile='rlinf_spatial10',admission=admission),
            'submission.json':dict(**common,**identity,**job_id,submission_id=sid),
            'gpu_binding.json':dict(devices=[f'{i}, {u}'for i,u in enumerate(host.GPU_UUIDS)]),
            'official_results.json':dict(**common,**job_id,complete=True,state='completed',phase='done',
                   train_started_ns=10,train_finished_ns=12,finished_ns=20,release=release,recipe=self.shape,
                   checkpoint=dict(full_weights=str(self.parent/'actor/model_state_dict/full_weights.pt')))}
        for f,v in files.items():
            (self.src/f).write_text(json.dumps(v))
        return files

    def test_source_identity(self):
        with patch.object(ev,'HOME',self.base):
            files=self.write_source()
            src=r.source_record(ev,self.label)
            self.assertEqual(src['target_step'],1)
            self.assertFalse(src['needs_recheck'])
            for name,field,value in [('submission.json','job_id','bad'),('experiment.json','git_commit','e'*40),
                                     ('official_results.json','state','running'),('gpu_binding.json','devices',[])]:
                with self.subTest(name=name):
                    (self.src/name).write_text(json.dumps(dict(files[name],**{field:value})))
                    with self.assertRaises(ValueError):
                        r.source_record(ev,self.label,allow_evidence_retry=True)
                    (self.src/name).write_text(json.dumps(files[name]))
            with self.assertRaises(ValueError):
                r.source_record(ev,'../bad')

    def test_only_completed_training_can_retry_evidence(self):
        with patch.object(ev,'HOME',self.base):
            report=self.write_source()['official_results.json']
            report.update(state='failed',phase='evidence',complete=False)
            report.pop('checkpoint')
            path=self.src/'official_results.json'
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                r.source_record(ev,self.label)
            self.assertTrue(r.source_record(ev,self.label,allow_evidence_retry=True)['needs_recheck'])
            report.update(phase='training')
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                r.source_record(ev,self.label,allow_evidence_retry=True)

    def test_source_checkpoint_must_match(self):
        obj=dict(full_weights='full_weights.pt',size=8,tensor_count=2,dcp_shards={'s':4},
                 optimizer_step_histogram={'4':2},metadata_sha256='b'*64)
        record=dict(report=dict(checkpoint=obj),needs_recheck=False)
        r.audit_parent(dict(parent_checkpoint=obj),record)
        for changes in (dict(size=10),dict(metadata_sha256='c'*64),dict(optimizer_step_histogram={'1':2})):
            with self.assertRaises(ValueError):
                r.audit_parent(dict(parent_checkpoint=dict(obj,**changes)),record)


if __name__=='__main__':
    unittest.main()
