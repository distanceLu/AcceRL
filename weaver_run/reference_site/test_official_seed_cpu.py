"""Matched training chemistry, isolation and controlled routing."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_spatial10_queue as queue
from weaver_run.reference_site.rlinf_task0_run import RLINF_COMMIT
from weaver_run.reference_site.test_rlinf_spatial10_cpu import FakeCli
from weaver_run.reference_site.test_official_train_cpu import config
from weaver_run.reference_site.rlinf_compact import matched,terminal


class MatchedSeed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.label = "source7"
        self.path = self.root/"experiments"/self.label
        r.directory(self.path,7).mkdir(parents=True)
        self.parent = dict(root=self.path, target_step=7, job_id='one',
                           git_commit='a'*40, needs_recheck=False)
        (self.path/"experiment.json").write_text(json.dumps(dict(
            label=self.label,mode=r.MODE,rlinf_git_commit=RLINF_COMMIT)))

    def test_same_budget_and_seed(self):
        modes = ["spatial10-seed-dense","spatial10-seed-compact","spatial10-seed-window2",
                 "spatial10-seed-window4","spatial10-seed-adaptive",*sorted(terminal.MODES-set(r.control.LAG))]
        self.assertEqual(set(modes)|set(r.control.PROFILE)|set(r.control.FOLLOW)|set(r.control.LAG),set(r.control.SEEDED))
        args=[]
        for m in modes:
            p=r.plan(self.label,9,self.parent,mode=m,training_seed=401)
            self.assertEqual(p['training_seed'],401)
            self.assertEqual(p['env_seed'],401)
            checked=r.checks(p)
            self.assertEqual(checked['actor_seed'],401)
            self.assertEqual(checked['sharding'],'full_shard')
            args.append(r.arguments(self.root,'model',p))
        self.assertTrue(all(a==args[0]for a in args))
        self.assertIn('actor.seed=401',args[0])
        self.assertIn('env.train.seed=401',args[0])
        self.assertIn('runner.max_steps=9',args[0])
        cfg=config(self.root,'model')
        cfg.runner.update(max_steps=9,resume_dir=str(r.directory(self.path,7)),save_interval=1)
        cfg.env.train.seed=401
        cfg.actor.seed=401
        r.t.recipe(cfg,self.root,'model',**checked)
        with self.assertRaises(ValueError):
            r.t.recipe(cfg,self.root,'model',**dict(checked,actor_seed=1234))

    def test_reject_unmatched(self):
        for value in (None, False, -2, 0, 1<<40, '401'):
            with self.assertRaises(ValueError):
                r.plan(self.label,9,self.parent,mode='spatial10-seed-dense',training_seed=value)
        with self.assertRaises(ValueError):
            r.plan(self.label,9,self.parent,training_seed=401)
        with self.assertRaises(ValueError):
            r.plan(self.label,9,self.parent,mode='spatial10-compact-series',training_seed=401)
        with self.assertRaises(ValueError):
            r.plan(self.label,10,self.parent,mode='spatial10-seed-compact',training_seed=401)

    def test_manifest_and_old_entrypoints(self):
        cli=FakeCli(self.root,commit='a'*40,active_ids=[])
        mode='spatial10-seed-dense'
        def start(label,seed):
            return queue.submit(cli,label,mode=mode,rlinf_commit=RLINF_COMMIT,
                                official_source=self.label,official_step=9,training_seed=seed)
        result=dict(valid=True,cuda_initialized=False,mode=mode,rlinf_git_commit=RLINF_COMMIT,
                    source_label=self.label,target_step=9,training_seed=401)
        with patch.object(cli,'cpu',return_value=json.dumps(result)):
            with self.assertRaises(ValueError):start('a',None)
            with self.assertRaises(ValueError):start('a',503)
            start('ok',401)
            self.assertEqual(cli.created[-1]['argv'][-2:],['--training-seed','401'])
            with self.assertRaises(ValueError):start('ok',503)
            ready=json.loads((cli.EXPERIMENTS/'ok'/'experiment.json').read_bytes())
            self.assertEqual(ready['settings']['training_seed'],401)
            self.assertEqual(len(cli.created),1)

    def test_matched_ownership_and_reject_source_drift(self):
        before=('return None if self.mode is TrajectoryMode.PIPELINE else "least_loaded"\n'
                'yield DEFAULT_KEY, shard\n'
                'return None if mode is TrajectoryMode.PIPELINE else "least_loaded"')
        delivery=matched.route('source',before)
        self.assertIn('yield f"matched_actor_{env_rank}", shard',delivery)
        self.assertNotIn('least_loaded',delivery)
        request=matched.route('actor','trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()')
        self.assertIn('key=f"matched_actor_{self._rank}"',request)
        for altered in (before*2,before.replace('DEFAULT_KEY','foo')):
            with self.assertRaises(ValueError):
                matched.route('source',altered)
        self.assertEqual(matched.route('env','pass'),'pass')

    def test_missing_trace_does_not_certify_any_pair(self):
        x=matched.evidence(self.root,[dict(step=8)],401,'observe')
        self.assertFalse(x['diagnostics_ok'])
        self.assertFalse(x['groups']['valid'])
        self.assertFalse(x['draws']['valid'])

    def test_camera_alignment_only_in_disposable_profile(self):
        name=r.control.variants.CALIBRATE
        root=self.root/'261217_official_s7'
        r.directory(root,7).mkdir(parents=True)
        parent=dict(self.parent,mode=r.MODE,root=root)
        p=r.plan(root.name,8,parent,mode=name,training_seed=401)
        self.assertTrue(p['transient_checkpoint'])
        self.assertFalse(queue.accepts_checkpoint('official-spatial-checkpoint',name))
        self.assertIn('+env.train.skip_intermediate_renders=true',r.arguments(self.root,'model',p))
        cfg=config(self.root,'model')
        cfg.runner.update(max_steps=8,resume_dir=str(r.directory(root,7)),save_interval=1)
        cfg.env.train.seed=cfg.actor.seed=401
        with self.assertRaises(ValueError):r.t.recipe(cfg,self.root,'model',**r.checks(p))
        cfg.env.train['skip_intermediate_renders']=True
        self.assertTrue(r.t.recipe(cfg,self.root,'model',**r.checks(p))['skip_intermediate_renders'])
        cfg.env.eval['skip_intermediate_renders']=True
        with self.assertRaises(ValueError):r.t.recipe(cfg,self.root,'model',**r.checks(p))
        with self.assertRaises(ValueError):r.plan(root.name,9,parent,mode=name,training_seed=401)

    def test_seeded_trajectory_gates(self):
        for name in r.control.SEEDED:
            for i in (1,2):
                self.assertEqual(r.control.valid_cycles(name,i),
                                 not (name in r.control.PROFILE and i!=1 or
                                      (name in r.control.FOLLOW or name in r.control.LAG) and i!=2))
            for i in (-1,0,3):
                self.assertFalse(r.control.valid_cycles(name,i))
        for name in ('spatial10-seed-dense','spatial10-seed-compact'):
            self.assertEqual(r.control.SEEDED[name],'observe')

    def test_repeat_admission_is_not_an_evaluation_source(self):
        name=r.control.variants.REPEAT
        root=self.root/'261217_official_s7'
        r.directory(root,7).mkdir(parents=True)
        parent=dict(self.parent,mode=r.MODE,root=root)
        p=r.plan(root.name,8,parent,mode=name,training_seed=503)
        self.assertTrue(p['transient_checkpoint'])
        self.assertFalse(queue.accepts_checkpoint('official-spatial-checkpoint',name))
        self.assertIn('+env.train.skip_intermediate_renders=true',r.arguments(self.root,'model',p))
        with self.assertRaises(ValueError):r.plan(root.name,9,parent,mode=name,training_seed=503)
        with self.assertRaises(ValueError):r.plan(self.label,8,self.parent,mode=name,training_seed=503)
        strict=r.control.variants.STRICT
        s=r.plan(root.name,8,parent,mode=strict,training_seed=503)
        self.assertEqual(dict(p,experiment=strict),s)
        self.assertFalse(queue.accepts_checkpoint('official-spatial-checkpoint',strict))
        self.assertEqual(r.arguments(self.root,'model',p),r.arguments(self.root,'model',s))
        with self.assertRaises(ValueError):r.plan(root.name,9,parent,mode=strict,training_seed=503)

if __name__=='__main__':unittest.main()
