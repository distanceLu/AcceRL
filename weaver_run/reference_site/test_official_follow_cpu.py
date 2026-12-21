"""Long paired continuations are distinct from disposable single-cycle profiles."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_official_checkpoint_eval as ev
from weaver_run.reference_site import rlinf_spatial10_queue as queue
from weaver_run.reference_site.rlinf_compact import terminal


class Follow(unittest.TestCase):
    def test_two_cycle_lag_chain(self):
        p=self.prior(7)
        p['mode']=r.MODE
        p['root']=self.root/'261217_official_s7'
        r.directory(p['root'],7).mkdir(parents=True)
        for name in r.control.LAG:
            self.assertTrue(terminal.applies(name))
            self.assertEqual(r.control.MODES[name],('compact','full_shard'))
            self.assertEqual(r.control.SEEDED[name],'fixed4')
            spec=r.plan(p['root'].name,9,p,mode=name,training_seed=401)
            self.assertEqual(r.checks(spec)['interval'],9)
            self.assertTrue(spec['save_endpoint_only'])
            self.assertTrue(queue.accepts_checkpoint('official-spatial-checkpoint',name))
            with self.assertRaises(ValueError):r.plan(p['root'].name,8,p,mode=name,training_seed=401)
        self.assertFalse(queue.accepts_checkpoint('official-spatial-checkpoint',r.control.MPS100))

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.parent=self.root/'baseline'
        self.mode='spatial10-follow-compact'

    def prior(self,start=9,kind='compact',seed=401):
        path=r.directory(self.parent,start)
        path.mkdir(exist_ok=True,parents=True)
        stage='seed' if start==9 else 'follow'
        return dict(root=self.parent,job_id='a',git_commit='a'*40,needs_recheck=False,
                    target_step=start,source_step=start-2,mode=f'spatial10-{stage}-{kind}',
                    report=dict(training_seed=seed,matched=dict(diagnostics_ok=True)))

    def test_follow_requires_seed_and_arm(self):
        for start in [9,11,13]:
            x=self.prior(start)
            plan=r.plan('baseline',start+2,x,mode=self.mode,training_seed=401)
            self.assertEqual(r.checks(plan)['interval'],start+2)
            self.assertIn(f'runner.save_interval={start+2}',r.arguments(self.root,'model',plan))
            self.assertEqual(plan['env_seed'],401)
            for other in (self.prior(start,'dense'),self.prior(start,seed=503),
                          dict(x,mode='spatial10-seed-terminal'),dict(x,report={})):
                with self.assertRaises(ValueError):
                    r.plan('baseline',start+2,other,mode=self.mode,training_seed=401)
        with self.assertRaises(ValueError):r.plan('baseline',10,self.prior(),mode=self.mode,training_seed=401)

    def test_combined_continuation_cannot_silently_drop_terminal(self):
        for kind,variant in [('terminal4','compact'),('terminal4-dense','dense')]:
            first='spatial10-seed-'+kind
            follow='spatial10-follow-'+kind
            for name in (first,follow):
                self.assertTrue(terminal.applies(name))
                self.assertEqual(r.control.MODES[name],(variant,'full_shard'))
                self.assertEqual(r.control.SEEDED[name],'fixed4')
                self.assertNotIn(name,r.control.PROFILE)
            self.assertTrue(r.control.can_follow(first))
            self.assertTrue(r.control.can_follow(follow))
            for start in (9,11,13):
                parent=self.prior(start,kind)
                plan=r.plan('baseline',start+2,parent,mode=follow,training_seed=401)
                self.assertEqual(r.checks(plan)['interval'],start+2)
                self.assertFalse(plan.get('transient_checkpoint',False))
                with self.assertRaises(ValueError):
                    r.plan('baseline',start+2,self.prior(start,variant),mode=follow,training_seed=401)
                self.assertTrue(queue.accepts_checkpoint(follow,parent['mode']))
                self.assertFalse(queue.accepts_checkpoint(follow,self.prior(start,variant)['mode']))

    def test_transient_sources_blocked_at_queue(self):
        self.assertEqual(queue.PROFILE,'rlinf_spatial10')
        for name in r.control.PROFILE:
            self.assertFalse(queue.accepts_checkpoint('official-spatial-checkpoint',name))
            self.assertFalse(r.control.can_follow(name))
        for name in ['spatial10-follow-compact','spatial10-follow-dense','spatial10-seed-window4']:
            self.assertFalse(terminal.applies(name))
        self.assertTrue(terminal.applies('spatial10-profile-terminal4'))
        self.assertTrue(queue.accepts_checkpoint('official-spatial-checkpoint','spatial10-follow-terminal4'))
        self.assertFalse(queue.accepts_checkpoint('spatial10-follow-terminal4','official-spatial-resume'))

    def test_profile_mount_is_separate(self):
        mode='spatial10-profile-window2'
        p=r.plan('baseline',8,self.prior(7),mode=mode,training_seed=401)
        self.assertTrue(p['transient_checkpoint'])
        self.assertEqual(r.checks(p)['interval'],1)
        with self.assertRaises(ValueError):r.plan('baseline',9,self.prior(7),mode=mode,training_seed=401)
        w=self.root/'train1'
        w.mkdir()
        original=['bwrap','py','-Bu']
        with TemporaryDirectory(prefix='.profile-',dir=self.root)as tmp:
            bound=r.profile_mount(original,w,Path(tmp))
            self.assertEqual(bound[:3],['bwrap','--bind',tmp])
            self.assertEqual(Path(bound[3]),r.directory(self.root,8).parent)
            self.assertEqual(bound[-2:],original[-2:])
        with self.assertRaises(ValueError):r.profile_mount(original,w,self.root)
        self.assertEqual(original,r.profile_mount(original,w,None))

    def test_no_eval_on_unsaved_round(self):
        x=self.prior(11)
        x['report']['per_step']=[dict(step=10,checkpoint=None),dict(step=11,checkpoint={'id':11})]
        with self.assertRaises(ValueError):ev.saved_step(x,10)
        self.assertEqual(ev.saved_step(x,11),dict(id=11))
