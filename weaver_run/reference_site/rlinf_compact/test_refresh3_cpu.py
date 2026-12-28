"""One counterfactual: insert a single synchronized refresh before D11.
The control and treatment share all four other overlap decisions.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import os
import json

from . import lag_runner as run, lag_trace as trace, variants as v, joint_mps, horizon
from .test_lag_runner_cpu import scenario


class RefreshTests(TestCase):
    def test_schedule_and_versions(self):
        p=v.protocol(v.SPAN_REFRESH3)
        self.assertEqual(p,v.REFRESH3)
        steps=range(8,14)
        self.assertEqual([run._version(p,s) for s in steps],[7,7,8,10,10,11])
        self.assertEqual([trace._version(p,s) for s in steps],[7,7,8,10,10,11])
        self.assertEqual([s for s in steps if run.prefetched(p,s)],[9,10,12,13])
        self.assertEqual([s-1 for s in steps if run._transmit(p,s,13)],[7,8,10,11])
        self.assertEqual([run._version(run.PREFETCH,s)for s in steps],[7,7,8,9,10,11])
        self.assertEqual([run._version(run.FRESH,s)for s in steps],[7,8,9,10,11,12])

    def test_real_driver_and_reject_wrong_midpoint(self):
        for actor_first in (True,False):
            with TemporaryDirectory()as d, ThreadPoolExecutor(max_workers=12)as pool:
                root=Path(d).resolve()
                r=scenario(root,pool,v.REFRESH3,actor_first=actor_first,end=13,series=True)
                r.run()
                self.assertEqual(r.received,[[i]*4 for i in (7,7,8,10,10,11)])
                self.assertEqual(r.syncs,[7,8,10,11])
                self.assertEqual(r.saves,[9,11,13])
                report=run.evidence(root,v.REFRESH3,series_end=13)
                self.assertTrue(report['valid'],report)
                self.assertEqual([w['all_peers_overlap_s']>0 for w in report['windows']],
                                 [True,True,False,True,True])
                a,b=report['cycles'][2:4]
                self.assertLessEqual(a['end_ns'], b['sync_start_ns'])
                self.assertLessEqual(b['sync_end_ns'], b['dispatch_ns'])
                path=root/'lag_runner.json'
                data=json.loads(path.read_bytes())
                for field,bad in [('version',9),('transmitted',False),
                         ('sync_start_ns',a['train_ns']),('dispatch_ns',a['train_ns'])]:
                    broken=json.loads(json.dumps(data))
                    broken['cycles'][3][field]=bad
                    path.write_text(json.dumps(broken))
                    self.assertFalse(run.evidence(root,v.REFRESH3,series_end=13)['valid'],field)
                path.write_text(json.dumps(data))
                self.assertFalse(run.evidence(root,run.PREFETCH,series_end=13)['valid'])

    def test_mps_crossings(self):
        expected=[9,10,12,13]
        self.assertEqual(joint_mps._windows(13,True),expected)
        self.assertEqual(joint_mps._windows(13,False),[9,10,11,12,13])
        self.assertEqual(joint_mps._windows(11,True),[9,10])
        proof={}
        for i in expected:
            for phase in ('early','late'):
                proof[joint_mps._prefix(i)+phase]=dict(start_ns=2*i,end_ns=2*i+1,workers=[0])
        with patch.object(joint_mps,'_verify_window') as check:
            joint_mps._verify(Path('.'),proof,13,refresh=True)
            self.assertEqual([p.args[1]for p in check.call_args_list],expected)
            for bad in (dict(proof, **{'d11-early':{}}),{k:p for k,p in proof.items()if k!='d10-late'}):
                with self.assertRaises(ValueError):joint_mps._verify(Path('.'),bad,13,refresh=True)

    @skipUnless(os.getenv('WEAVER_SPAN_REPLAY')=='1','site replay')
    def test_horizon_restarts_without_old_progress(self):
        from .test_horizon_replay_cpu import simulate
        with TemporaryDirectory() as d:
            w=Path(d).resolve()
            log=simulate(w,False,refresh=True)
            def reader(p):
                if p.parent==w/'timeline':return log[p.name]
                return [json.loads(line)for line in p.read_bytes().splitlines()]
            def verify():return horizon.evidence(w/'timeline',reader,False,refresh=True)
            report=verify()
            self.assertEqual([v['data_step']for v in report['windows']],[9,10,12,13])
            self.assertIsNone(report['windows'][2]['history'])
            self.assertFalse((w/'timeline/window_11').exists())
            self.assertEqual([v['limited']for v in report['mid_drain']],[0]*4)
            self.assertTrue(all(v['actor_lane']['bound']==78 and 'publish'not in v
                  for v in log['actor0.jsonl']if v['step']==10))
            change=log['infer1.jsonl'][3072]
            self.assertEqual(change['step'],11)
            self.assertNotIn('gate',change)
            change['gate']={'bound':78}
            with self.assertRaisesRegex(ValueError,'short timeline'):verify()
            del change['gate']
            next(v for v in log['actor0.jsonl']if v['step']==10)['publish']={}
            with self.assertRaisesRegex(ValueError,'orphan publication'):verify()
