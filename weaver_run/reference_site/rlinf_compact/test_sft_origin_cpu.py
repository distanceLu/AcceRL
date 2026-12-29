"""Cold SFT origin is explicit and never masquerades as a warm restart."""
from pathlib import Path
import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from .. import rlinf_official_resume as resume, rlinf_spatial10_queue as queue
from . import variants as v, lag_runner as runner, lag_trace as trace, interleave, matched
from .test_lag_runner_cpu import scenario
from .test_lag_trace_cpu import fixture


class SFTOrigin(TestCase):
    def test_fixed_probes_follow_the_original_serial_delay_clocks(self):
        for prefix,start,policy in (('sftdelay4',0,v.SFT_DELAY),('delay4',7,v.DELAY)):
            mode=f'spatial10-seed-{prefix}-live-balance-interleave-span-probe-sgo-export'
            self.assertIn(mode,queue.TIMEOUT_BY_MODE)
            self.assertIn(mode,v.FIXED_PROBES & v.SPAN)
            self.assertEqual(v.protocol(mode),policy)
            self.assertEqual(v.origin(v.protocol(mode)),start)
            self.assertNotIn(mode,v.MPS|v.SPAN_OBSERVED|set(v.GIPO))
            self.assertEqual([runner._version(v.protocol(mode),step) for step in range(start+1,start+7)],
                             [start,start,start+1,start+2,start+3,start+4])
            with TemporaryDirectory() as folder:
                work=Path(folder).resolve()
                steps=[dict(step=start+i) for i in (1,2)]
                # A missing probe must appear in the audit, never silently pass.
                report=matched.evidence(work,steps,401,'fixed4',mode)
                self.assertFalse(report['fixed_probe']['valid'])
                self.assertFalse(report['diagnostics_ok'])
                self.assertNotIn('gipo', report)
        self.assertEqual(v.FIXED_PROBES,{v.SPAN_SFT_PROBE,v.SPAN_PROBE})

    @skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires pinned RLinf source')
    def test_fixed_probes_mount_both_model_and_loss_with_no_gipo(self):
        from . import row_measure, seeded_rollout, live, probe_rollout, fixed_probe
        src=Path(os.environ['RLINF_UPSTREAM_ROOT']).resolve()
        for mode in v.FIXED_PROBES:
            with TemporaryDirectory() as folder:
                work=Path(folder).resolve()
                manifest=resume.control.prepare(work,src,mode,seed=401)
                args=matched.mount(['bwrap','python','-Bu'],work,src,mode)
                binds={args[i+2]:Path(args[i+1]) for i,x in enumerate(args) if x=='--ro-bind'}
                for rel,fn in ((row_measure.LOSS,row_measure.patch),
                               (seeded_rollout.MODEL,lambda raw:fixed_probe.patch(probe_rollout.patch(live.patch(raw))))):
                    payload=binds[str(src/rel)].read_bytes()
                    self.assertEqual(payload,fn((src/rel).read_bytes()))
                    self.assertEqual(manifest['patches'][rel],matched.sha(payload))
                self.assertNotIn('gipo.py',manifest['extension'])
                self.assertTrue({'fixed_probe.py','probe_rollout.py','probe_metrics.py','align.py',
                                 'row_measure.py'}.issubset(manifest['extension']))

    def test_serial_branches_use_public_weights_and_actual_counters(self):
        self.assertEqual(set(v.SFT_PAIR), {v.SPAN_SFT_FRESH, v.SPAN_SFT_DELAY, v.GIPO_SFT_DELAY, v.SPAN_SFT_PROBE})
        for mode in v.SFT_PAIR:
            self.assertIn(mode, v.LIVE & v.BALANCE & set(v.INTERLEAVE))
            self.assertNotIn(mode, v.MPS | v.END_FRAME | set(v.SHARE))
            self.assertEqual(queue.TIMEOUT_BY_MODE[mode], 36000)
            self.assertTrue(queue.accepts_checkpoint("official-spatial-checkpoint", mode))
            for step in (2,4,6):
                p = resume.plan(resume.COLD, step, mode=mode, training_seed=401)
                self.assertEqual((p['source_label'],p['source_step'],p['target_step']), ('public-sft',0,step))
                self.assertIsNone(p['resume_dir'])
                self.assertIsNone(p['source_job_id'])
                self.assertEqual(resume.save_points(p),set(range(2,step+1,2)))
                self.assertEqual(p['draw_step_offset'],7)
                self.assertTrue(p['evaluation_only'])
                self.assertEqual(resume.checks(p)['interval'],2)
                args=resume.arguments(Path('train1'), Path('model'),p)
                self.assertIn('actor.seed=401',args)
                self.assertIn('env.train.seed=401',args)
                self.assertFalse(any('resume_dir' in a for a in args))
                for patch in (dict(source_step=7),dict(save_steps=[9]),dict(evaluation_only=False),
                              dict(draw_step_offset=0),dict(resume_dir='old'),dict(source_label='261217_official_s7')):
                    with self.assertRaises(ValueError):
                        resume.save_points(dict(p,**patch))
            for bad in (1,3,5,7,9,11,13):
                with self.assertRaises(ValueError):
                    resume.plan(resume.COLD,bad,mode=mode,training_seed=401)
        for mode in v.SPAN-v.SFT_PAIR:
            with self.assertRaises(ValueError):
                resume.plan(resume.COLD,6,mode=mode,training_seed=401)

    def test_driver_cold_policy_age_zero_is_real(self):
        for protocol,versions in ((v.SFT_FRESH,[0,1,2,3,4,5]),(v.SFT_DELAY,[0,0,1,2,3,4])):
            for end in (2,4,6):
                with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=12) as pool:
                    work=Path(folder).resolve()
                    r=scenario(work,pool,protocol,series=True,end=end)
                    r.run()
                    self.assertEqual(r.received,[[i]*4 for i in versions[:end]])
                    self.assertEqual(r.saves,list(range(2,end+1,2)))
                    self.assertEqual(r.syncs,sorted(set(versions[:end])))
                    self.assertEqual(r.logs,list(range(end)))
                    rep=runner.evidence(work,protocol,series_end=end)
                    self.assertTrue(rep['valid'],rep)
                    self.assertEqual(rep['overlap_s'],0.)
                    self.assertEqual(len(rep['windows']),end-1)
                    self.assertFalse(runner.evidence(work,v.FRESH,series_end=end)['valid'])
                    file=work/'lag_runner.json'
                    row=json.loads(file.read_bytes())
                    row['cycles'][0]['version']=7
                    file.write_text(json.dumps(row))
                    self.assertFalse(runner.evidence(work,protocol,series_end=end)['valid'])

    def test_trace_proves_actual_first_update_and_order(self):
        for protocol in (v.SFT_FRESH,v.SFT_DELAY):
            with TemporaryDirectory() as folder:
                work=Path(folder).resolve()
                steps=asyncio.run(fixture(work,protocol,end=6))
                audit=trace.evidence(work,steps,protocol,series_end=6)
                self.assertTrue(audit['valid'],audit)
                self.assertEqual([a['adam_before'] for row in audit['cycles']for a in row['updates']],list(range(24)))
                self.assertEqual([c['lags']for c in audit['cycles']],
                                 [[0,1,2,3]]*6 if protocol==v.SFT_FRESH else [[0,1,2,3]]+[[4,5,6,7]]*5)
                self.assertFalse(trace.evidence(work,steps,v.DELAY,series_end=6)['valid'])
                path=work/'lag/actor0.jsonl'
                data=[json.loads(s)for s in path.read_bytes().splitlines()]
                data[1]['adam_before']=28
                path.write_text(''.join(json.dumps(x)+'\n' for x in data))
                self.assertFalse(trace.evidence(work,steps,protocol,series_end=6)['valid'])

    def test_frozen_milestones_keep_true_clocks(self):
        for mode in v.SFT_PAIR:
            with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=12) as pool:
                path=Path(folder).resolve()
                p=resume.plan(resume.COLD,6,mode=mode,training_seed=401)
                proto=v.protocol(mode)
                scenario(path,pool,proto,end=6,series=True).run()
                steps=asyncio.run(fixture(path,proto,end=6))
                log=trace.evidence(path,steps,proto,series_end=6)
                control=runner.evidence(path,proto,series_end=6)
                for s in steps:
                    n=s['step']
                    s['checkpoint']=None if n%2 else dict(tensor_count=982,changed_tensors=900,
                        optimizer_step_histogram={str(4*n):982},sha256=str(n)*64)
                m=dict(diagnostics_ok=True,lag_trace=log,lag_runner=control,draws=dict(draw_step_offset=7))
                p.update(per_step=steps,matched=m,recipe={})
                markers=resume.series_points(p)
                self.assertEqual([z['step'] for z in markers],[2,4,6])
                self.assertEqual([z['updates_added'] for z in markers],[8,16,24])
                with self.assertRaises(ValueError):
                    resume.series_points(dict(p,source_job_id='old state'))
                m['draws']['draw_step_offset']=0
                with self.assertRaises(ValueError):resume.series_points(p)
                m['draws']['draw_step_offset']=7
                steps[-1]['checkpoint']['optimizer_step_histogram']={'52':982}
                with self.assertRaises(ValueError):resume.series_points(p)

    def test_output_route_boundaries_are_distinct(self):
        class Collector:
            def emit(self,chunk):yield chunk.key.step_id
        interleave.install('source',Collector,series=True,origin=0)
        client=Collector()
        def emit(i):
            key=SimpleNamespace(step_id=i,env_rank=0,stage_id=0,epoch_id=0,chunk_id=0)
            return list(client.emit(SimpleNamespace(key=key)))
        self.assertEqual(emit(0),[0])
        self.assertEqual(emit(5),[5])
        for wrong in (-1,6,7):
            with self.assertRaises(ValueError):emit(wrong)
