"""No CUDA, training, or queue writes."""
import json
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weaver_run.reference_site import rlinf_official_eval as ev
from weaver_run.reference_site import rlinf_official_checkpoint_eval as c


class CheckpointEvaluation(unittest.TestCase):
    def test_legacy_window_requires_unchanged_export_and_a_full_replay(self):
        reader=c.resume
        original=dict(diagnostics_ok=False,live=dict(valid=False,error='OFT action window: coverage or fallback'),
                      reset={'hash':'pinned'},groups={'valid':True},
                      terminal={'cycles':[{'probes':27},{'probes':28}]})
        mode=reader.control.variants.WINDOW
        source=self.root/'261223_g401_oft40'
        source.mkdir()
        obj=dict(mode=mode,git_commit='6213ae256c3e72ec1ef2c453cedb934fc3d96eae',
                 job_id='c251fcd687fb459e89c63dd5affa15c2',training_seed=401,per_step=[{'step':8},{'step':9}],
                 evaluation_only=True,matched=original,source_step=7,target_step=9)
        path=source/'official_results.json'
        raw=json.dumps(obj).encode()
        path.write_bytes(raw)
        counter=dict(valid=True,prompt=40,length=352,attention_length=352,
            probe_calls=55,probe_rows=880,actor_calls=1020,actor_rows=32640,
            worker_calls=7404,worker_rows=57278,projection_positions=[295,351])
        new=dict(original,diagnostics_ok=True,live={'valid':True},oft_window=counter)
        with patch.object(reader,'WINDOW_REPORT',hashlib.sha256(raw).hexdigest()), \
             patch('weaver_run.reference_site.rlinf_compact.matched.evidence',return_value=new)as run:
            proof=reader.replay_window(source,obj)
            self.assertEqual(proof['probe_calls'],55)
            self.assertTrue(proof['verified'])
            self.assertFalse(proof['native_verified'])
            run.assert_called_once_with(source/'train1',obj['per_step'],401,'fixed4',mode=mode)
            self.assertEqual(json.dumps(obj).encode(),raw)
            self.assertEqual(path.read_bytes(),raw)
            for change in [dict(diagnostics_ok=False),dict(reset={'hash':'changed'}),
                           dict(live={'valid':False}),dict(oft_window=dict(counter,probe_rows=879)),
                           dict(oft_window=dict(counter,probe_calls=54)),dict(unrelated='unchecked')]:
                run.return_value=dict(new,**change)
                with self.assertRaises(ValueError):reader.replay_window(source,obj)
            run.return_value=new
            changed=copy.deepcopy(obj)
            changed['matched']['live']['error']='missing trace'
            for bad in [changed,dict(obj,mode='other'),dict(obj,training_seed=402),
                        dict(obj,git_commit='c'*40),dict(obj,job_id='other'),dict(obj,evaluation_only=False)]:
                with self.assertRaises(ValueError):reader.replay_window(source,bad)
            path.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):reader.replay_window(source,obj)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = dict(root=self.root, mode='official-spatial-resume', source_step=1,
                           target_step=6, needs_recheck=False,
                           report={'per_step': [{'step': n, 'checkpoint': {'tag': n}} for n in range(2, 7)]})
        self.result = {'episodes':500, 'successes':278, 'by_task':[28]*9+[26]}
        self.log = ("[INFO RLinf] {'eval/success_once': array(0.556, dtype=float32), "
                    "'eval/episode_len': array(512., dtype=float32), 'eval/num_trajectories': 500}")
        self.events = {'eval/success_once': [(0, .555999994)], 'eval/num_trajectories': [(0, 500.)],
                       'eval/episode_len': [(0, 512.)]}

    def test_pinned_sft_with_stock_checkpoint_load_for_both_decoders(self):
        for mode, temperature in [('official-spatial-sft','0.0'),('official-spatial-grpo','1.6')]:
            weights = self.root/'full_weights.pt'
            args = dict(x.split('=',1) for x in ev.overrides(mode, self.root, checkpoint=weights))
            self.assertEqual(args['runner.ckpt_path'], str(weights))
            self.assertEqual(args['rollout.model.model_path'], str(ev.model_dir('official-spatial-sft')))
            self.assertEqual(args['rollout.model.is_lora'], 'false')
            self.assertEqual(args['rollout.sampling_params.temperature_eval'], temperature)
            self.assertEqual(args['env.eval.total_num_envs'], '100')
            self.assertEqual(args['env.eval.rollout_epoch'], '5')
            self.assertNotIn('runner.ckpt_path', dict(x.split('=',1) for x in ev.overrides(mode,self.root)))

    def test_all_trained_steps_and_no_inherited_or_foreign_step(self):
        for n in range(2, 7):
            self.assertEqual(c.saved_step(self.source, n), {'tag': n})
        for n in (0, 1, 7, -1):
            with self.subTest(n=n), self.assertRaises(ValueError):
                c.saved_step(self.source, n)
        self.source['report']['per_step'].append({'step':2, 'checkpoint':{'tag':None}})
        with self.assertRaises(ValueError):
            c.saved_step(self.source, 2)
        first = dict(self.source, mode='official-spatial-train1', source_step=0, target_step=1,
                     report={'checkpoint':{'tag':1}})
        self.assertEqual(c.saved_step(first, 1), {'tag':1})
        first.update(needs_recheck=True, report={})
        self.assertIsNone(c.saved_step(first, 1))
        with self.assertRaises(ValueError):
            c.saved_step(dict(self.source, needs_recheck=True), 3)

    def test_cpu_aggregates_must_agree_with_500_distinct_cases(self):
        c.check_metrics(self.log, self.events, self.result)
        for log in (self.log.replace('0.556','0.554'), self.log.replace('500','499'), self.log*2, ''):
            with self.assertRaises(ValueError):
                c.check_metrics(log, self.events, self.result)
        for tag, rows in [('eval/success_once', [(0, .554)]), ('eval/success_once', []),
                          ('eval/episode_len', [(0, 220.)]), ('eval/num_trajectories', [(0, 500.),(1, 500.)])]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                c.check_metrics(self.log, {**self.events,tag:rows}, self.result)
        with self.assertRaises(ValueError):
            c.check_metrics(self.log, self.events, dict(self.result, successes=279))

    def test_strict_sft_layout_and_adam_step_histogram(self):
        state = dict(full_weights='full_weights.pt', tensor_count=982, size=1234, changed_tensors=450,
                     dcp_shards={'a':1}, optimizer_step_histogram={'12':982}, sha256='a'*64)
        earlier = {k:v for k,v in state.items() if k not in ('changed_tensors','sha256')}
        c.check_weights(state, earlier, 3)
        c.check_weights(dict(state,optimizer_step_histogram={'4':982}), None, 1)
        for error in [dict(optimizer_step_histogram={'4':982}), dict(changed_tensors=0),
                      dict(size=123), dict(tensor_count=981),dict(sha256='b'*64)]:
            with self.subTest(error=error), self.assertRaises(ValueError):
                c.check_weights(dict(state,**error), state, 3)

    def test_round_results_are_separate(self):
        rounds = [dict(self.result, decoder='greedy'), dict(self.result, decoder='stochastic', successes=292)]
        summary = c.summarize(rounds)
        self.assertEqual(summary['greedy']['successes'],278)
        self.assertEqual(summary['stochastic']['successes'],292)
        self.assertEqual(summary['greedy']['episodes'],500)
        with self.assertRaises(ValueError):
            c.summarize(rounds[:1])
        with self.assertRaises(ValueError):
            c.summarize([rounds[0], rounds[0]])

    def test_renderer_eval_records_both_decoders_without_modifying_weights(self):
        weights=self.root/'frozen.pt'
        weights.write_bytes(b'fixed')
        route=dict(width=25,assignment=[0,34,33,33])
        checked=dict(source_commit='a'*40,source_job_id='source',source_mode='spatial10-seed-delay4-live-balance-export',
                     source_evidence_retry=False,weights=str(weights),weights_sha256='b'*64,render_route=route,
                     release={},checkpoint={},loader_sha256=c.HF_SHA)
        spec=dict(git_commit='c'*40,job=dict(timeout_seconds=10800),admission=checked)
        host=SimpleNamespace(write_result=lambda p,r:p.write_text(json.dumps(r)))
        def run(folder,mode,*,gpu,checkpoint,renderer):
            self.assertEqual(checkpoint,weights)
            self.assertEqual(renderer,route)
            self.assertEqual(mode,c.DECODERS[folder.name])
            self.assertTrue(gpu)
            (folder/'driver.log').write_text(self.log)
            return dict(self.result,sources=['driver'])
        with patch.object(c.t,'verify_lease',return_value=(spec,'id'))as lease,\
             patch.object(c,'admission',return_value=checked),patch.object(c.ev,'run_in_namespace',side_effect=run),\
             patch.object(c,'cpu_read',return_value=self.events),\
             patch('weaver_run.reference_site.rlinf_compact.render_route.evidence',return_value={'valid':True})as verify:
            out=c.run(self.root,'sample',9,host,execution=c.RENDER_MODE)
        self.assertEqual(lease.call_args.kwargs['mode'],c.RENDER_MODE)
        self.assertTrue(out['complete'])
        self.assertEqual(verify.call_count,2)
        self.assertEqual(set(out['renderer']),set(c.DECODERS))
        self.assertEqual(weights.read_bytes(),b'fixed')

    def test_queue_wrapper_writes_separate_cases_and_checks_admission(self):
        weights = self.root/'actor.pt'
        weights.write_bytes(b'test')
        check = dict(source_commit='a'*40, source_job_id='source', source_mode='official-spatial-train1',
                     source_evidence_retry=False, weights=str(weights), weights_sha256='f'*64,
                     release={}, checkpoint={}, loader_sha256=c.HF_SHA)
        spec = dict(git_commit='e'*40, job={'timeout_seconds':10800}, admission=check)
        host = SimpleNamespace(write_result=lambda p, r: p.write_text(json.dumps(r)))
        seen = []

        def invoke(folder, mode, *, gpu, checkpoint):
            self.assertEqual(checkpoint, weights)
            self.assertTrue(gpu)
            seen.append(mode)
            (folder/'driver.log').write_text(self.log)
            return dict(self.result, sources=['driver'])

        with patch.object(c.t,'verify_lease',return_value=(spec,'run')), \
                patch.object(c,'admission',return_value=check), \
                patch.object(c.ev,'run_in_namespace',side_effect=invoke), \
                patch.object(c,'cpu_read',return_value=self.events):
            result = c.run(self.root,'source',1,host)
            self.assertTrue(result['complete'])
            self.assertEqual(seen, list(c.DECODERS.values()))
            for decoder in c.DECODERS:
                self.assertTrue((self.root/decoder/'cases.json').is_file())
                self.assertEqual(result['by_mode'][decoder]['tri_successes'],84)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                c.run(self.root,'source',1,host)
            other = self.root/'new'
            other.mkdir()
            spec['admission'] = dict(check, weights_sha256='b'*64)
            with self.assertRaisesRegex(ValueError, 'changed'):
                c.run(other,'source',1,host)
            self.assertEqual(json.loads((other/'official_results.json').read_bytes())['state'],'failed')
            self.assertEqual(len(seen),2)


if __name__ == '__main__':
    unittest.main()
