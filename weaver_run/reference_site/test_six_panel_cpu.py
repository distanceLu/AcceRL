"""Keep the opt-in native checkpoint path identical to the traced standalone profile."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
from weaver_run.reference_site import weaver_spatial_campaign_eval as campaign


class SixWorkerPanel(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name)
        self.spec = dict(spatial_comparison=True, eval_workers_per_gpu=6,
                         milestone_eval=dict(profile='no_cudnn_sdp', trace_first_action=True,
                                             modes=['greedy','stochastic'], workers_per_gpu=6))
        self.raw = dict(complete=True, by_mode={m:dict(episodes=150, successes=90) for m in ('greedy','stochastic')},
                        eval_backend=dict(profile='no_cudnn_sdp', cudnn_sdp=False, cublas_workspace=None),
                        eval_workers_per_gpu=6, evaluator_processes=24, load_audits=[dict(policy_step=92)]*4,
                        rows=[dict(first_action=dict(model_sha256='c'*64)) for _ in range(300)])

    def call(self, tasks=(5,7,8)):
        return campaign.evaluate_milestone(self.out, self.spec, tasks, 990, self.out/'weights.pt',
                                            92, greedy_only=True)

    def test_scored_intermediate_uses_two_modes(self):
        (self.out/'public_p0_weaver_full.json').write_text(json.dumps(self.raw))
        with patch.object(campaign, '_run_weaver_public_p0_host', return_value=self.raw) as run:
            self.assertEqual(self.call()['by_mode'], self.raw['by_mode'])
            kw = run.call_args.kwargs
            self.assertEqual((kw['greedy_only'],kw['trace_first_action'],kw['eval_profile'],kw['eval_workers_per_gpu']),
                             (False,True,'no_cudnn_sdp',6))

    def test_disallow_other_suites_and_short_runs(self):
        with patch.object(campaign, '_run_weaver_public_p0_host') as run:
            for tasks in (None,(5,7),(7,8,9)):
                with self.assertRaises(ValueError):
                    self.call(tasks)
            self.spec['spatial_short_run'] = True
            with self.assertRaises(ValueError):
                self.call()
            run.assert_not_called()

    def test_wrong_profile_cardinality_or_weights(self):
        for change in (dict(complete=False),dict(eval_workers_per_gpu=1),dict(evaluator_processes=4),
                       dict(load_audits=[dict(policy_step=91)]*4),dict(rows=[{}]*300),
                       dict(eval_backend={'profile':'native'}),dict(by_mode={'greedy':{'episodes':150}})):
            (self.out/'public_p0_weaver_full.json').write_text(json.dumps(dict(self.raw,**change)))
            with patch.object(campaign, '_run_weaver_public_p0_host', return_value=self.raw):
                with self.assertRaises(ValueError):
                    self.call()

    def test_legacy_greedy_still_greedy(self):
        self.spec={}
        with patch.object(campaign, '_run_weaver_public_p0_host', return_value={}) as run:
            self.call()
            self.assertTrue(run.call_args.kwargs['greedy_only'])
            self.assertNotIn('eval_profile',run.call_args.kwargs)
