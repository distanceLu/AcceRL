import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from weaver_run.reference_site import rlinf_official_eval as e


class OfficialEvaluation(unittest.TestCase):
    def setUp(self):
        self.lines = [f'[libero eval] task_id={t}, trial_id={i}, success={i < 16}'
                      for t in range(10) for i in range(50)]

    def test_one_complete_pass(self):
        rows = e.tally('\n'.join(reversed(self.lines)))
        self.assertEqual(rows['successes'], 160)
        self.assertEqual(rows['by_task'], [16]*10)
        self.assertEqual(len(rows['rows']), 500)

    def test_partial_and_repeated_evaluations(self):
        for lines in [self.lines[:-1], self.lines[:-1]+[self.lines[0]], self.lines*2]:
            with self.assertRaises(ValueError):
                e.tally('\n'.join(lines))

    def test_must_finish_even_with_complete_cases(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'driver.log').write_text('\n'.join(self.lines))
            with self.assertRaises(ValueError):
                e.collect(p)
            with (p/'driver.log').open('a') as f:
                f.write("\n{'eval/success_once': 0.32, 'eval/num_trajectories': 500}\n")
            self.assertEqual(e.collect(p)['successes'], 160)

    def test_original_template(self):
        with tempfile.TemporaryDirectory() as d, patch.object(e, 'SOURCE', Path(d)):
            p = Path(d)/'evaluations/libero/libero_goal_openvlaoft_eval.yaml'
            p.parent.mkdir(parents=True)
            p.write_text('- env/libero_goal@env.eval\nunnorm_key: libero_goal_no_noops\n')
            before = p.read_bytes()
            new = e.preset(Path(d))/'official_spatial.yaml'
            self.assertIn('env/libero_spatial@env.eval', new.read_text())
            self.assertEqual(p.read_bytes(), before)

    def test_sampling_temperature_and_checkpoints(self):
        self.assertEqual(e.MODELS[e.SFT_SAMPLE],e.MODELS['official-spatial-sft'])
        for mode, temp, flag in [('official-spatial-grpo','1.6','true'),('official-spatial-sft','0.0','false'),
                                 (e.SFT_SAMPLE,'1.6','true')]:
            opts = dict(x.split('=', 1) for x in e.overrides(mode, Path('scratch')))
            self.assertEqual(opts['rollout.sampling_params.temperature_eval'], temp)
            self.assertEqual(opts['rollout.sampling_params.do_sample'], flag)
            self.assertEqual(opts['rollout.model.is_lora'], 'false')
            self.assertEqual(opts['env.eval.seed'], '0')
            self.assertEqual(opts['rollout.model.model_path'], str(e.model_dir(mode)))
            self.assertEqual(int(opts['env.eval.total_num_envs'])*int(opts['env.eval.rollout_epoch']), 500)
