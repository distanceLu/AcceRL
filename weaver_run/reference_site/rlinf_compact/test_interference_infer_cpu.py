"""Exercise real seed and terminal wrappers with a CPU stand-in for the GPU."""
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from . import interference_infer as infer, seeded_rollout, terminal
from .test_seeded_rollout_cpu import request, toy_rng


def fake_worker(root, missing=False):
    class Fake:
        device = 0
        _rank, _world_size = 0, 4
        global_step = version = 7
        num_pipeline_stages = 1
        cfg = NS(runner=NS(logger=NS(log_path=str(root/'results'))),
                 algorithm=NS(adv_type='grpo', loss_type='actor'), critic=NS(use_critic_model=False),
                 env=NS(train=NS(auto_reset=False, ignore_terminations=False, task_suite_name='libero_spatial')))
        model_cfg = NS(model_type='openvla_oft', implement_version='rlinf', add_value_head=False,
                       action_dim=7, num_action_chunks=8)
        hf_model = type('OpenVLAOFTForRLActionPrediction', (), dict(training=False, __module__=terminal.MODEL))()
        enable_opd = env_decoupled_mode = enable_rlt = enable_dagger = enable_prefix = only_eval = False
        value_only_bootstrap = batch_bootstrap_inference = False
        prefix_runtime = rlt_feature_model = expert_model = None
        drift = None
        _timer_metrics = {}

        def _infer_env_batch_size(self, obs):
            return len(obs['main_images'])

        def _predict_bootstrap(self, env_obs, policy_kwargs=None):
            return self._predict_rollout_actions(NS(obs=env_obs, sources=[]), policy_kwargs=policy_kwargs)[1]

        def _predict_rollout_actions(self, req, **kwargs):
            kwargs.pop('stage_id')
            return self.predict(req.obs, **kwargs)

        def predict(self, env_obs, mode, policy_kwargs, dagger_beta):
            self.calls += 1
            self._timer_metrics['predict'] = self._timer_metrics.get('predict', 0) + 1
            images = env_obs['main_images']
            assert images.device.type == 'cpu' and mode == 'train'
            assert policy_kwargs['info']['wave'] == int(images[0, 0])
            assert env_obs['task_descriptions'][0] == str(policy_kwargs['info']['wave'])
            if dagger_beta is not None:
                assert dagger_beta == 0.25
            ids = torch.randint(1, 256, (16, 8, 7), generator=self.rng)
            pixels = images.clone().float()
            tokens = ids + int(self.drift == 'output')
            if self.drift == 'input':
                pixels[0, 0] += 1
            if self.drift == 'failure':
                raise RuntimeError('test exception')
            # Make aliasing and late snapshots visible on repeated calls.
            policy_kwargs['info']['wave'] = -1
            env_obs['task_descriptions'][0] = 'used'
            images.fill_(255)
            model = dict(action_tokens=tokens, input_ids=torch.ones((16, 4), dtype=torch.long),
                         attention_mask=torch.ones((16, 4), dtype=torch.bool), pixel_values=pixels)
            return tokens.float(), dict(forward_inputs=model, prev_values=torch.zeros(16, 1),
                                        prev_logprobs=tokens.flatten(1).float())

        async def generate_one_step(self):
            for e in reversed(range(16)):
                if missing and e == 4:
                    continue
                for chunk in range(2):
                    req = request(self.global_step, self._rank, e, chunk)
                    req.obs = dict(main_images=torch.full((16, 2), e), states=torch.zeros(16, 8),
                                   task_descriptions=[str(e)]*16)
                    self._predict_rollout_actions(req, policy_kwargs={'info': {'wave': e}}, dagger_beta=.25)
            for _ in range(2):
                self._predict_bootstrap(dict(main_images=torch.zeros(16, 2), task_descriptions=['0']*16),
                                        policy_kwargs={'info': {'wave': 0}})
            self.state = self.rng.get_state()
            self.train_calls = self.calls
            return 'original'

    seeded_rollout.install(Fake, 401)
    terminal.install(Fake, 401)
    infer.install(Fake)
    return Fake()


@contextmanager
def harness(worker, run):
    with (toy_rng() as rng,
          patch.object(torch.cuda, 'set_rng_state', side_effect=lambda state, *a: rng.set_state(state)),
          patch.object(torch.cuda, 'synchronize') as sync,
          patch.object(torch.cuda, 'memory_allocated', return_value=101),
          patch.object(torch.cuda, 'memory_reserved', return_value=201),
          patch.object(torch.cuda, 'max_memory_allocated', return_value=103),
          patch.object(torch.cuda, 'max_memory_reserved', return_value=203),
          patch.dict(sys.modules, {__package__+'.interference': NS(run_infer=run)})):
        worker.rng, worker.calls = rng, 0
        yield sync


class InferenceReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_cpu_capture_and_44_replays_do_not_pollute_training(self):
        worker = fake_worker(self.root)
        records = []

        async def run(w, replay):
            self.assertIsNone(w._weaver_draws)
            self.assertEqual(w.train_calls, 33)
            for i in range(44):
                record = replay(i)
                records.append(record)
                self.assertEqual(record['source_key'], f'7:0:0:{4*(i%4)}:0')
                self.assertGreater(record['seconds'], 0)
                self.assertEqual(record['allocated_bytes'], 101)
                self.assertTrue(record['tokens_match'] and record['logp_match'] and record['actions_match'])
                json.dumps(record, allow_nan=False)
                for k in ('input_sha256', 'tokens_sha256', 'logp_sha256'):
                    self.assertEqual(record[k], records[i%4][k])
            self.assertEqual(len(set(r['input_sha256'] for r in records)), 4)

        with harness(worker, run) as sync:
            self.assertEqual(asyncio.run(worker.generate_one_step()), 'original')
            self.assertEqual(sync.call_count, 88)
            self.assertTrue(torch.equal(worker.rng.get_state(), worker.state))
        self.assertEqual(worker.calls, 33 + 44)
        self.assertEqual(worker._timer_metrics['predict'], 33)
        row = json.loads((self.root/'seeded_rollout'/'rank0.jsonl').read_bytes())
        self.assertTrue(row['complete'])
        self.assertEqual(len(row['draws']), 32)
        self.assertEqual(terminal.verify(row)['skipped'], 1)
        self.assertEqual(row['warnings'], [])
        for r in records[:4]:
            epoch = int(r['source_key'].split(':')[3])
            d, = [d for d in row['draws'] if d['epoch'] == epoch and d['chunk'] == 0]
            self.assertEqual((d['input'], d['tokens'], d['logp']),
                             (r['input_sha256'], r['tokens_sha256'], r['logp_sha256']))

    def test_drift_is_reported_and_corrupt_inputs_rejected(self):
        worker = fake_worker(self.root)

        async def run(w, replay):
            w.drift = 'output'
            record = replay(0)
            self.assertFalse(record['tokens_match'] or record['logp_match'] or record['actions_match'])
            w.drift = 'input'
            with self.assertRaisesRegex(ValueError, 'input'):
                replay(1)
            w.drift = 'failure'
            with self.assertRaisesRegex(RuntimeError, 'test exception'):
                replay(2)
            w.drift = None
            self.assertTrue(replay(0)['tokens_match'])
            with self.assertRaises(ValueError):
                replay(-1)
            w.version += 1
            with self.assertRaisesRegex(ValueError, 'version'):
                replay(3)

        with harness(worker, run):
            asyncio.run(worker.generate_one_step())
            self.assertTrue(torch.equal(worker.rng.get_state(), worker.state))
            self.assertEqual(worker._timer_metrics['predict'], 33)

    def test_missing_inputs_and_invalid_install(self):
        worker = fake_worker(self.root, missing=True)
        with self.assertRaises(ValueError):
            infer.install(type(worker))
        with self.assertRaises(ValueError):
            infer.install(type('Bare', (), {}))
        with harness(worker, None), self.assertRaisesRegex(ValueError, 'missing'):
            asyncio.run(worker.generate_one_step())


if __name__ == '__main__':
    unittest.main()
