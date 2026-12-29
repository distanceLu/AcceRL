"""CPU coverage for the OFT rollout probe (no Ray or CUDA)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import os
import unittest

import torch
from . import live, seeded_rollout, terminal


# Exercise the same call boundary as the pinned mounted OFT. A padded vocab
# and a non-unit temperature make the wrong slice or pre-scaling observable.
MODEL = b'''
class OpenVLAOFTForRLActionPrediction:
    def predict_action_batch(self, scores):
        _weaver_live = getattr(self, "_weaver_live_frame", None)
        if _weaver_live is not None:
            if _weaver_live.take:
                scores, _, _ = _weaver_live.select(scores, scores, scores)
            scores = _weaver_live.restore(scores if _weaver_live.take else None, 3, 259)
        action_logits = scores / 1.6
        action_logits[..., :3] = -torch.inf
        action_logits[..., self.vocab_size :] = -torch.inf
        idxs = torch.multinomial(action_logits.softmax(-1).view(-1, 261), 1).view(16, 56)
        chunk_logprobs = compute_logprobs_from_logits(logits=action_logits, target=idxs)
        return None, dict(forward_inputs=dict(action_tokens=idxs.reshape(16,8,7)), prev_logprobs=chunk_logprobs)

    def preprocess_for_train(self):
        pass
'''


def make_worker(work, model_bytes=MODEL):
    def score(logits, target):
        return logits.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
    module = dict(torch=torch, compute_logprobs_from_logits=score, __name__=terminal.MODEL)
    exec(compile(model_bytes, 'fixture', 'exec'), module)
    model = module['OpenVLAOFTForRLActionPrediction']()
    model.training = False
    model.vocab_size = 259
    model.config = NS(n_action_bins=256)
    env = NS(auto_reset=False, ignore_terminations=False, task_suite_name='libero_spatial')
    cfg = NS(env=NS(train=env), algorithm=NS(adv_type='grpo', loss_type='actor'),
             critic=NS(use_critic_model=False),runner=NS(logger=NS(log_path=str(work/'results'))))
    return NS(cfg=cfg, _weaver_rollout_seed=401, _weaver_probe_rollout=True, _weaver_interleave=True,
              hf_model=model, _rank=3, only_eval=False, enable_prefix=False, enable_rlt=False,
              enable_dagger=False, enable_opd=False, env_decoupled_mode=False, value_only_bootstrap=False,
              batch_bootstrap_inference=False, prefix_runtime=None, rlt_feature_model=None, expert_model=None,
              model_cfg=NS(model_type='openvla_oft',implement_version='rlinf',add_value_head=False,
                           num_action_chunks=8, action_dim=7))


class ProbeRollout(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name).resolve()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_opt_in_does_not_silently_fall_back_to_pre_temperature_cache(self):
        worker = make_worker(self.work)
        scores = torch.zeros(16,56,261)
        with self.assertRaises(ValueError):
            live.predict(worker, NS(dones=None), dict(seed=401,step=1), 0, 0, 0,
                         lambda:worker.hf_model.predict_action_batch(scores))

    def test_interleave_restores_source_order_and_excludes_cached_lanes(self):
        from . import probe_rollout as probe
        worker = make_worker(self.work,probe.patch(MODEL))
        trace = dict(seed=401,step=9)
        model = worker.hf_model
        scores = torch.randn(16,56,261)
        rng = torch.get_rng_state()
        baseline = model.predict_action_batch(scores)[1]
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        first = live.predict(worker, NS(dones=None), trace, 2, 1, 0,
                             lambda:model.predict_action_batch(scores))[0][1]
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        self.assertTrue(torch.equal(baseline['prev_logprobs'], first['prev_logprobs']))
        tokens = first['forward_inputs']['action_tokens']
        self.assertTrue(torch.equal(baseline['forward_inputs']['action_tokens'],tokens))
        # Fake the subsequent model outputs only. Preserve the initial real
        # prediction plus 1,023 other positions, including two interleaved waves.
        frames = torch.zeros(2,56,256)
        result = dict(forward_inputs=dict(action_tokens=torch.full((16,8,7),3)),
                      prev_logprobs=torch.full((16,56),-5.545177444))
        wave_order = [1,0,*range(2,16)]
        for chunk in range(64):
            for wave in wave_order:
                if (wave,chunk)==(1,0):
                    continue
                frames.fill_(chunk*16+wave)
                active = [0,8] if chunk==0 else [8] if chunk<32 else []
                frame = NS(take=active,cache=(261,3,259,None),probe_logits=frames)
                probe.record(worker,9,2,wave,chunk,frame,result)
        with self.assertRaises(FileNotFoundError):
            probe.read(self.work,9,3)
        item = probe.read(self.work,9,2)
        self.assertEqual(item['left'],3)
        self.assertTrue(torch.equal(item['ids'],torch.arange(0,16384,8)))
        self.assertEqual(tuple(item['logits'].shape),(2048,8,7,256))
        self.assertEqual(item['logits'].dtype,torch.float32)
        self.assertTrue(torch.equal(item['actions'][2:4],tokens[::8]-3))
        self.assertTrue(torch.equal(item['logp'][2:4].view(2,56),first['prev_logprobs'][::8]))
        self.assertTrue(torch.equal(item['logits'][2:4].reshape(2,56,256),scores[::8,:,3:259]/1.6))
        self.assertEqual(item['logits'][32,0,0,0].item(),16)
        self.assertEqual(item['logits'][-1,0,0,0].item(),1023)
        self.assertEqual(item['active'][:32].sum().item(),32)
        self.assertEqual(item['active'][32:36].tolist(),[False,True,False,True])
        self.assertFalse(item['active'][1024:].any())

    def test_reject_duplicate_or_mixed_requests(self):
        from . import probe_rollout as probe
        worker = make_worker(self.work)
        frame = NS(take=list(range(16)),cache=(261,3,259,None),probe_logits=torch.zeros(2,56,256))
        result = dict(forward_inputs=dict(action_tokens=torch.full((16,8,7),3)),
                      prev_logprobs=torch.zeros(16,56))
        probe.record(worker,1,3,0,0,frame,result)
        for step,source in [(1,3),(1,2),(2,3)]:
            with self.assertRaises(ValueError):
                probe.record(worker,step,source,0,0,frame,result)
        self.assertFalse(list(self.work.rglob('*.pt')))

    @unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires pinned OFT')
    def test_site_overlay_can_be_mounted_once(self):
        from . import probe_rollout as probe
        raw = (Path(os.environ['RLINF_UPSTREAM_ROOT'])/seeded_rollout.MODEL).read_bytes()
        mounted = probe.patch(live.patch(raw))
        compile(mounted,seeded_rollout.MODEL,'exec')
        with self.assertRaises(ValueError):
            probe.patch(mounted)
