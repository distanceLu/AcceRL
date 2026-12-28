"""Paired sampling checks without importing Ray, RLinf or touching a CUDA device."""
import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase, mock

from . import seeded_rollout as s


def request(step, rank, wave, chunk):
    k = NS(step_id=step, epoch_id=wave, env_rank=rank, stage_id=0, chunk_id=chunk)
    return NS(sources=[NS(key=k, offset=0, size=16)])


@contextmanager
def toy_rng(no_consume=False):
    # Run the sampling hook on a single CPU generator in place of a CUDA device.
    import torch
    rng = torch.Generator()
    with (mock.patch.object(torch.cuda, "current_device", return_value=0),
          mock.patch.object(torch.cuda, "manual_seed", side_effect=rng.manual_seed),
          mock.patch.object(torch.cuda, "initial_seed", side_effect=rng.initial_seed),
          mock.patch.object(torch.cuda, "get_rng_state", side_effect=lambda *a: rng.get_state())):
        yield rng if not no_consume else torch.Generator()


def worker(out, seed=57, reverse=False, omit=False, diagnostic=False, no_consume=False,
           start=7, cycles=1, offset=0):
    import torch

    class Fake:
        device = 0
        num_pipeline_stages = 1
        env_decoupled_mode = False
        _world_size = 4
        _rank = 0
        global_step = 7
        cfg = NS(runner=NS(logger=NS(log_path=str(out/'results'))))

        def _predict_rollout_actions(self, request, mode='train', stage_id=0,
                                     policy_kwargs=None, dagger_beta=None):
            ids = torch.randint(1, 256, (16, 8, 7), generator=self.rng)
            model = dict(action_tokens=ids, input_ids=torch.ones((16, 4), dtype=torch.long),
                         attention_mask=torch.ones((16, 4), dtype=torch.bool))
            if not diagnostic:
                model['pixel_values'] = torch.zeros((16, 1, 1, 2), dtype=torch.bfloat16)
            return None, dict(forward_inputs=model, prev_logprobs=ids.flatten(1).float())

        async def generate_one_step(self, source, out, actor):
            active = [(e, c) for e in range(s.EPOCHS) for c in range(s.CHUNKS)]
            if omit:
                active.pop()
            if reverse:
                active.reverse()
            for e,c in active:
                self._predict_rollout_actions(request(self.global_step, self._rank, e, c))
                # Terminal prediction consumes RNG but must not change any keyed action.
                if reverse:
                    self._predict_rollout_actions(NS(sources=[]))
            return "ok"

    s.install(Fake, seed, draw_step_offset=offset)
    with toy_rng(no_consume) as rng:
        for rank in range(4):
            toy = Fake()
            toy._rank, toy.rng = rank, rng
            for i in range(start,start+cycles):
                toy.global_step=i
                if asyncio.run(toy.generate_one_step(None,None,None)) != "ok":
                    raise RuntimeError("wrapped function lost return value")
    return Fake


class SeededRollout(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.steps = [dict(step=8)]
        for key,n in [('EPOCHS',2),('CHUNKS',3)]:
            p=mock.patch.object(s,key,n)
            p.start()
            self.addCleanup(p.stop)

    def run_arm(self, leaf, seed=57, **options):
        out=self.root/leaf
        out.mkdir()
        worker(out,seed,**options)
        return s.evidence(out,self.steps,seed)

    def test_ordinal_and_terminal_calls_do_not_change_random_stream(self):
        a = self.run_arm('a')
        b = self.run_arm('b',reverse=True)
        c = self.run_arm('c',58)
        self.assertTrue(a['diagnostics_ok'] and b['diagnostics_ok'])
        self.assertEqual(a['cycles'][0]['requests'],24)
        for name in ('stream_sha256','cuda_states_sha256','action_tokens_sha256',
                     'logprobs_sha256','first_inputs_sha256'):
            self.assertEqual(a['cycles'][0][name],b['cycles'][0][name],name)
            if name!='first_inputs_sha256':
                self.assertNotEqual(a['cycles'][0][name],c['cycles'][0][name],name)

    def test_sft_draw_offset_pairs_without_relabelling_the_policy(self):
        warm,cold=self.root/'warm',self.root/'cold'
        for p,origin in ((warm,7),(cold,0)):
            p.mkdir()
            worker(p,401,start=origin,cycles=6,offset=7-origin)
        steps=[dict(step=i)for i in range(1,7)]
        early=s.evidence(cold,steps,401,7)
        later=s.evidence(warm,[dict(step=i)for i in range(8,14)],401)
        self.assertEqual(early['draw_step_offset'],7)
        for i,(a,b)in enumerate(zip(early['cycles'],later['cycles'],strict=True),1):
            self.assertEqual(a['step'],i)
            self.assertEqual(dict(a,step=i+7),b)
        with self.assertRaises(ValueError):s.evidence(cold,steps,401)
        with self.assertRaises(ValueError):s.evidence(cold,steps,401,1)
        with self.assertRaises(ValueError):s.evidence(warm,steps,401,7)
        f=cold/'seeded_rollout/rank3.jsonl'
        rows=f.read_text().splitlines()
        event=json.loads(rows[-1]);event['draw_step_offset']=0
        rows[-1]=json.dumps(event)
        f.write_text('\n'.join(rows)+'\n')
        with self.assertRaisesRegex(ValueError,'draw step offset'):
            s.evidence(cold,steps,401,7)

    def test_bad_seed_omitted_requests_and_rng_not_consumed(self):
        with self.assertRaises(ValueError):
            self.run_arm('omitted',omit=True)
        with self.assertRaises(ValueError):
            self.run_arm('noop',no_consume=True)
        self.run_arm('ok')
        with self.assertRaises(ValueError):
            s.evidence(self.root/'ok',self.steps,58)
        with self.assertRaises(ValueError):
            s.evidence(self.root/'ok',[dict(step=9)],57)

    def test_incomplete_diagnostic_marked(self):
        report=self.run_arm('diag',diagnostic=True)
        self.assertFalse(report['diagnostics_ok'])
        self.assertIsNone(report['cycles'][0]['first_inputs_sha256'])

    def test_duplicate_record_rejected(self):
        self.run_arm('repeat')
        f=self.root/'repeat/seeded_rollout/rank0.jsonl'
        f.write_bytes(f.read_bytes()*2)
        with self.assertRaises(ValueError):
            s.evidence(self.root/'repeat',self.steps,57)

    def test_applied_seed_tamper_rejected(self):
        self.run_arm('tampered')
        f=self.root/'tampered/seeded_rollout/rank0.jsonl'
        row=json.loads(f.read_bytes())
        row['draws'][0]['applied']+=1
        f.write_text(json.dumps(row)+'\n')
        with self.assertRaisesRegex(ValueError,'unverified CUDA stream'):
            s.evidence(self.root/'tampered',self.steps,57)

    def test_unexpected_source_split_rejected(self):
        path=self.root/'split'
        path.mkdir()
        cls=worker(path)
        a=cls()
        a._weaver_draws={'step':8,'draws':[]}
        r=request(7,0,0,0)
        r.sources[0].size=8
        with self.assertRaisesRegex(ValueError,'unexpected split'):
            a._predict_rollout_actions(r)
        with self.assertRaisesRegex(ValueError,'already installed'):
            s.install(cls,57)

    def test_distinct_rng_every_source_and_absolute_step(self):
        seeds={s.stream_seed(1989,step,r,e,c) for r in range(4) for step in range(3,6)
               for e in range(16)for c in range(64)}
        self.assertEqual(len(seeds),4*3*16*64)
        self.assertTrue(min(seeds)>=0 and max(seeds)<2**63)
