"""Local CPU fixtures for behavior-policy transport and per-update tracing."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

from . import lag_trace as lag, seeded_rollout


class Algorithm(NS):
    def get(self, name, default=None):
        return getattr(self, name, default)


class Worker:
    version = 0

    async def sync_model_from_actor(self):
        self.version = self.global_step

    def _build_policy_output(self, value):
        return NS(versions=value)

    async def generate_one_step(self, logp):
        # Real time-major actor layout restored to 16 request epochs.
        draws = []
        chunks = logp.reshape(64, 16, 16, 56).transpose(0, 1)
        for epoch, wave in enumerate(chunks):
            for chunk, lp in enumerate(wave):
                self._build_policy_output(torch.full_like(lp, self.version))
                draws.append(dict(source=self._rank, epoch=epoch, chunk=chunk,
                                  logp=seeded_rollout._tensor_digest(lp)))
        seeded_rollout._write(self, dict(rank=self._rank, step=self.global_step + 1,
                                         draws=draws, complete=True))
        return 'served'


class Actor:
    _training_round = 0

    async def sync_model_to_rollout(self):
        return self.version

    def _order_training_batch(self):
        self._training_round += 1
        ids = self._weaver_row_ids = torch.arange(16383, -1, -1)
        self.rollout_batches = [{k: x[ids] for k, x in self.rollout_batches[0].items()}]

    def train_micro_batch(self, batch, metrics, *, is_last, global_batch_rows):
        assert global_batch_rows == 64
        # Model device transfer overwrites references in the source dict.
        batch.clear()
        metrics.setdefault('actor/approx_kl', []).append(-.1 if not is_last else .9)
        metrics.setdefault('actor/clip_fraction', []).append(.5 if not is_last else .25)

    def optimizer_step(self):
        for state in self.optimizer.state.values():
            state['step'] += 1
        return (1., [.001])


async def fixture(work, mode, end=9, windows=None):
    first=lag.origin(mode)+1
    fresh=mode in (lag.FRESH,lag.SFT_FRESH)
    wcls, acls = type('HF', (Worker,), {}), type('FSDP', (Actor,), {})
    lag.install_worker(wcls, mode)
    lag.install_actor(acls, mode)
    assert wcls._weaver_lag_worker and acls._weaver_lag_actor
    (work/'compact').mkdir()
    for r in range(4):
        worker, actor = wcls(), acls()
        worker._rank = actor._rank = r
        worker.cfg = actor.cfg = NS(runner=NS(logger=NS(log_path=str(work/'results'))),
                                    algorithm=Algorithm(logprob_type='token_level', adv_type='grpo',
                                                        loss_type='actor'))
        actor.optimizer = NS(param_groups=[{'params': [0, 1]}],
                             state={p: {'step': torch.tensor(4.*(first-1))} for p in range(2)})
        for step in range(first,end+1):
            actor.version = worker.global_step = step - 1
            if step==first or fresh or (mode==lag.REFRESH3 and step==11) or (windows is not None and step not in windows):
                assert await actor.sync_model_to_rollout() == step - 1
                await worker.sync_model_from_actor()
            lp = -torch.arange(16384 * 56, dtype=torch.float32).reshape(16384, 56) - step - 100 * r
            assert await worker.generate_one_step(lp) == 'served'
            mask = torch.zeros(16384, 8, dtype=torch.bool)
            mask.view(4, 4096, 8)[:, -32:] = True
            mask.view(4, 4096, 8)[:, -33, :r+1] = True
            actor.rollout_batches = [dict(prev_logprobs=lp, versions=torch.full_like(lp, worker.version),
                                          loss_mask=mask)]
            if (not fresh and first<step<end and not (mode==lag.REFRESH3 and step in (10,11))
                    and (windows is None or (step in windows and step+1 in windows))):
                # Consume Dk completely before transferring v(k-1) for D(k+1).
                assert await actor.sync_model_to_rollout() == step-1
                await worker.sync_model_from_actor()
            actor._order_training_batch()
            ordered = actor.rollout_batches[0]
            metrics = {}
            for i in range(4):
                sl = slice(i*4096, (i+1)*4096)
                batch = dict(event='batch', rank=r, index=i, training_round=step-first+1,
                             valid_actions=257+r, original_rows=4096, physical_rows=64, micro_batches=2,
                             old_logp_sha256=lag._sha(ordered['prev_logprobs'][sl].numpy().tobytes()),
                             order_sha256=lag._sha(actor._weaver_row_ids[sl].numpy().tobytes()),
                             mask_sha256=lag._sha(ordered['loss_mask'][sl].numpy().tobytes()))
                with (work/'compact'/f'rank{r}.jsonl').open('a') as f:
                    f.write(json.dumps(batch)+'\n')
                for j in range(2):
                    x = slice(i * 4096 + j * 32, i * 4096 + j * 32 + 32)
                    micro = {k: v[x].clone() for k, v in ordered.items()}
                    if j:
                        micro['prev_logprobs'][1:] = -1234  # padding is not a training token
                    actor.train_micro_batch(micro, metrics, is_last=j == 1, global_batch_rows=64)
                assert actor.optimizer_step() == (1., [.001])
    return [dict(step=step, metrics=dict(post_filter_actions=4136)) for step in range(first,end+1)]


class LagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_three_schedules(self):
        for mode in sorted(lag.WARM_MODES):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                work = Path(root).resolve()
                steps = asyncio.run(fixture(work, mode))
                result = lag.evidence(work, steps, mode)
                self.assertTrue(result['valid'])
                a, b = result['cycles']
                self.assertEqual(a['lags'], [0, 1, 2, 3])
                self.assertEqual(b['lags'], a['lags'] if mode == lag.FRESH else [4, 5, 6, 7])
                self.assertEqual(b['actor_version'], 8)
                self.assertEqual(b['behavior_version'], 8 if mode == lag.FRESH else 7)
                self.assertEqual(b['valid_tokens'], 4136 * 7)
                self.assertAlmostEqual(b['approx_kl'], (-.1 * 1024 + .9 * 10) / 1034)
                self.assertAlmostEqual(b['clip_fraction'], (.5 * 1024 + .25 * 10) / 1034)
                self.assertNotEqual(a['logprobs_sha256'], b['logprobs_sha256'])
                json.dumps(result, allow_nan=False)

    def test_bad_receipts_rejected(self):
        mode = 'spatial10-seed-prefetch4'
        with tempfile.TemporaryDirectory() as root:
            work = Path(root).resolve()
            steps = asyncio.run(fixture(work, mode))
            for path, event, field, value in [
                ('lag/actor1.jsonl', 0, 'version', 8),
                ('lag/worker2.jsonl', 2, 'version', 8),
                ('lag/actor3.jsonl', 5, 'adam_before', 31),
                ('lag/actor0.jsonl', 8, 'adam_after', 35),
                ('lag/actor1.jsonl', 4, 'consumed_logp_sha256', '7'*64),
                ('lag/actor2.jsonl', 6, 'source_logp_sha256', 'b'*64),
                ('lag/actor0.jsonl', 2, 'micro', []),
                ('compact/rank1.jsonl', 2, 'order_sha256', 'c'*64),
            ]:
                with self.subTest(path=path, field=field):
                    target = work / path
                    original = target.read_bytes()
                    rows = [json.loads(x) for x in original.splitlines()]
                    rows[event][field] = value
                    target.write_text(''.join(json.dumps(x)+'\n' for x in rows))
                    bad = lag.evidence(work, steps, mode)
                    self.assertFalse(bad['valid'])
                    self.assertTrue(bad['errors'])
                    self.assertEqual(bad['cycles'], [])
                    target.write_bytes(original)
            steps[0]['metrics']['post_filter_actions'] += 1
            self.assertFalse(lag.evidence(work, steps, mode)['valid'])
            self.assertFalse(lag.evidence(work/'absent', steps, mode)['valid'])

    def test_series_publications_and_lag(self):
        for mode in lag.WARM_MODES:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory()as root:
                work=Path(root).resolve()
                steps=asyncio.run(fixture(work,mode,13))
                report=lag.evidence(work,steps,mode,series_end=13)
                self.assertTrue(report['valid'],report['errors'])
                self.assertEqual(report['sync_versions'],[7,8,10,11] if mode==lag.REFRESH3 else list(range(7,13 if mode==lag.FRESH else 12)))
                for step,row in enumerate(report['cycles'],8):
                    age=0 if mode==lag.FRESH or step==8 or (mode==lag.REFRESH3 and step==11) else 4
                    self.assertEqual(row['lags'],[age+j for j in range(4)])
                    self.assertEqual(row['behavior_version'],step-1-age//4)
                self.assertFalse(lag.evidence(work,steps,mode)['valid'])
                self.assertFalse(lag.evidence(work,steps,mode,series_end=11)['valid'])
                path=work/'lag'/'worker3.jsonl'
                raw=[json.loads(s)for s in path.read_bytes().splitlines()]
                # A stale v7 reused beyond D9 must never pass.
                next(v for v in raw if v['event']=='sync' and v['version']==10)['version']=7
                path.write_text(''.join(json.dumps(v)+'\n'for v in raw))
                self.assertFalse(lag.evidence(work,steps,mode,series_end=13)['valid'])

    def test_wrong_version_or_partial_update(self):
        versions = torch.full((32, 56), 7.)
        versions[3, 2] = 8
        with self.assertRaises(ValueError):
            lag._versions(versions, 7, 32)
        actor = NS(optimizer=NS(param_groups=[{'params': [0, 1]}],
                                state={p: {'step': torch.tensor(28. + p)} for p in range(2)}))
        with self.assertRaises(ValueError):
            lag._adam(actor)


if __name__ == '__main__':
    unittest.main()
