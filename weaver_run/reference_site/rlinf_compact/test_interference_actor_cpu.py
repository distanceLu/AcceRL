"""CPU replay audit. WEAVER_INTERFERENCE_FSDP=1 adds a four-rank Gloo run."""
from contextlib import nullcontext
from datetime import timedelta
import json
import os
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from . import compact, interference, interference_actor as probe
from .test_align_cpu import ToyActor
from .test_compact_cpu import modules_for_test, sample


def _select(obj, index):
    if isinstance(obj, dict):
        return {k: _select(v, index) for k, v in obj.items()}
    return None if obj is None else obj[index]


def _split(obj, count):
    return [_select(obj, slice(i*32, (i+1)*32)) for i in range(count)]


def _actor(distributed=False, enabled=True):
    class Actor(ToyActor):
        _training_round = 1
        device = 'cpu'
        _dp_group = None

        def _order_training_batch(self):
            raise AssertionError('fixture already supplies its ordered pool')

        def _global_batches(self):
            for _ in range(4):
                yield [dict(prev_logprobs=torch.empty(32, 56))] * 128

        def train_micro_batch(self, micro_batch, metrics, **kwargs):
            self.train(micro_batch=micro_batch, metrics=metrics, **kwargs)

    a = Actor(dtype=torch.bfloat16 if distributed else torch.float32, distributed=distributed)
    pool = sample(16384)
    pool['loss_mask'].view(4, 4096, 8)[:, :191] = True
    data = pool['forward_inputs']
    data['tokens'] = data.pop('action_tokens')
    data['pixel_values'] = data['pixel_values'][:, 0, :5].to(next(a.model.parameters()).dtype)
    a.rollout_batches = [pool]
    a._weaver_row_ids = torch.arange(16384)
    a._weaver_group_rows = torch.ones(16384, dtype=torch.bool)
    a.receipts = []
    nested = SimpleNamespace(select_nested_rows=_select, split_dict_to_chunk=_split)
    with modules_for_test({'rlinf.utils.nested_dict_process': nested}):
        compact.install(Actor, 'compact', a.receipts.append)
    if enabled:
        probe.install(Actor)
    return a


def _train(actor, run, distributed=False):
    # Exercise the actual compact generator and normalized wrapper on a
    # pre-ordered synthetic pool. The real caller frees each consumed batch.
    ranks = nullcontext() if distributed else patch.object(
        compact, '_gather_counts', side_effect=lambda _, count: [count] * 4)
    with ranks, patch.object(interference, 'run_actor', side_effect=run) as driver:
        for batches in actor._global_batches():
            assert len(batches) == 6 and actor._weaver_physical_rows == 192
            actor.optimizer.zero_grad()
            metrics = {}
            for i, b in enumerate(batches):
                assert b['forward_inputs']['tokens'].shape == (32, 8, 7)
                actor.train_micro_batch(micro_batch=b, metrics=metrics, is_last=i == 5,
                                        global_batch_rows=192)
                batches[i] = None
            actor.optimizer.step()
        return driver.call_count


def _exercise(distributed=False):
    a = _actor(distributed)
    before = torch.get_rng_state(), random.getstate(), np.random.get_state()
    initial = [p.detach().clone() for p in a.model.parameters()]
    outputs = []

    def run(actor, replay):
        assert actor is a
        for _, count, _ in interference.PLAN:
            if count:
                outputs.append(replay(count))
                assert torch.equal(before[0], torch.get_rng_state())
                assert before[1] == random.getstate()
                np.testing.assert_equal(before[2], np.random.get_state())
                assert actor.model.calls.item() == 0
                for p, old in zip(actor.model.parameters(), initial, strict=True):
                    assert p.grad is None and torch.equal(p, old)
                    assert actor.optimizer.state[p]['step'].item() == 1

    assert _train(a, run, distributed) == 1
    assert [r['index'] for r in a.receipts] == [0, 1, 2, 3]
    assert len({x['input_sha256'] for x in outputs[1:]}) == 1
    assert outputs[0]['input_sha256'] != outputs[-1]['input_sha256']
    assert len({x['grad_abs_max'] for x in outputs[1:]}) == 1
    assert all(x['finite'] and x['grad_abs_max'] > 0 and x['physical_rows'] == 192 and
               x['train_end_ns'] > x['train_begin_ns'] and all(t > 0 for t in x['micro_s'])
               for x in outputs)
    json.dumps(outputs, allow_nan=False)
    counts = [x for _, x, _ in interference.PLAN if x]
    assert counts == [len(x['micro_s']) for x in outputs]
    assert a.traces == [(4096, i == n-1) for n in counts + [6]*4 for i in range(n)]
    assert a.model.calls.item() == 24
    assert all(a.optimizer.state[p]['step'].item() == 5 for p in a.model.parameters())
    # Exact weights and Adam moments against a second training without probes.
    b = _actor(distributed, enabled=False)
    assert _train(b, run, distributed) == 0
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(p, q)
        assert all(torch.equal(v, b.optimizer.state[q][k]) for k, v in a.optimizer.state[p].items())


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    if os.name == 'nt':
        os.environ.setdefault('GLOO_DEVICE_TRANSPORT', 'UV')
    dist.init_process_group('gloo', store=dist.FileStore(rendezvous, 4), rank=rank,
                            world_size=4, timeout=timedelta(seconds=90))
    try:
        _exercise(distributed=True)
    finally:
        dist.destroy_process_group()


class InterferenceActor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_compact_prefix_and_four_real_updates(self):
        _exercise()

    def test_fingerprint_covers_order_padding_and_optional_fields(self):
        a, b = sample(32), sample(32)
        b['advantages'][-1] += 1
        self.assertNotEqual(probe._fingerprints([a, b])[-1], probe._fingerprints([b, a])[-1])
        private = probe._snapshot([a, b])
        self.assertEqual(probe._fingerprints(private), probe._fingerprints([a, b]))
        private[1]['advantages'].zero_()
        self.assertFalse(torch.equal(b['advantages'], private[1]['advantages']))

    def test_nonfinite_gradient_restores_state(self):
        a = _actor()
        p = next(a.model.parameters())
        p.register_hook(lambda grad: grad * float('nan'))
        rng = torch.get_rng_state()
        with self.assertRaisesRegex(RuntimeError, 'nonfinite'):
            _train(a, lambda _, replay: replay(2))
        self.assertEqual(a.model.calls.item(), 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(all(p.grad is None and a.optimizer.state[p]['step'] == 1
                            for p in a.model.parameters()))

    def test_install_and_width_guards(self):
        with self.assertRaisesRegex(RuntimeError, 'install compact'):
            probe.install(type('Unpatched', (), {}))
        a = _actor()
        self.assertTrue(type(a)._weaver_interference_actor)
        with self.assertRaisesRegex(RuntimeError, 'duplicate'):
            probe.install(type(a))
        with self.assertRaisesRegex(RuntimeError, 'count'):
            _train(a, lambda _, replay: replay(7))
        self.assertEqual(a.traces, [])

    @unittest.skipUnless(os.environ.get('WEAVER_INTERFERENCE_FSDP') == '1', 'optional four-rank Gloo')
    def test_four_rank_cpu_fsdp(self):
        with tempfile.TemporaryDirectory() as root:
            torch.multiprocessing.start_processes(
                _worker, args=(os.path.join(root, 'store'),), nprocs=4,
                start_method='fork' if os.name == 'posix' else 'spawn')


if __name__ == '__main__':
    unittest.main()
