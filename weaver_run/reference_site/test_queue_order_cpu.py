"""CPU tests for prioritizing an admitted evaluation while a GPU job is running."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from weaver_run.reference_site.dispatcher import agent, store


class OrderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.q = store.QueueStore(self.root, allowed_cwd_root=self.root)
        self.archived, self.active, self.a, self.drop, self.b, self.c = [
            self.add(f'x{i}') for i in range(6)]
        self.q.cancel(self.archived)
        self.assertEqual(self.q.claim_next()['id'], self.active)
        self.q.cancel(self.drop)
        self.before = [self.a, self.b, self.c]
        self.after = [self.c, self.a, self.b]

    def add(self, key):
        return self.q.create(key, [sys.executable, '-V'], str(self.root), 80, key)['id']

    def snapshot(self):
        return {v['id']: v for v in self.q.list()}

    def check_only_order(self, old, new):
        data = self.snapshot()
        self.assertEqual(set(data), set(old))
        for item in old:
            expected = dict(old[item])
            if item in new:
                expected['position'] = old[self.before[new.index(item)]]['position']
            self.assertEqual(data[item], expected)
        self.assertEqual([r['id'] for r in self.q.list() if r['state']=='queued'], new)

    def test_adjacent_keeps_prior_slots_and_holes(self):
        original = self.snapshot()
        self.q.reorder(self.b, -1)
        self.check_only_order(original, [self.b, self.a, self.c])
        self.assertEqual(self.q.get(self.add('x7'))['position'], 7)

    def test_native_api_and_noop(self):
        original = self.snapshot()
        with patch.dict(sys.modules, {'store':store}):
            result = agent.api(self.root, dict(op='order_pending', expected=self.before,
                                                order=self.after))
        self.assertEqual(result, dict(ok=True, changed=3))
        self.check_only_order(original, self.after)
        self.assertEqual(self.q.order_pending(self.after, self.after), 0)
        self.assertEqual(self.add('x2'), self.a)
        with self.q.connect() as c:
            events = c.execute("SELECT job_id,details_json FROM events WHERE kind='reordered'").fetchall()
        self.assertEqual(len(events), 3)
        self.assertEqual({x['job_id']:json.loads(x['details_json'])['to_position'] for x in events},
                         {self.a:5,self.b:6,self.c:3})
        self.q.finish(self.active,'succeeded','test',0)
        self.assertEqual(self.q.claim_next()['id'], self.c)

    def test_invalid_permutation(self):
        old = self.snapshot()
        for invalid in ([self.a, self.b], [self.c]*3, [self.active,self.b,self.c],
                        [self.drop,self.a,self.b], [None,self.a,self.b], 'abc'):
            with self.assertRaises(store.QueueError):
                self.q.order_pending(self.before, invalid)
            self.assertEqual(old, self.snapshot())

    def test_stale_snapshot_rejected(self):
        self.add('other')
        old = self.snapshot()
        with self.assertRaises(store.QueueError):
            self.q.order_pending(self.before, self.after)
        self.assertEqual(old, self.snapshot())

    def test_claim_is_never_displaced(self):
        self.q.finish(self.active,'succeeded','test',0)
        self.assertEqual(self.q.claim_next()['id'], self.a)
        old = self.snapshot()
        with self.assertRaises(store.QueueError):
            self.q.order_pending(self.before, self.after)
        self.assertEqual(old, self.snapshot())

    def test_racing_orders_only_one_commits(self):
        old = self.snapshot()
        def try_move(order):
            try:
                self.q.order_pending(self.before, order)
            except store.QueueError:
                return None
            return order
        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = [v for v in pool.map(try_move, [self.after,self.before[::-1]]) if v]
        self.assertEqual(len(accepted), 1)
        self.check_only_order(old, accepted[0])

    def test_error_rolls_back_all_positions_and_events(self):
        old = self.snapshot()
        with patch.object(self.q, 'event', side_effect=RuntimeError('simulated write failure')):
            with self.assertRaises(RuntimeError):
                self.q.order_pending(self.before,self.after)
        self.assertEqual(old, self.snapshot())
        with self.q.connect() as c:
            self.assertEqual(c.execute("SELECT count(*) FROM events WHERE kind='reordered'").fetchone()[0],0)
