import unittest

from model_free_critical_path import update_path, what_if


class CriticalPathTest(unittest.TestCase):
    def test_parallel_ranks_and_overlapping_waits(self):
        second = 10**9
        def step(late):
            return update_path(2, 0, second, 0.5, {r: (2*second, (late if r == 2 else 5)*second)
                                                   for r in range(4)}, (late+1)*second, (late+2)*second)
        slow, regular = step(8), step(5)
        self.assertEqual(slow['last_rank'], 2)
        self.assertEqual(sum(slow['serial_s'].values()), 10)
        self.assertEqual(slow['shortage_wait_s'], 0.5)
        self.assertEqual(what_if([regular, regular, slow])['replace_last_rank_duration_with_own_p50_s'], 3)
        with self.assertRaises(ValueError):
            update_path(2, 0, second, 0, {0: (second, 2*second)}, 2*second, 3*second)

