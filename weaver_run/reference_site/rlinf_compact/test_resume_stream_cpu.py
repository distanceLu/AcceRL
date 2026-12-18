"""CPU-only replay of the fixed Spatial reset stream and its group receipts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from . import resume_stream as stream


def env_type():
    # The pinned constructor draws once before deriving task IDs. Every
    # finish_rollout, including the last one in a run, draws the next wave.
    class Env:
        def __init__(self, seed, rank, *, evaluation=False, **changes):
            self.cfg = SimpleNamespace(seed=seed, task_suite_name='libero_spatial',
                                       use_ordered_reset_state_ids=False, rollout_epoch=16)
            self.is_eval = evaluation
            self.seed, self.seed_offset = seed + rank, rank
            self._generator = np.random.default_rng(self.seed)
            self.total_num_processes, self.num_envs = 4, 16
            self.num_group, self.group_size = 2, 8
            self.total_num_group_envs, self.trial_id_bins = 500, [50]*10
            self.specific_reset_id = self._valid_reset_state_ids = None
            self.use_fixed_reset_state_ids, self.auto_reset = True, False
            vars(self).update(changes)
            self.update_reset_state_ids()
            self.initial_ids = self.reset_state_ids.copy()

        def _get_random_reset_state_ids(self, count):
            return self._generator.integers(0, self.total_num_group_envs, size=(count,))

        def update_reset_state_ids(self):
            self.reset_state_ids = self._get_random_reset_state_ids(self.num_group).repeat(8)

    return Env


def emit(root, seed, start, n=2):
    folder = root/'groups'
    folder.mkdir(exist_ok=True)
    for rank in range(4):
        # Generate an independent, uninterrupted reference from the branch point.
        ids = np.random.default_rng(seed + rank).integers(0, 500, size=(start+n-7, 16, 2))
        with (folder/f'env{rank}.jsonl').open('w', encoding='utf-8') as out:
            for cycle, waves in enumerate(ids[-n:], 1):
                for wave, pair in enumerate(waves):
                    for group, value in enumerate(pair):
                        task, trial = divmod(int(value), 50)
                        out.write(json.dumps(dict(event='group', rank=rank, seed=seed+rank,
                                                  cycle=cycle, wave=wave, group=group,
                                                  task_id=task, trial_id=trial))+'\n')
    return [dict(step=start+i+1) for i in range(n)]


class ResumeStream(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_restart_matches_uninterrupted_at_every_wave(self):
        for seed in (401, 503, 607):
            live = [env_type()(seed, r) for r in range(4)]
            for start in (7, 9, 11, 13):
                cls = env_type()
                stream.install(cls, seed, start)
                for rank, original in enumerate(live):
                    resumed = cls(seed, rank)
                    self.assertEqual(resumed.initial_ids.tolist(), original.reset_state_ids.tolist())
                    for _ in range(32):
                        original.update_reset_state_ids()
                        resumed.update_reset_state_ids()
                        self.assertEqual(resumed.reset_state_ids.tolist(), original.reset_state_ids.tolist())
                    self.assertEqual(resumed._generator.bit_generator.state, original._generator.bit_generator.state)

    def test_known_401_reset_ids_and_evaluation(self):
        cls = env_type()
        stream.install(cls, 401, 9)
        self.assertEqual(cls(401, 0).initial_ids[::8].tolist(), [226, 83])
        self.assertEqual(cls(401, 0, evaluation=True).initial_ids[::8].tolist(), [214, 346])
        with self.assertRaises(ValueError):
            stream.install(cls, 401, 11)
        for changes in (dict(auto_reset=True), dict(num_group=1), dict(specific_reset_id=0),
                        dict(trial_id_bins=[51]*10), dict(use_fixed_reset_state_ids=False)):
            with self.assertRaises(ValueError):
                cls(401, 0, **changes)
        with self.assertRaises(ValueError):
            cls(503, 0)
        for seed, start in ((True, 7), (0, 7), (401, 6), (401, 9.0)):
            with self.assertRaises(ValueError):
                stream.install(env_type(), seed, start)

    def test_receipts_link_adjacent_jobs_and_allow_natural_repeats(self):
        history = []
        for start in (7, 9, 11, 13):
            steps = emit(self.root, 401, start)
            report = stream.evidence(self.root, steps, 401, start)
            json.dumps(report, allow_nan=False)
            self.assertTrue(report['valid'], report)
            self.assertEqual(report['previous_schedule_sha256'], history)
            self.assertEqual(report['skipped_waves_per_rank'], (start-7)*16)
            self.assertEqual(report['groups'], 256)
            self.assertTrue(report['no_replayed_rank_cycles'])
            history.extend(c['schedule_sha256'] for c in report['cycles'])
        self.assertEqual(len(set(history)), 8)

    def test_replayed_or_incomplete_receipts_are_rejected(self):
        bad = lambda: stream.evidence(self.root, [dict(step=10), dict(step=11)], 401, 9)
        emit(self.root, 401, 7)
        self.assertFalse(bad()['valid'])  # Restarted at the first wave.
        steps = emit(self.root, 401, 9)
        self.assertFalse(stream.evidence(self.root, steps[::-1], 401, 9)['valid'])
        self.assertFalse(stream.evidence(self.root, steps, 503, 9)['valid'])
        path = self.root/'groups/env2.jsonl'
        rows = path.read_text(encoding='utf-8').splitlines()
        for field in ('rank', 'wave', 'group', 'cycle', 'task_id', 'trial_id', 'seed'):
            row = json.loads(rows[32])
            row[field] += 1
            path.write_text('\n'.join(rows[:32]+[json.dumps(row)]+rows[33:]), encoding='utf-8')
            self.assertFalse(bad()['valid'], field)
        path.write_text('\n'.join(rows[:-1]), encoding='utf-8')
        self.assertFalse(bad()['valid'])
        path.unlink()
        self.assertFalse(bad()['valid'])


if __name__ == '__main__':
    unittest.main()
