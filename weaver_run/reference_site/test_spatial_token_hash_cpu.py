"""CPU regressions for absolute RLinf IDs and local AcceRL action IDs."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / 'engine')]
from weaver_run.reference_site import rlinf_spatial_eval as ev
from weaver_run.reference_site import unified_spatial_eval as unified


LOCAL = 'action_tokens_local_i64le_sha256'


def digest(*chunks):
    return hashlib.sha256(b''.join(struct.pack('<56q', *x.ravel()) for x in chunks)).hexdigest()


class TokenHashTests(unittest.TestCase):
    def test_episode_absolute_and_relative_match_only_after_normalization(self):
        from test_periodic_fixed_eval_cpu import TinyEnv
        case = ev.reference_cases(['greedy'], all_spatial_tasks=True)[0]
        # Exercise both ends of the action vocabulary and a partial final chunk.
        relative = np.arange(56, dtype='<i8').reshape(1, 56)
        relative[0, -1] = 255
        absolute = (relative + 31744).reshape(8, 7)

        def play(ids):
            original = ids.copy()
            row = ev.run_case(TinyEnv(success_at=9), None, case, time.monotonic() + 120, device='cpu',
                              action_fn=lambda *_: (np.zeros((8, 7)), ids))
            self.assertEqual(row['steps'], 9)
            self.assertEqual(row['action_tokens_sha256'], hashlib.sha256(original.tobytes() * 2).hexdigest())
            np.testing.assert_array_equal(ids, original)
            return row

        a, b = play(absolute), play(relative)
        self.assertNotEqual(a['action_tokens_sha256'], b['action_tokens_sha256'])
        self.assertEqual(a[LOCAL], digest(relative, relative))
        self.assertEqual(a[LOCAL], b[LOCAL])
        self.assertEqual(play(absolute.astype('>i4'))[LOCAL], b[LOCAL])
        for invalid in (np.array([1]), relative.astype('f4'), relative + 256, absolute + 1):
            with self.subTest(invalid=invalid.dtype):
                self.assertNotIn(LOCAL, play(invalid))

    def test_batched_hash_tracks_original_slot_and_rejects_mixed_chunks(self):
        cases = [dict(action_seed=3, deterministic=True, pair_id=str(i)) for i in range(3)]

        class Pool:
            def reset_batch(self, *args):
                return [(i, dict(initial_state_hash=str(i), reset_env_steps=10), 't', None)
                        for i in range(3)]

            def step_batch(self, slots, actions, deadline):
                return [(None, dict(steps=8, episode_return=1, success=True, termination='success'))
                        if i == 0 or len(slots) < 3 else (i, None) for i in slots]

        def act(model, obs, *args):
            # Slot 2 deliberately switches numbering schemes midway.
            x = [i + (31744 if i != 2 or len(obs) == 3 else 0) for i in obs]
            return np.zeros((len(x), 8, 7)), np.asarray(x, dtype='<i8')[:, None, None] * np.ones((1, 8, 7), dtype='<i8')

        rows, _ = ev.run_cases_batched(Pool(), None, cases, time.monotonic() + 120, device='cpu',
                                       action_batch_fn=act)
        ones = np.ones(56, dtype='<i8')
        self.assertEqual(rows[0][LOCAL], digest(ones * 0))
        self.assertEqual(rows[1][LOCAL], digest(ones, ones))
        self.assertNotIn(LOCAL, rows[2])
        self.assertEqual(rows[2]['action_tokens_sha256'], digest(ones * 31746, ones * 2))

    def test_legacy_rlinf_is_unknown_even_if_raw_hashes_happen_to_match(self):
        rows = [dict(pair_id=str(i), mode='greedy', success=bool(i), action_tokens_sha256='a' * 64)
                for i in range(2)]
        new = [dict(r, **{LOCAL: 'b' * 64}) for r in rows]
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'frozen_final_rlinf_full.json'

            def score(original, current, kind='rlinf'):
                path.write_text(json.dumps({'rows': original}))
                return unified._repeatability_vs_original(current, str(path), kind=kind)

            for orig, curr in [(rows, new), (new, rows), ([new[0], rows[1]], new)]:
                status = score(orig, curr)
                self.assertIsNone(status['exact_greedy_token_matches'])
                self.assertFalse(status['greedy_token_hashes_comparable'])
                self.assertEqual((status['original_greedy_wins'], status['unified_greedy_wins']), (1, 1))
            alt = [dict(r, action_tokens_sha256='c' * 64) for r in new]
            self.assertEqual(score(new, alt)['exact_greedy_token_matches'], 2)
            changed = [dict(r, **{LOCAL: 'd' * 64}) for r in new]
            mismatch = score(new, changed)
            self.assertTrue(mismatch['greedy_token_hashes_comparable'])
            self.assertEqual(mismatch['exact_greedy_token_matches'], 0)
            self.assertEqual(score(rows, new, 'accerl')['exact_greedy_token_matches'], 2)
            self.assertIsNone(score(new, new[:1]))


if __name__ == '__main__':
    unittest.main()
