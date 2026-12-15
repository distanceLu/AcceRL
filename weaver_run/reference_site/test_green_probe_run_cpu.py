import os
from pathlib import Path
import unittest
from unittest.mock import patch

from weaver_run.reference_site import green_probe_run as p


def rows():
    for phase in p.PHASES:
        for i in range(p.REPS):
            for role in p.ROLES:
                small = (phase == 'infer_large') == (role == 'train')
                smids = list(range(78)) if phase == 'full' else list(range(16) if small else range(16, 78))
                yield dict(phase=phase, role=role, repeat=i, green=phase != 'full', start_ns=1, end_ns=40001,
                           target_sms=len(smids), smids=smids, migrations=0, active_10us_bins=[1, 2],
                           host_start_ns=0, host_end_ns=100000, checksum=42)


class GreenProbe(unittest.TestCase):
    def test_disjoint(self):
        r = p.summarize(list(rows()))
        self.assertTrue(r['disjoint_and_saturated'] and r['reversible'] and r['simultaneous_samples'])
        self.assertEqual(r['phases']['full']['union'], 78)

    def test_overlap_is_data(self):
        records = list(rows())
        for r in records:
            if r['phase'] == 'train_large' and r['role'] == 'infer':
                r['smids'] = [17] + r['smids'][1:]
        out = p.summarize(records)
        self.assertEqual(out['phases']['train_large']['common'], [17])
        self.assertFalse(out['disjoint_and_saturated'])
        self.assertFalse(out['reversible'])

    def test_no_time_conflation(self):
        records = list(rows())
        for r in records:
            if r['role'] == 'infer':
                r['active_10us_bins'] = [0, 3]
        self.assertFalse(p.summarize(records)['simultaneous_samples'])

    def test_missing_or_corrupt(self):
        records = list(rows())
        for data in [records[:-1], records + records[:1]]:
            with self.assertRaises(ValueError):
                p.summarize(data)
        for key, val in [('checksum', 0), ('green', True), ('end_ns', 1), ('smids', [0, 0])]:
            with self.assertRaises(ValueError):
                p.summarize([dict(records[0], **{key: val})] + records[1:])

    def test_scope_and_caps(self):
        with patch.dict(os.environ, {'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE': '5',
                                    'CUDA_VISIBLE_DEVICES': '0', 'EXPERIMENT_QUEUE_JOB_ID': 'job'}):
            for mode, (roles, mps, train, infer) in p.MODES.items():
                for role in roles:
                    e = p.environment(Path('/data'), 4, mode, role)
                    self.assertEqual(e['EXPERIMENT_QUEUE_JOB_ID'], 'job')
                    self.assertEqual(e['CUDA_VISIBLE_DEVICES'], p.GPU_UUIDS[0])
                    self.assertEqual(e['CUDA_MPS_PIPE_DIRECTORY'] == p.MPS_PIPE, mps)
                    cap = train if role == 'train' else infer
                    self.assertEqual(e.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'), str(cap) if cap else None)
            with self.assertRaises(ValueError):
                p.environment(Path('/data'), 3, 'two_mps_100', 'infer')
            self.assertEqual(p.environment(Path('/data'))['CUDA_VISIBLE_DEVICES'], '')
