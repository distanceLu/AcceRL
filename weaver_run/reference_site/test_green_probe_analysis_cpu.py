"""Synthetic records test the analyzer only. No CUDA or job submission."""
import unittest
from weaver_run.reference_site.green_probe_analysis import CASES, summarize_graph
from weaver_run.reference_site.green_probe_analysis import PAIRS, ROLES, expected, summarize_pairs


def records(route='capture'):
    lanes = {'small': [3, 5], 'large': [6, 7, 12, 18], 'full': [3, 5, 6, 7, 12, 18]}
    rows = []
    for rep in range(5):
        for phase, (src, dst) in CASES.items():
            lane = src if src and route == 'capture' else dst
            t = 10 * (len(rows)+1)
            rows.append(dict(pid=911, uuid='uuid-1', role='infer', device=0, device_sms=6, visible_sms=6,
                             green=dst != 'full', target_sms=len(lanes[dst]), checksum=781,
                             smids=lanes[lane][:], repeat=rep, phase=phase, migrations=0,
                             start_ns=t, end_ns=t+4, host_start_ns=t+2, host_end_ns=t+9))
    return rows


class GraphTests(unittest.TestCase):
    def test_capture(self):
        result = summarize_graph(records())
        self.assertEqual(result['verdict'], 'follows_capture')
        self.assertEqual(result['cases']['graph_full_to_small']['capture_matches'], 5)
        self.assertEqual(result['cases']['graph_full_to_small']['launch_matches'], 0)

    def test_launch(self):
        self.assertEqual(summarize_graph(records('launch'))['verdict'], 'follows_launch')

    def test_mixed_even_on_equal_sm_count(self):
        rows = records()
        next(x for x in rows if x['phase'] == 'graph_small_to_large')['smids'] = [5, 7]
        self.assertEqual(summarize_graph(rows)['verdict'], 'mixed_or_other')

    def test_inconclusive(self):
        for phase in ('direct_small', 'graph_large_to_large'):
            rows = records()
            next(x for x in rows if x['phase'] == phase)['smids'] = [3, 6]
            self.assertEqual(summarize_graph(rows)['verdict'], 'inconclusive')
        rows = records()
        rows[-1]['migrations'] = 1
        self.assertEqual(summarize_graph(rows)['verdict'], 'inconclusive')

    def test_reject_stale_mixed_or_repeated_records(self):
        original = records()
        for invalid in [original[:-1], original+[original[0]]]:
            with self.assertRaises(ValueError):
                summarize_graph(invalid)
        for key, value in [('pid', 1234), ('checksum', 22), ('uuid', 'other'), ('smids', [4, 4]),
                           ('start_ns', 1), ('host_start_ns', 1), ('visible_sms', 0)]:
            rows = records()
            rows[-1][key] = value
            with self.assertRaises(ValueError):
                summarize_graph(rows)


class PairedTests(unittest.TestCase):
    @staticmethod
    def rows():
        data = []
        for phase in PAIRS:
            for i in range(6):
                for pid, role in enumerate(ROLES, 1):
                    part, blocks = expected(phase, role)
                    sms = {'full':78, 'large':62}.get(part, 16)
                    data.append(dict(phase=phase, repeat=i, pid=pid, role=role, blocks=blocks, partition=part,
                                     smids=list(range(sms)), uuid='test', device=0, device_sms=78, target_sms=sms,
                                     start_ns=pid, end_ns=pid+10000, host_start_ns=pid, host_end_ns=pid+20000,
                                     checksum=blocks+pid, active_10us_bins=[1, 2], green=part!='full'))
        return data

    def test_totals(self):
        result = summarize_pairs(self.rows())
        self.assertEqual(result['rows'], 144)
        self.assertAlmostEqual(result['device_ms']['median_total']['dynamic'], .020002)
        self.assertEqual(result['physical_id_overlap'], 'unknown')

    def test_expected_mapping(self):
        self.assertEqual(expected('split_ba', 'infer'), ('a', 8192))
        self.assertEqual(expected('dynamic_infer', 'infer'), ('large', 32768))
        self.assertEqual(expected('static_train_infer', 'infer'), ('small', 32768))

    def test_pairing(self):
        data = self.rows()
        for bad in [data[:-1], data + data[:1]]:
            with self.assertRaises(ValueError):
                summarize_pairs(bad)
        for key, val in [('partition','large'), ('blocks', 0), ('pid',2), ('checksum', 0), ('target_sms', 77)]:
            with self.assertRaises(ValueError):
                summarize_pairs([dict(data[0], **{key:val})] + data[1:])


if __name__ == '__main__':
    unittest.main()
