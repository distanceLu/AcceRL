import unittest

from model_free_inference_demand import Request, opportunities, read_lengths, sample_hardware


class DemandTest(unittest.TestCase):
    def test_pending_peer_is_same_replica_shape_version_and_independent_worker(self):
        ms = 1_000_000
        def req(worker, length, submitted, enqueued, dispatch, version=0):
            return Request(worker, length, version, submitted*ms, enqueued*ms, dispatch*ms)
        rows = [
            req("a", 90, 0, 1, 10), req("b", 90, 8, 11, 20),
            req("c", 88, 7, 8, 19), req("d", 90, 9, 9, 21, 1),
        ]
        x = opportunities(rows, "enqueued", 0)
        self.assertEqual((x["anchors"], x["b2"], x["b4"]), (4, 0, 0))
        self.assertEqual(opportunities(rows, "submitted", 0)["b2"], 1)
        self.assertEqual(opportunities(rows, "enqueued", 2)["b2"], 1)
        same_worker = [req("a", 90, 0, 1, 10), req("a", 90, 5, 5, 11)]
        self.assertEqual(opportunities(same_worker, "enqueued", 0)["b2"], 0)

    def test_missing_shape_is_unknown_and_the_denominator_is_visible(self):
        rows = [Request("a", None, 1, 0, 1, 2), Request("b", 87, 1, 0, 1, 3)]
        self.assertEqual(opportunities(rows, "enqueued", 0)["anchors"], 1)
        self.assertEqual(opportunities(rows, "enqueued", 0)["b2"], 0)
        self.assertEqual(read_lengths("92,90,87,88,93,89,89,88,88,88")[1], 90)
        with self.assertRaises(ValueError):
            read_lengths("92,90")

    def test_hardware_samples_apply_only_to_measured_service_intervals(self):
        rows = [(10, 4, 80, 300, 3000, 5), (20, 4, 95, 650, 3000, 11),
                (21, 5, None, 450, None, None)]
        hardware = sample_hardware(rows, {4: [(5, 15)]})
        self.assertEqual(hardware[4]["service"]["sample_ticks"], 1)
        self.assertEqual(hardware[4]["service"]["power_w"]["p50"], 80)
        self.assertEqual(hardware[4]["all"]["power_w"]["p50"], 87.5)
        self.assertIsNone(hardware[5]["service"]["power_w"]["p50"])


if __name__ == "__main__":
    unittest.main()
