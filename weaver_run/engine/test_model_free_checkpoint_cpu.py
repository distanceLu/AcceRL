import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from model_free_checkpoint import PeriodicCheckpointWriter
from parallel_checkpoint import _save_weights


class PeriodicCheckpointTests(unittest.TestCase):
    def test_private_snapshot_is_written_once_and_survives_final_replace(self):
        started, allowed = threading.Event(), threading.Event()
        def save(components, directory, *, reason, metadata, active_kinds):
            started.set()
            if not allowed.wait(5):
                raise TimeoutError("expected training to continue during disk write")
            return _save_weights({"policy": components["policy"]["model"]}, 4, {"policy": 25},
                                 directory, reason=reason, metadata=metadata, torch_module=torch)

        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "checkpoints"
            weight = torch.tensor([25.0])
            components = {"policy": {"policy_step": 25, "model": {"state_dict": {"w": weight}}}}
            meta = {"run_id": "mine", "nested": [25]}
            writer = PeriodicCheckpointWriter(directory, save)
            try:
                writer.submit(components, meta)
                self.assertTrue(started.wait(5))
                self.assertIsNone(writer.poll())
                weight.fill_(50)
                meta["nested"][0] = 50
            finally:
                allowed.set()
                receipt = writer.close()
            archive = Path(receipt["archive"])
            for name in ("manifest.json", "latest_weights.pt"):
                self.assertTrue(os.path.samefile(directory / name, archive / name))
            self.assertEqual(archive.name, "P000025")
            result = torch.load(archive / "latest_weights.pt", weights_only=True)
            self.assertEqual(result["models"]["policy"]["state_dict"]["w"].item(), 25)
            self.assertEqual(result["manifest"]["metadata"]["nested"], [25])
            _save_weights({"policy": components["policy"]["model"]}, 4, {"policy": 50},
                          directory, reason="final", metadata=meta, torch_module=torch)
            self.assertEqual(json.loads((archive / "manifest.json").read_bytes())["reason"], "periodic")
            self.assertEqual(json.loads((directory / "manifest.json").read_bytes())["reason"], "final")
            self.assertFalse(os.path.samefile(directory / "latest_weights.pt", archive / "latest_weights.pt"))

    def test_archive_failure_propagates_before_next_save_without_exposing_a_partial_pair(self):
        def save(components, directory, *, reason, metadata, active_kinds):
            return _save_weights({"policy": components["policy"]["model"]}, 4, {"policy": 25},
                                 directory, reason=reason, metadata=metadata, torch_module=torch)
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "checkpoints"
            writer = PeriodicCheckpointWriter(directory, save)
            data = {"policy": {"policy_step": 25, "model": {"state_dict": {"w": torch.zeros(2)}}}}
            with patch("os.link", side_effect=OSError("no links")):
                writer.submit(data, {"run_id": "mine"})
                with self.assertRaisesRegex(OSError, "no links"):
                    writer.close()
            self.assertFalse((directory.parent / "checkpoints_by_step/P000025").exists())
            self.assertTrue((directory / "latest_weights.pt").is_file())

    def test_a_second_submit_returns_the_previous_unpolled_receipt(self):
        def save(components, directory, *, reason, metadata, active_kinds):
            policy = components["policy"]
            return _save_weights({"policy": policy["model"]}, 4, {"policy": policy["policy_step"]},
                                 directory, reason=reason, metadata=metadata, torch_module=torch)
        with tempfile.TemporaryDirectory() as path:
            writer = PeriodicCheckpointWriter(Path(path)/"checkpoints", save)
            policy = {"policy_step": 25, "model": {"state_dict": {"w": torch.ones(1)}}}
            try:
                self.assertIsNone(writer.submit({"policy": policy}, {"run_id": "mine"}))
                policy["policy_step"] = 50
                previous = writer.submit({"policy": policy}, {"run_id": "mine"})
                self.assertEqual(previous["policy_step"], 25)
                self.assertTrue((Path(previous["archive"])/"latest_weights.pt").is_file())
            finally:
                last = writer.close()
            self.assertEqual(last["policy_step"], 50)
