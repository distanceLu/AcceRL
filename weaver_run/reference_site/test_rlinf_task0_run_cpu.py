from pathlib import Path
import unittest

from weaver_run.reference_site import rlinf_task0_run as run


class Task0InvocationTest(unittest.TestCase):
    def test_evaluation_runs_both_modes_on_leased_cards_and_checks_actual_endpoint(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = {}
            def evaluate(command, *, env, check):
                mode = command[command.index("--modes") + 1]
                calls[mode] = (command, env["CUDA_VISIBLE_DEVICES"])
                output = Path(command[command.index("--output") + 1])
                output.write_text(json.dumps({"complete": True, "by_mode": {
                    mode: {"episodes": 50, "successes": 20}}}))
            with patch.object(run.subprocess, "run", side_effect=evaluate):
                metrics = run.evaluate_checkpoint(root, 0)
                self.assertEqual(metrics["greedy"]["successes"], 20)
                self.assertNotEqual(calls["greedy"][1], calls["stochastic"][1])
                self.assertNotIn("--weights", calls["greedy"][0])
                with self.assertRaises(FileNotFoundError):
                    run.evaluate_checkpoint(root, 112)
                final = run.final_checkpoint(root)
                final.parent.mkdir(parents=True)
                final.write_bytes(b"checkpoint")
                run.evaluate_checkpoint(root, 112)
                self.assertIn(str(final), calls["stochastic"][0])

    def test_ray_address_must_bind_on_the_private_loopback(self):
        run.verify_private_ray_address('127.0.0.1')
        with self.assertRaisesRegex(ValueError, 'loopback'):
            run.verify_private_ray_address('192.0.2.3')

    def test_physical_cards_remap_once_inside_namespace(self):
        labels = [f"{i}, {uuid}" for i, uuid in enumerate(run.GPU_UUIDS)]
        run.check_card_order("\n".join(labels))
        with self.assertRaises(ValueError):
            run.check_card_order("\n".join(labels[:-1]))
        with self.assertRaises(ValueError):
            run.check_card_order("\n".join(reversed(labels)))

    def test_driver_launch_is_isolated_from_host_ray_and_other_cards(self):
        from unittest.mock import patch
        drm = [f'/dev/dri/{name}' for name in ('card5', 'renderD132', 'card6', 'renderD133',
                                                 'card7', 'renderD134', 'card8', 'renderD135')]
        with patch.object(Path, "exists", return_value=True), patch.object(run, 'leased_drm_nodes', return_value=drm):
            args = run.namespace_argv(Path("/mnt/data/lcx1/example"), enable_gpu=True)
            cpu_args = run.namespace_argv(Path("/mnt/data/lcx1/example"), enable_gpu=False)
        self.assertIn("--unshare-net", args)
        self.assertIn("--unshare-pid", args)
        for namespace in (args, cpu_args):
            self.assertIn('--unshare-uts', namespace)
            self.assertEqual(namespace[namespace.index('--hostname') + 1], 'localhost')
        self.assertNotIn("/dev/nvidia3", args)
        self.assertNotIn('/dev/dri/card4', args)
        for node in drm:
            self.assertIn(node, args)
            self.assertNotIn(node, cpu_args)
        for i in range(4, 8):
            self.assertIn(f"/dev/nvidia{i}", args)
            self.assertNotIn(f"/dev/nvidia{i}", cpu_args)

    def test_drm_whitelist_uses_pci_identity_and_refuses_incomplete_devices(self):
        pci = {'card1': '0000:08:00.0', 'renderD128': '0000:08:00.0',
               'card5': '0001:09:00.0', 'renderD132': '0001:09:00.0',
               'card6': '0001:7f:00.0', 'renderD133': '0001:7f:00.0',
               'card7': '0001:a3:00.0', 'renderD134': '0001:a3:00.0',
               'card8': '0001:c7:00.0', 'renderD135': '0001:c7:00.0'}
        nodes = run.leased_drm_nodes(pci)
        self.assertEqual(len(nodes), 8)
        self.assertNotIn('/dev/dri/card1', nodes)
        self.assertNotIn('/dev/dri/renderD128', nodes)
        del pci['renderD135']
        with self.assertRaisesRegex(ValueError, '0001:c7:00.0'):
            run.leased_drm_nodes(pci)


if __name__ == "__main__":
    unittest.main()
