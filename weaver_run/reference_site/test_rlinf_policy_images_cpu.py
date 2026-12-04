import unittest
from unittest.mock import patch

from weaver_run.reference_site.rlinf_counters import policy_images


class InputAdapterTests(unittest.TestCase):
    def test_only_adapts_raw_policy_input_and_preserves_replay(self):
        class Policy:
            def predict_action_batch(self, *args, env_obs=None, **kwargs):
                return env_obs, kwargs

        raw = {"main_images": object(), "wrist_images": object(), "states": object()}
        adapted = object()
        policy_images.adapt_policy(Policy)
        with patch.object(policy_images, "process_main_images", return_value=adapted) as transform:
            output, options = Policy().predict_action_batch(env_obs=raw, do_sample=True)
            self.assertIs(output["main_images"], adapted)
            self.assertIs(output["wrist_images"], raw["wrist_images"])
            self.assertIs(output["states"], raw["states"])
            self.assertIsNot(output["main_images"], raw["main_images"])
            self.assertTrue(options["do_sample"])
            self.assertEqual(Policy().predict_action_batch(pixel_values="stored"), (None, {"pixel_values": "stored"}))
            transform.assert_called_once_with(raw["main_images"])
