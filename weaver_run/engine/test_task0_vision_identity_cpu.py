import copy
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from weaver_run.engine.task0_vision_identity import verify_shared_vision


WEIGHT = "vla.base_model.model.vision_backbone.adapter"


def payload():
    args = dict(benchmark="libero_spatial", pretrained_checkpoint="/base", checkpoint2="/p0",
                num_images_in_input=2, use_bf16=True)
    state = {WEIGHT: torch.tensor([0.], dtype=torch.bfloat16), "vla.projector.weight": torch.ones(1)}
    return dict(manifest={"metadata": {"args": args}}, models={"policy": {"state_dict": state, "trainable_names": list(state)}})


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("nonpersistent", torch.ones(1), persistent=False)
        self.num_images_in_input = 2
        self.use_fused_vision_backbone = True

    def get_num_patches(self):
        return 256


class ImageProcessor:
    def to_dict(self):
        return {"means": [0.5], "interpolation": "bicubic"}


def model():
    cfg = SimpleNamespace(num_images_in_input=2, center_crop=True, use_film=False)
    return SimpleNamespace(vla=SimpleNamespace(vision_backbone=Tower().eval()), cfg=cfg, model_dtype=torch.bfloat16,
                           processor=SimpleNamespace(image_processor=ImageProcessor()))


class SharedVisionTests(unittest.TestCase):
    def test_preflight_is_bitwise_and_independent_of_projector(self):
        a, b = payload(), payload()
        b["models"]["policy"]["state_dict"]["vla.projector.weight"].add_(2)
        result = verify_shared_vision(a, b)
        self.assertFalse(result["runtime_verified"])
        self.assertEqual((result["vision_tensors"], result["vision_bytes"]), (1, 2))
        b["models"]["policy"]["state_dict"][WEIGHT].neg_()
        with self.assertRaisesRegex(ValueError, "tensor"):
            verify_shared_vision(a, b)

    def test_missing_visual_state_and_base_mismatch(self):
        a, b = payload(), payload()
        b["manifest"]["metadata"]["args"]["pretrained_checkpoint"] = "/other"
        with self.assertRaises(ValueError):
            verify_shared_vision(a, b)
        for data in (a,b):
            del data["models"]["policy"]["state_dict"][WEIGHT]
        with self.assertRaises(ValueError):
            verify_shared_vision(a, a)

    def test_runtime_checks_full_backbone_buffers_freeze_and_transform(self):
        a, b = payload(), payload()
        s = model()
        def check(t):
            return verify_shared_vision(a, b, student_model=s, teacher_model=t)
        self.assertTrue(check(copy.deepcopy(s))["runtime_verified"])
        for change in (lambda t: t.vla.vision_backbone.nonpersistent.zero_(),
                       lambda t: t.vla.vision_backbone.train(),
                       lambda t: t.vla.vision_backbone.adapter.requires_grad_(True),
                       lambda t: setattr(t.cfg, "center_crop", False),
                       lambda t: setattr(t, "model_dtype", torch.float32)):
            t = copy.deepcopy(s)
            change(t)
            with self.assertRaises(ValueError):
                check(t)


if __name__ == "__main__":
    unittest.main()
