"""Apply WEAVER's observation transform once, at RLinf's raw-image policy entry."""
import functools
import importlib.util
import json
import os
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _image_utils():
    import tensorflow as tf

    # Ray's rollout actor shares its card with PyTorch. Image operations stay on CPU.
    tf.config.set_visible_devices([], "GPU")
    path = Path(__file__).resolve().parents[3] / "experiments/robot/openvla_image_utils.py"
    spec = importlib.util.spec_from_file_location("weaver_policy_image_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def _record_activation():
    directory = os.environ.get("ACCERL_ROLLOUT_COUNTER_DIR")
    if directory:
        receipt = Path(directory) / f"policy_images_{os.getpid()}.json"
        receipt.write_text(json.dumps({"pid": os.getpid(), "transform": "weaver_resize_jpeg_crop_0.9",
                                       "tensorflow_device": "CPU"}), encoding="utf-8")


def process_main_images(images):
    import numpy as np
    import torch

    if not isinstance(images, torch.Tensor) or images.dtype != torch.uint8 or images.shape[-1] != 3:
        raise ValueError("Expected RLinf LIBERO uint8 RGB observations")
    if images.ndim != 4 and not (images.ndim == 5 and images.shape[1] == 1):
        raise ValueError(f"Expected one main camera per observation, got {images.shape}")
    utils = _image_utils()
    flat_rgb = images.detach().reshape(-1, *images.shape[-3:]).cpu().numpy()
    with utils.tf.device("/CPU:0"):
        resized = [np.asarray(utils.center_crop_image(utils.resize_image_for_policy(img, (224, 224))))
                   for img in flat_rgb]
    _record_activation()
    return torch.from_numpy(np.stack(resized)).reshape(*images.shape[:-3], 224, 224, 3).to(images.device)


def adapt_policy(cls):
    original = cls.predict_action_batch

    @functools.wraps(original)
    def predict(self, *args, **kwargs):
        env_obs = kwargs.get("env_obs") if len(args) <= 3 else args[3]
        if env_obs is not None:
            transformed = {**env_obs, "main_images": process_main_images(env_obs["main_images"])}
            if len(args) <= 3:
                kwargs["env_obs"] = transformed
            else:
                args = (*args[:3], transformed, *args[4:])
        return original(self, *args, **kwargs)

    cls.predict_action_batch = predict
