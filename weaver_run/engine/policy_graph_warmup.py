"""Generate public-task graph shapes through the real collector's input path."""
import random

import numpy as np
import torch


def make_warmup_requests(cfg, processor, dtype, suite, task_ids, image_size, prepare):
    if cfg.use_proprio or cfg.num_images_in_input not in (1, 2):
        return []
    blank = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    observation = {"full_image": blank}
    if cfg.num_images_in_input == 2:
        observation["wrist_image"] = blank
    requests = {}
    numpy_rng, random_rng = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            for task_id in task_ids:
                text = suite.get_task(task_id).language
                row = dict(prepare(cfg, processor, observation, text, dtype))
                geometry = tuple((name, tuple(value.shape), value.dtype) for name, value in sorted(row.items())
                                 if torch.is_tensor(value))
                requests.setdefault(geometry, row)
    finally:
        np.random.set_state(numpy_rng)
        random.setstate(random_rng)
    return list(requests.values())
