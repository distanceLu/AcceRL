"""Read-only fingerprints for first-action replay. Imported only on traced shards."""
from hashlib import sha256
import json

import numpy as np
import torch


def array_sha256(value):
    """Hash shape, type and row-major bytes, including bfloat16 and scalar tensors."""
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    else:
        value = np.asarray(value)
        if value.dtype.hasobject:
            raise TypeError("Only numeric arrays are supported")
        raw = np.ascontiguousarray(value).view(np.uint8)
    h = sha256(json.dumps([str(value.dtype), list(value.shape)]).encode() + b"\0")
    h.update(memoryview(raw).cast("B"))
    return h.hexdigest()


def model_sha256(model):
    """Include non-persistent buffers. Copy at most one model tensor to CPU at a time."""
    digest = sha256()
    for kind, items in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, value in sorted(items, key=lambda item: item[0]):
            digest.update(json.dumps([kind, name, array_sha256(value)]).encode() + b"\n")
    return digest.hexdigest()


def trace_first_action(model_digest, env, observation, inputs, logits, tokens, actions):
    # LiberoEnvWrapper -> OffScreenRenderEnv -> LIBERO environment. The simulator
    # is still at the post-settling state, before env.step applies any action.
    state = env.env.env.sim.data
    arrays = dict(qpos=state.qpos, qvel=state.qvel, raw_rgb=env.last_full_image,
                  full_image=observation["full_image"], state=observation["state"],
                  pixel_values=inputs["pixel_values"], input_ids=inputs["input_ids"],
                  attention_mask=inputs["attention_mask"], logits=logits, tokens=tokens, actions=actions)
    return dict(model_sha256=model_digest, **{k: array_sha256(v) for k, v in arrays.items()})
