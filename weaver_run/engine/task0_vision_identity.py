"""Prove that a pre-projector feature can be consumed by both Task 0 policies."""
import hashlib
import json

from weaver_run.engine.task0_distill_runtime import vision_parameters


def _equal_tensors(left, right, label):
    import torch

    if not left or left.keys() != right.keys():
        raise ValueError(f"Different or empty {label} tensor names")
    nbytes = 0
    with torch.no_grad():
        for name, a in left.items():
            b = right[name]
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError(f"Incompatible {label} tensor: {name}")
            av = a.detach().contiguous().reshape(-1).view(torch.uint8)
            bv = b.detach().contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(av, bv):
                raise ValueError(f"Different {label} tensor bytes: {name}")
            nbytes += a.numel() * a.element_size()
    return nbytes


def _saved_vision(payload):
    policy = payload["models"]["policy"]
    weights = policy["state_dict"]
    if not vision_parameters(policy["trainable_names"]) <= weights.keys():
        raise ValueError("Missing declared visual checkpoint tensors")
    return {name: weights[name] for name in vision_parameters(weights)}


def _runtime_recipe(model):
    tower = model.vla.vision_backbone
    cfg = model.cfg
    processor = model.processor.image_processor
    image_config = json.dumps(processor.to_dict(), sort_keys=True)
    return dict(dtype=str(model.model_dtype), center_crop=cfg.center_crop, use_film=cfg.use_film,
                num_images=cfg.num_images_in_input, backbone_num_images=tower.num_images_in_input,
                fused=tower.use_fused_vision_backbone, patches=tower.get_num_patches(),
                image_processor=type(processor).__qualname__,
                image_config_sha256=hashlib.sha256(image_config.encode()).hexdigest())


def verify_shared_vision(student_payload, teacher_payload, *, student_model=None, teacher_model=None):
    """CPU admission checks saved visual deltas. On device, also check all base weights and buffers."""
    recipe_keys = ("pretrained_checkpoint", "checkpoint2", "num_images_in_input", "use_bf16", "benchmark")
    args = student_payload["manifest"]["metadata"]["args"]
    other = teacher_payload["manifest"]["metadata"]["args"]
    if any(args[k] != other[k] for k in recipe_keys):
        raise ValueError("Different native vision base, image geometry or precision")
    left = _saved_vision(student_payload)
    nbytes = _equal_tensors(left, _saved_vision(teacher_payload), "saved vision")
    result = dict(vision_tensors=len(left), vision_bytes=nbytes, runtime_verified=False)
    if student_model is None and teacher_model is None:
        return result
    if student_model is None or teacher_model is None:
        raise ValueError("Supply both restored policies to verify runtime vision")

    recipe = _runtime_recipe(student_model)
    if (type(student_model.processor.image_processor) is not type(teacher_model.processor.image_processor)
            or recipe != _runtime_recipe(teacher_model) or recipe["use_film"]
            or recipe["num_images"] != args["num_images_in_input"]
            or recipe["backbone_num_images"] != recipe["num_images"]
            or recipe["dtype"] != ("torch.bfloat16" if args["use_bf16"] else "torch.float32")):
        raise ValueError("Different or unsupported runtime vision precision, processor, or geometry")
    s, t = student_model.vla.vision_backbone, teacher_model.vla.vision_backbone
    sm, tm = dict(s.named_modules()), dict(t.named_modules())
    if sm.keys() != tm.keys() or any(type(m) is not type(tm[k]) for k, m in sm.items()):
        raise ValueError("Different restored vision backbone architecture")
    for name, module in sm.items():
        other_module = tm[name]
        if module.training or other_module.training:
            raise ValueError(f"Vision modules must both be in eval mode: {name}")
        if hasattr(module, "lora_A"):
            for key in ("active_adapters", "disable_adapters", "merged_adapters", "scaling"):
                if getattr(module, key) != getattr(other_module, key):
                    raise ValueError(f"Different active visual adapter configuration: {name}.{key}")
    sp, tp = dict(s.named_parameters()), dict(t.named_parameters())
    if any(p.requires_grad for params in (sp, tp) for p in params.values()):
        raise ValueError("Both visual backbones must be frozen")
    count = _equal_tensors(sp, tp, "restored vision parameter")
    sb, tb = dict(s.named_buffers()), dict(t.named_buffers())
    if sb or tb:
        count += _equal_tensors(sb, tb, "restored vision buffer")
    return dict(result, runtime_verified=True, runtime_parameters=len(sp), runtime_buffers=len(sb),
                runtime_bytes=count, runtime_recipe=recipe)
