"""Strict weight bridge loading RLinf PPO (PEFT LoRA) or GRPO (full VLA) checkpoints into ActorCritic.

Enables apples-to-apples unified frozen evaluation inside weaver_spatial_p0_eval.py
so AcceRL native checkpoints, RLinf PPO checkpoints, RLinf GRPO checkpoints, and
their shared Public SFT P0 baseline are evaluated by the exact same evaluator binary,
preprocessing, action decoding, MuJoCo 3.3.7 engine, NVIDIA EGL renderer, and Stage 1C
initial-state/seed panel.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _detect_rlinf_format(keys) -> str:
    has_peft_prefix = any(k.startswith("base_model.model.") for k in keys)
    has_lora = any(".lora_A.default.weight" in k or ".lora_B.default.weight" in k for k in keys)
    if has_peft_prefix or has_lora:
        return "rlinf_peft_lora"
    return "rlinf_full_vla"


def merge_rlinf_vla_state_dict(
    raw_state_dict,
    *,
    expected_vla_keys,
    lora_rank: int = 32,
    lora_alpha: int = 32,
    target_dtype: torch.dtype = torch.bfloat16,
):
    """Convert an RLinf actor full_weights.pt state dict into a plain 982-key VLA state dict.

    Supports both:
    - ``rlinf_peft_lora``: PEFT-wrapped LoRA checkpoints (``base_model.model.*`` +
      ``.base_layer.*`` + ``.lora_A.default.weight`` / ``.lora_B.default.weight`` +
      optional ``value_head.*``), merged in FP32 using ``scale = lora_alpha / lora_rank``
      matching ``rlinf/models/__init__.py`` (``lora_alpha = model_cfg.lora_rank``).
    - ``rlinf_full_vla``: Full-parameter checkpoints (e.g. RLinf GRPO) with plain VLA keys
      plus optional ``value_head.*``.
    """
    if type(lora_rank) is not int or lora_rank < 1:
        raise ValueError(f"lora_rank must be a positive integer, got {lora_rank!r}")
    if type(lora_alpha) is not int or lora_alpha < 1:
        raise ValueError(f"lora_alpha must be a positive integer, got {lora_alpha!r}")

    expected = set(expected_vla_keys)
    fmt = _detect_rlinf_format(raw_state_dict.keys())
    scale = float(lora_alpha) / float(lora_rank)

    base_tensors = {}
    lora_a = {}
    lora_b = {}
    dropped_value_keys = []

    for raw_key, tensor in raw_state_dict.items():
        key = raw_key[len("base_model.model."):] if raw_key.startswith("base_model.model.") else raw_key
        if key.startswith("value_head."):
            dropped_value_keys.append(key)
            continue
        if key.endswith(".lora_A.default.weight"):
            target_key = key[: -len(".lora_A.default.weight")] + ".weight"
            lora_a[target_key] = tensor
            continue
        if key.endswith(".lora_B.default.weight"):
            target_key = key[: -len(".lora_B.default.weight")] + ".weight"
            lora_b[target_key] = tensor
            continue
        if ".lora_" in key:
            raise ValueError(f"Unsupported LoRA tensor key in RLinf checkpoint: {raw_key!r}")
        if ".base_layer." in key:
            target_key = key.replace(".base_layer.", ".")
        else:
            target_key = key
        if target_key in base_tensors:
            raise ValueError(f"Duplicate mapped VLA key {target_key!r} (from {raw_key!r})")
        base_tensors[target_key] = tensor

    if set(lora_a.keys()) != set(lora_b.keys()):
        missing_a = sorted(set(lora_b) - set(lora_a))
        missing_b = sorted(set(lora_a) - set(lora_b))
        raise ValueError(f"Unpaired LoRA A/B keys: missing_A={missing_a[:5]}, missing_B={missing_b[:5]}")

    if fmt == "rlinf_peft_lora" and not lora_a:
        raise ValueError("Detected PEFT-prefixed RLinf checkpoint without any LoRA A/B tensors")

    extra_lora = sorted(set(lora_a) - set(base_tensors))
    if extra_lora:
        raise ValueError(f"LoRA keys without matching base tensors: {extra_lora[:5]}")

    missing = sorted(expected - set(base_tensors))
    unexpected = sorted(set(base_tensors) - expected)
    if missing or unexpected:
        raise ValueError(
            f"Mapped RLinf VLA keys differ from target model: "
            f"missing={len(missing)} {missing[:5]}, unexpected={len(unexpected)} {unexpected[:5]}"
        )

    merged = {}
    max_delta_abs = 0.0
    nonzero_lora_layers = 0
    for key in sorted(expected):
        base = base_tensors[key]
        if key in lora_a:
            a = lora_a[key]
            b = lora_b[key]
            if a.ndim == 2 and b.ndim == 2:
                if a.shape[0] != lora_rank or b.shape[1] != lora_rank:
                    raise ValueError(
                        f"LoRA rank mismatch at {key}: expected r={lora_rank}, "
                        f"got A={tuple(a.shape)}, B={tuple(b.shape)}"
                    )
                delta = (b.float() @ a.float()) * scale
            elif a.ndim == 4 and b.ndim == 4:
                if a.shape[0] != lora_rank or b.shape[1] != lora_rank or b.shape[2:] != (1, 1):
                    raise ValueError(
                        f"Conv2d LoRA shape mismatch at {key}: expected r={lora_rank}, "
                        f"got A={tuple(a.shape)}, B={tuple(b.shape)}"
                    )
                delta = torch.einsum("orxy,rikl->oikl", b.float(), a.float()) * scale
            else:
                raise ValueError(f"Unsupported LoRA tensor dims at {key}: A={a.ndim}D, B={b.ndim}D")
            if tuple(delta.shape) != tuple(base.shape):
                raise ValueError(f"LoRA delta shape {tuple(delta.shape)} != base shape {tuple(base.shape)} at {key}")
            layer_max = float(delta.abs().max().item())
            if layer_max > 0.0:
                nonzero_lora_layers += 1
            if layer_max > max_delta_abs:
                max_delta_abs = layer_max
            merged[key] = (base.float() + delta).to(dtype=target_dtype)
        else:
            merged[key] = base.to(dtype=target_dtype) if base.is_floating_point() else base.clone()

    audit = {
        "format": fmt,
        "tensor_count": len(merged),
        "merged_lora_layers": len(lora_a),
        "nonzero_lora_layers": nonzero_lora_layers,
        "lora_rank": lora_rank if lora_a else None,
        "lora_alpha": lora_alpha if lora_a else None,
        "lora_scale": scale if lora_a else None,
        "max_lora_delta_abs": max_delta_abs if lora_a else None,
        "dropped_value_head_keys": sorted(dropped_value_keys),
    }
    return merged, audit


def slice_lm_head_for_actor_critic(vla_state_dict, *, action_vocab_start: int, vocab_size: int, n_action_bins: int):
    """Slice full-vocab language_model.lm_head to ActorCritic's [action_vocab_start:vocab_size] bins."""
    if vocab_size - action_vocab_start != n_action_bins:
        raise ValueError(
            f"Inconsistent action vocab slice: [{action_vocab_start}:{vocab_size}] vs n_action_bins={n_action_bins}"
        )
    out = dict(vla_state_dict)
    w_key = "language_model.lm_head.weight"
    if w_key not in out:
        raise ValueError(f"Missing {w_key!r} in VLA state dict")
    w = out[w_key]
    if w.shape[0] < vocab_size:
        raise ValueError(f"lm_head weight rows {w.shape[0]} < vocab_size {vocab_size}")
    out[w_key] = w[action_vocab_start:vocab_size, :].contiguous()
    b_key = "language_model.lm_head.bias"
    if b_key in out and out[b_key] is not None:
        b = out[b_key]
        if b.shape[0] < vocab_size:
            raise ValueError(f"lm_head bias rows {b.shape[0]} < vocab_size {vocab_size}")
        out[b_key] = b[action_vocab_start:vocab_size].contiguous()
    return out


def load_rlinf_weights_into_actor_critic(
    rlinf_weights_path: Path,
    model,
    *,
    lora_rank: int = 32,
    lora_alpha: int = 32,
):
    """Unwrap ActorCritic.vla (if PEFT) and strictly load an RLinf PPO or GRPO full_weights.pt."""
    path = Path(rlinf_weights_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RLinf checkpoint missing: {path}")

    cached_norm_stats = copy.deepcopy(getattr(model.vla, "norm_stats", None))
    if hasattr(model.vla, "merge_and_unload"):
        model.vla = model.vla.merge_and_unload()
        if hasattr(model.vla.config, "tie_word_embeddings"):
            model.vla.config.tie_word_embeddings = False
        if hasattr(model.vla, "tie_weights"):
            model.vla.tie_weights = lambda *a, **k: None
        if cached_norm_stats is not None:
            setattr(model.vla, "norm_stats", cached_norm_stats)

    target_dtype = getattr(model, "model_dtype", torch.bfloat16)
    expected_keys = list(model.vla.state_dict().keys())

    raw_sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Expected state_dict mapping in {path}, got {type(raw_sd).__name__}")

    merged, audit = merge_rlinf_vla_state_dict(
        raw_sd,
        expected_vla_keys=expected_keys,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        target_dtype=target_dtype,
    )
    del raw_sd

    sliced = slice_lm_head_for_actor_critic(
        merged,
        action_vocab_start=int(model.action_vocab_start),
        vocab_size=int(model.vocab_size),
        n_action_bins=int(model.n_action_bins),
    )
    incompatible = model.vla.load_state_dict(sliced, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Non-strict RLinf load into ActorCritic.vla: {incompatible}")
    model.vla.eval()
    model.requires_grad_(False)

    audit["weights_path"] = str(path)
    audit["weights_sha256"] = _file_sha256(path)
    audit["strict"] = True
    audit["loaded_weights"] = True
    audit["lm_head_slice"] = [int(model.action_vocab_start), int(model.vocab_size)]
    return audit


def verify_rlinf_p0_base_parity(rlinf_peft_weights_path: Path, pretrained_checkpoint_dir: Path) -> dict:
    """Prove every frozen base tensor in an RLinf PEFT checkpoint is bit-identical to Public SFT P0."""
    from safetensors import safe_open

    ckpt_dir = Path(pretrained_checkpoint_dir).resolve()
    index_path = ckpt_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_bytes())["weight_map"]
    raw_sd = torch.load(Path(rlinf_peft_weights_path).resolve(), map_location="cpu", weights_only=True, mmap=True)

    checked = 0
    mismatched = []
    by_file = {}
    for key, filename in weight_map.items():
        by_file.setdefault(filename, []).append(key)

    for filename in sorted(by_file):
        with safe_open(ckpt_dir / filename, framework="pt", device="cpu") as shard:
            for key in sorted(by_file[filename]):
                base_layer_key = None
                if "." in key:
                    stem, leaf = key.rsplit(".", 1)
                    base_layer_key = f"base_model.model.{stem}.base_layer.{leaf}"
                plain_key = f"base_model.model.{key}"
                if base_layer_key and base_layer_key in raw_sd:
                    rlinf_t = raw_sd[base_layer_key]
                elif plain_key in raw_sd:
                    rlinf_t = raw_sd[plain_key]
                else:
                    mismatched.append((key, "missing_in_rlinf"))
                    continue
                sft_t = shard.get_tensor(key)
                if not torch.equal(sft_t.to(rlinf_t.dtype), rlinf_t):
                    mismatched.append((key, "value_mismatch"))
                checked += 1

    if mismatched:
        raise ValueError(f"RLinf PEFT base tensors differ from Public SFT P0: {mismatched[:5]}")
    return {
        "bit_exact_p0_base_parity": True,
        "checked_tensors": checked,
        "pretrained_checkpoint": str(ckpt_dir),
        "rlinf_reference_checkpoint": str(Path(rlinf_peft_weights_path).resolve()),
    }
