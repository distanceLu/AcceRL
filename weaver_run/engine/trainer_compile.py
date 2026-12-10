"""In-place torch.compile for OpenVLA policy trainer blocks.

Compiles Llama decoder layers, ViT vision blocks, and the multimodal projector
in place via ``nn.Module.compile`` so parameter names, buffer names, DeepSpeed
ZeRO-2 gradient hooks, and CUDA IPC weight inventories remain byte-identical.
Variable-batch ``torch.no_grad`` context passes run under ``force_eager`` so
compiled graphs stay specialized for fixed training micro-batches.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import torch


_SITE_CACHE_ROOT = Path("/mnt/data/lcx1/dong/WEAVER/.torch_cache")


def compile_trainer_enabled(env=None) -> bool:
    environ = os.environ if env is None else env
    explicit = environ.get("ACCERL_COMPILE_TRAINER")
    if explicit is not None:
        return explicit == "1"
    return environ.get("ACCERL_FAST_JIT_BOUNDARIES") == "1"


def _compile_device():
    if not torch.cuda.is_available():
        return ("cpu", platform.machine(), torch.backends.cpu.get_cpu_capability())
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    driver = Path("/proc/driver/nvidia/version")
    return (props.name, props.major, props.minor, props.multi_processor_count,
            props.total_memory, driver.read_text() if driver.is_file() else None)


def _shared_compile_dir(cache_root, environ, compile_recipe):
    import torch._inductor.config as config

    if config.freezing or config.fx_graph_remote_cache or config.force_disable_caches:
        return None
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_version = None
    switches = ("ACCERL_FP8_BASE_LINEAR", "ACCERL_FP8_BF16_FORWARD", "ACCERL_BENCHMARK",
                "ACCERL_PRETRAINED_POLICY", "ACCERL_MF_MLP_RECOMPUTE", "ACCERL_MF_H2D_PREFETCH",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    extra_switches = []
    if environ.get("ACCERL_JIT_TRAIN_MICRO"):
        extra_switches.append(("ACCERL_JIT_TRAIN_MICRO", environ["ACCERL_JIT_TRAIN_MICRO"]))
    if environ.get("ACCERL_POLICY_BACKEND") not in (None, "", "zero2"):
        extra_switches.append(("ACCERL_POLICY_BACKEND", environ["ACCERL_POLICY_BACKEND"]))
    extra_switches = tuple(extra_switches)
    signature = (sys.implementation.cache_tag, platform.machine(), str(torch.__version__),
                 torch.version.git_version, torch.version.cuda, triton_version, _compile_device(),
                 compile_recipe, bool(torch.backends.cuda.matmul.allow_tf32),
                 tuple((k, environ.get(k)) for k in switches) + extra_switches)
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    # Native Inductor/Triton build caches contain executable code. Only this user
    # may reuse it; the compilers retain their graph guards, file locks and atomic writes.
    scope = cache_root / "private-model-free-v1"
    for directory in (scope, scope/key):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stat = directory.stat()
        if directory.is_symlink() or (os.name == "posix" and (stat.st_uid != os.getuid() or stat.st_mode & 0o077)):
            raise PermissionError(f"Unsafe ownership or access on compile cache: {directory}")
    return scope/key


def configure_compile_cache(env=None, *, rank=None, compile_recipe=None) -> dict:
    """Place Inductor and Triton caches on the data disk, never /home."""
    environ = os.environ if env is None else env
    managed_site = _SITE_CACHE_ROOT.parent.is_dir() and bool(environ.get("ACCERL_RUN_ID"))
    if managed_site:
        cache_root = _SITE_CACHE_ROOT
    elif environ.get("TORCHINDUCTOR_CACHE_DIR") and environ.get("TRITON_CACHE_DIR"):
        cache_root = Path(environ["TORCHINDUCTOR_CACHE_DIR"]).parent
        if cache_root.parent.name == "private-model-free-v1":
            cache_root = cache_root.parent.parent
    elif _SITE_CACHE_ROOT.parent.is_dir():
        cache_root = _SITE_CACHE_ROOT
    elif environ.get("ACCERL_EXPERIMENT_ROOT"):
        cache_root = Path(environ["ACCERL_EXPERIMENT_ROOT"]).parent / ".torch_cache"
    else:
        cache_root = Path(tempfile.gettempdir()) / "accerl_torch_cache"

    scoped_root = cache_root / f"rank_{rank}" if rank is not None else cache_root
    shared = None
    if environ.get("ACCERL_MODEL_FREE") == "1" and environ.get("ACCERL_MODEL_FREE_OPT") == "1":
        shared = _shared_compile_dir(cache_root, environ, compile_recipe)
    if shared is not None:
        scoped_root = shared
    if managed_site or shared is not None:
        # The submission shell may have set one shared (or home-directory) cache.
        environ["TORCHINDUCTOR_CACHE_DIR"] = str(scoped_root / "inductor")
        environ["TRITON_CACHE_DIR"] = str(scoped_root / "triton")
    inductor_dir = Path(environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(scoped_root / "inductor")))
    triton_dir = Path(environ.setdefault("TRITON_CACHE_DIR", str(scoped_root / "triton")))
    environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    for directory in (inductor_dir, triton_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "shared": shared is not None,
        "inductor_cache_dir": str(inductor_dir),
        "triton_cache_dir": str(triton_dir),
        "fx_graph_cache": environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE", ""),
    }


def eager_inference_context():
    """Avoid recompiling trainer blocks on variable-sized no_grad context calls."""
    compiler = getattr(torch, "compiler", None)
    set_stance = getattr(compiler, "set_stance", None)
    if callable(set_stance):
        return set_stance("force_eager")
    return nullcontext()


def compile_counters():
    """Per-process Dynamo/Inductor counters, sampled around a real training update."""
    from torch._dynamo.utils import counters
    return dict(unique_graphs=counters['stats']['unique_graphs'],
                calls_captured=counters['stats']['calls_captured'],
                fxgraph_cache_hit=counters['inductor']['fxgraph_cache_hit'],
                fxgraph_cache_miss=counters['inductor']['fxgraph_cache_miss'],
                fxgraph_cache_bypass=counters['inductor']['fxgraph_cache_bypass'])


def _unwrap_vla(base_model):
    vla = getattr(base_model, "vla", None)
    if vla is None:
        return None
    if hasattr(vla, "get_base_model") and callable(vla.get_base_model):
        try:
            inner = vla.get_base_model()
            if inner is not None:
                return inner
        except Exception:
            pass
    return vla


def _snapshot_inventory(module):
    params = tuple((name, id(p), tuple(p.shape), str(p.dtype), bool(p.requires_grad))
                   for name, p in module.named_parameters(recurse=True))
    buffers = tuple((name, id(b), tuple(b.shape), str(b.dtype))
                    for name, b in module.named_buffers(recurse=True))
    return params, buffers


def compile_policy_trainer(base_model, *, enabled=None, backend="inductor", mode="default", dynamic=False, rank=None):
    """Compile OpenVLA transformer and vision blocks in place without altering inventory."""
    active = compile_trainer_enabled() if enabled is None else bool(enabled)
    receipt = {
        "enabled": active,
        "compiled": False,
        "phase": "lazy_registration",
        "backend": backend,
        "mode": mode,
        "dynamic": dynamic,
        "llama_layers": 0,
        "vision_blocks": 0,
        "projector_compiled": False,
        "tf32_enabled": False,
        "reason": None,
    }
    # Keep the explicit eager/Inductor comparison at the same math precision.
    if (active or os.environ.get("ACCERL_COMPILE_TRAINER") == "0") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        receipt["tf32_enabled"] = True
    from model_free_micro_optimization import feature_enabled, install_mlp_recompute
    if feature_enabled("ACCERL_MF_MLP_RECOMPUTE"):
        inner = _unwrap_vla(base_model)
        decoder = getattr(getattr(inner, "language_model", None), "model", None)
        layers = getattr(decoder, "layers", ())
        indices = install_mlp_recompute(layers)
        receipt["recomputed_mlp_layer_indices"] = indices
        receipt["recompute_eval_mode_mlp_indices"] = [i for i in indices if not layers[i].mlp.training]
        receipt["mlp_recompute_trigger"] = "selected_autograd"
    else:
        receipt["recomputed_mlp_layer_indices"] = []
    if not active:
        receipt["reason"] = "disabled"
        return receipt
    if not hasattr(torch.nn.Module, "compile"):
        receipt["reason"] = "module_compile_unavailable"
        return receipt

    vla = _unwrap_vla(base_model)
    if vla is None:
        receipt["reason"] = "missing_vla"
        return receipt

    receipt.update(configure_compile_cache(rank=rank, compile_recipe=(
        backend, mode, dynamic, str(getattr(base_model, "model_dtype", None)),
        getattr(getattr(base_model, "cfg", None), "num_images_in_input", None))))
    try:
        import torch._dynamo as dynamo
        if getattr(dynamo.config, "cache_size_limit", 8) < 32:
            dynamo.config.cache_size_limit = 32
        if getattr(dynamo.config, "accumulated_cache_size_limit", 256) < 512:
            dynamo.config.accumulated_cache_size_limit = 512
    except Exception:
        pass

    before = _snapshot_inventory(base_model)
    compile_kwargs = dict(backend=backend, mode=mode, dynamic=dynamic)

    lm = getattr(vla, "language_model", None)
    lm_core = getattr(lm, "model", None) if lm is not None else None
    layers = getattr(lm_core, "layers", None) if lm_core is not None else None
    if layers is not None:
        for layer in layers:
            layer.compile(**compile_kwargs)
            receipt["llama_layers"] += 1

    vision = getattr(vla, "vision_backbone", None)
    if vision is not None:
        for tower_name in ("featurizer", "fused_featurizer"):
            tower = getattr(vision, tower_name, None)
            blocks = getattr(tower, "blocks", None) if tower is not None else None
            if blocks is None:
                continue
            for block in blocks:
                block.compile(**compile_kwargs)
                receipt["vision_blocks"] += 1

    projector = getattr(vla, "projector", None)
    if projector is not None and isinstance(projector, torch.nn.Module):
        projector.compile(**compile_kwargs)
        receipt["projector_compiled"] = True

    after = _snapshot_inventory(base_model)
    if before != after:
        raise RuntimeError("In-place trainer compilation altered model parameter or buffer inventory")

    receipt["compiled"] = bool(receipt["llama_layers"] or receipt["vision_blocks"] or receipt["projector_compiled"])
    if not receipt["compiled"]:
        receipt["reason"] = "no_compilable_blocks_found"
    return receipt
