"""Read-only, sparse activation fingerprints for one extra Spatial replay forward.

These hooks synchronise on device-to-host copies. Keep them off the reference
forward and check the traced policy logits against the uninstrumented result.
"""
from contextlib import ExitStack

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from weaver_run.reference_site.first_action_trace import array_sha256


def _fingerprint(value, order):
    """Hash the full tensor and retain at most 16 row-major samples on CPU."""
    cpu = value.detach().cpu().contiguous()
    flat = cpu.view(-1)
    count = min(16, flat.numel())
    indices = [i * (flat.numel() - 1) // max(count - 1, 1) for i in range(count)]
    samples = flat[indices].tolist() if indices else []
    return dict(order=order, sha256=array_sha256(cpu), shape=list(cpu.shape), dtype=str(cpu.dtype),
                sample_indices=indices, samples=samples)


def _tensor(value):
    # Transformers versions differ in whether decoder blocks return tuples.
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    if isinstance(value, torch.Tensor):
        return value
    for field in ("last_hidden_state", "logits"):
        item = value.get(field) if isinstance(value, dict) else getattr(value, field, None)
        if isinstance(item, torch.Tensor):
            return item
    return None


class AttentionTrace(TorchDispatchMode):
    """Record the first fused attention for each input geometry on the traced pass only."""
    def __init__(self, trace):
        super().__init__()
        self.trace = trace
        self.shapes = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        op = str(func)
        if (op.startswith(("aten._scaled_dot_product_", "aten._cudnn_attention_forward.",
                           "aten._flash_attention_forward.", "aten._efficient_attention_forward."))
                and "backward" not in op
                and len(args) >= 3 and all(torch.is_tensor(x) for x in args[:3])):
            geometry = tuple(args[0].shape)
            if geometry not in self.shapes:
                self.shapes.add(geometry)
                prefix = f"sdpa.{len(self.shapes)}"
                for tag, x in zip(("query", "key", "value"), args[:3]):
                    self.trace._record(prefix + "." + tag, x)
                params = {}
                for i, spec in enumerate(func._schema.arguments[3:], 3):
                    value = args[i] if i < len(args) else kwargs.get(spec.name, spec.default_value)
                    if torch.is_tensor(value):
                        self.trace._record(prefix + "." + spec.name, value)
                    elif value is None or isinstance(value, (int, float, bool)):
                        params[spec.name] = value
                self.trace._record(prefix + ".out", result)
                record = self.trace._records.get(prefix + ".out")
                if record is not None:
                    record["aten_op"] = op
                    record["options"] = params
        return result


class LayerTrace:
    """Capture only observed module calls. Never substitute a forward for a skipped hook."""

    def __init__(self, model):
        self.model = model
        self._hooks = None
        self._records = {}

    def _record(self, name, value):
        tensor = _tensor(value)
        if tensor is None:
            return
        if name in self._records:
            raise RuntimeError(f"Expected a single replay forward, repeated activation {name}")
        self._records[name] = _fingerprint(tensor, len(self._records))

    def _output(self, module, name):
        if module is None:
            return

        def observe(_, args, output):
            self._record(name, output)

        self._hooks.callback(module.register_forward_hook(observe).remove)

    def _input(self, module, name, *keys):
        if module is None:
            return

        def observe(_, args, kwargs):
            for key in keys:
                if kwargs.get(key) is not None:
                    self._record(name, kwargs[key])
                    return
            # Decoder inputs_embeds is passed by keyword on both Spatial paths.
            # Positional integer input_ids must not be labelled as embeddings.
            if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
                self._record(name, args[0])

        self._hooks.callback(module.register_forward_pre_hook(observe, with_kwargs=True).remove)

    def __enter__(self):
        if self._hooks is not None:
            raise RuntimeError("LayerTrace is already active")
        self._records = {}
        self._hooks = ExitStack()
        try:
            root = self.model.vla
            unwrap = getattr(root, "get_base_model", None)
            if callable(unwrap):
                root = unwrap()
            vision = root.vision_backbone
            lm = root.language_model
            decoder = lm.model
            self._output(getattr(vision, "featurizer", None), "vision.featurizer")
            fused = getattr(vision, "fused_featurizer", None)
            blocks = getattr(fused, "blocks", ())
            if len(blocks):
                self._output(getattr(fused, "patch_embed", None), "vision.second.patch")
                self._input(blocks[0], "vision.second.block0.input", "x")
                attn = getattr(blocks[0], "attn", None)
                self._output(getattr(attn, "qkv", None), "vision.second.qkv")
                self._input(getattr(attn, "proj", None), "vision.second.pre_proj", "input", "x")
                self._output(attn, "vision.second.attn")
                self._output(blocks[0], "vision.second.block0")
            self._output(getattr(vision, "fused_featurizer", None), "vision.fused_featurizer")
            self._output(vision, "vision_backbone")
            self._output(root.projector, "projector")
            # The action-only path calls lm.model and lm.lm_head separately.
            self._input(decoder, "decoder.input", "inputs_embeds")
            layers = decoder.layers
            self._input(layers[0], "decoder.layers.0.input", "hidden_states")
            attn = getattr(layers[0], "self_attn", None)
            for key in ("q_proj", "k_proj", "v_proj"):
                self._output(getattr(attn, key, None), "decoder.0." + key)
            self._input(getattr(attn, "o_proj", None), "decoder.0.pre_o_proj", "input", "x")
            self._output(attn, "decoder.0.attn")
            for i in sorted({0, 7, 15, 23, len(layers) - 1}):
                if i < len(layers):
                    self._output(layers[i], f"decoder.layers.{i}")
            self._output(getattr(decoder, "norm", None), "decoder.norm")
            self._output(decoder, "decoder.output")
            head = getattr(lm, "lm_head", None)
            self._input(head, "lm_head.input", "input", "hidden_states", "x")
            self._output(head, "lm_head")
            self._output(self.model, "policy.logits")
            self._hooks.enter_context(AttentionTrace(self))
        except BaseException:
            self._close()
            raise
        return self

    def _close(self):
        hooks, self._hooks = self._hooks, None
        hooks.close()

    def __exit__(self, *exc):
        self._close()

    def summary(self):
        return dict(self._records)


def compare_layers(left, right):
    """Report the first differing *observed* stage in left execution order.

    Sample deltas are lower bounds, never a substitute for full-tensor hashes.
    """
    a = sorted(left, key=lambda k: left[k]["order"])
    b = sorted(right, key=lambda k: right[k]["order"])
    different = [k for k in a if k in right and left[k]["sha256"] != right[k]["sha256"]]
    delta = {}
    for k in different:
        x, y = left[k], right[k]
        if x["shape"] == y["shape"] and x["sample_indices"] == y["sample_indices"] and x["samples"]:
            delta[k] = max(abs(u - v) for u, v in zip(x["samples"], y["samples"]))
    return dict(first_different=next(iter(different), None), different=different, sample_max_abs=delta,
                only_left=[k for k in a if k not in right], only_right=[k for k in b if k not in left],
                same_order=a == b)
