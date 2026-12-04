"""Opt-in actor training memory controls for a single admitted ModelFree update."""
from functools import wraps
import os

import torch
from torch.utils.checkpoint import checkpoint


def feature_enabled(flag):
    return os.environ.get("ACCERL_MODEL_FREE_OPT") == "1" and os.environ.get(flag) == "1"


def _checkpoint_forward(mlp):
    original = mlp.forward

    @wraps(original)
    def forward(*args, **kwargs):
        # The frozen pretrained backbone retains eval/dropout semantics while its
        # LoRA adapters train. Only the selected forward builds an autograd graph.
        if not torch.is_grad_enabled():
            return original(*args, **kwargs)
        return checkpoint(original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)

    return forward


def install_mlp_recompute(layers):
    indices = []
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not any(p.requires_grad for p in mlp.parameters()):
            continue
        if not getattr(mlp, "_accerl_recompute", False):
            mlp.forward = _checkpoint_forward(mlp)
            mlp._accerl_recompute = True
        indices.append(i)
    if not indices:
        raise ValueError("MLP recomputation requested but no trainable decoder MLPs were found")
    return indices


class SelectedMicroH2D:
    """Bounded two-slot pinned staging, used by one rank for one optimizer update."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.host = [{}, {}]
        self.events = [None, None]
        self.pending = None
        self.receipt = dict(selected_batches=0, lookahead_batches=0, transferred_bytes=0,
                            pinned_bytes_peak=0, pin_slot_waits=0)

    def stage(self, number, batch, *, lookahead):
        if self.pending is not None:
            raise RuntimeError("Previous selected microbatch has not been consumed")
        slot = number % 2
        # An event on the copy stream covers every DMA read of these CPU buffers.
        event = self.events[slot]
        if event is not None and not event.query():
            event.synchronize()
            self.receipt["pin_slot_waits"] += 1
        buffers = self.host[slot]
        for key in list(buffers):
            if key not in batch:
                del buffers[key]
        used = 0
        with torch.cuda.stream(self.stream):
            for key, source in batch.items():
                if source.device.type != "cpu" or source.requires_grad:
                    raise ValueError("Selected replay inputs must be immutable CPU data")
                pinned = buffers.get(key)
                if pinned is None or pinned.shape != source.shape or pinned.dtype != source.dtype:
                    pinned = torch.empty_like(source, device="cpu", pin_memory=True)
                    buffers[key] = pinned
                pinned.copy_(source)
                # Keep the collation dict subclass and its static-layout metadata.
                batch[key] = pinned.to(self.device, non_blocking=True)
                used += pinned.numel() * pinned.element_size()
            event = self.stream.record_event()
        self.events[slot] = event
        self.pending = (number, batch, event)
        self.receipt["selected_batches"] += 1
        self.receipt["lookahead_batches"] += int(lookahead)
        self.receipt["transferred_bytes"] += used
        live = sum(t.numel() * t.element_size() for b in self.host for t in b.values())
        self.receipt["pinned_bytes_peak"] = max(self.receipt["pinned_bytes_peak"], live)

    def take(self, number):
        if self.pending is None or self.pending[0] != number:
            raise RuntimeError(f"Expected prefetched selected microbatch {number}")
        _, batch, ready = self.pending
        self.pending = None
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(ready)
        # Device tensors were allocated on the copy stream, and their final use
        # may be a later backward on the compute stream.
        for tensor in batch.values():
            tensor.record_stream(consumer)
        return batch
