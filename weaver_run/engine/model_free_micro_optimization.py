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
    """Persistent two-slot grow-only pinned staging, reused across optimizer updates."""

    _ACTION_INDICES_SLOT_KEY = "__accerl_action_token_indices__"

    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.host = [{}, {}]
        self.events = [None, None]
        self._slot_ready = [False, False]
        self.pending = None
        self._windows = 0
        self.receipt = self._new_receipt(reused=False)

    def _live_pinned_bytes(self):
        return sum(t.numel() * t.element_size() for b in self.host for t in b.values())

    def _new_receipt(self, *, reused):
        return dict(
            selected_batches=0,
            lookahead_batches=0,
            transferred_bytes=0,
            pinned_bytes_peak=self._live_pinned_bytes(),
            pin_slot_waits=0,
            pinned_allocations=0,
            direct_pinned_hits=0,
            reused_across_windows=bool(reused),
        )

    def begin_window(self):
        """Reset per-update counters while retaining CUDA stream and pinned buffers."""
        if self.pending is not None:
            self.pending = None
        for event in self.events:
            if event is not None and not event.query():
                event.synchronize()
        self._slot_ready = [False, False]
        reused = self._windows > 0
        self._windows += 1
        self.receipt = self._new_receipt(reused=reused)

    def _ensure_slot_ready(self, slot):
        if self._slot_ready[slot]:
            return
        event = self.events[slot]
        if event is not None and not event.query():
            event.synchronize()
            self.receipt["pin_slot_waits"] += 1
        self._slot_ready[slot] = True

    def _borrow_pinned(self, slot, key, shape, dtype):
        numel = 1
        for dim in shape:
            numel *= int(dim)
        buffers = self.host[slot]
        backing = buffers.get(key)
        if backing is None or backing.dtype != dtype or backing.numel() < numel:
            backing = torch.empty((max(1, numel),), dtype=dtype, device="cpu", pin_memory=True)
            buffers[key] = backing
            self.receipt["pinned_allocations"] += 1
        if numel == 0:
            return backing[:0].view(shape)
        return backing[:numel].view(shape)

    def allocator(self, number):
        """Return a direct-to-pinned tensor allocator for microbatch ``number``."""
        if self.pending is not None:
            raise RuntimeError("Previous selected microbatch has not been consumed")
        slot = number % 2
        self._ensure_slot_ready(slot)

        def _alloc(key, shape, dtype):
            return self._borrow_pinned(slot, key, shape, dtype)

        return _alloc

    def stage(self, number, batch, *, lookahead):
        if self.pending is not None:
            raise RuntimeError("Previous selected microbatch has not been consumed")
        slot = number % 2
        # An event on the copy stream covers every DMA read of these CPU buffers.
        self._ensure_slot_ready(slot)
        buffers = self.host[slot]
        used = 0
        with torch.cuda.stream(self.stream):
            for key, source in batch.items():
                if source.device.type != "cpu" or source.requires_grad:
                    raise ValueError("Selected replay inputs must be immutable CPU data")
                backing = buffers.get(key)
                if (
                    backing is not None
                    and backing.dtype == source.dtype
                    and backing.numel() >= source.numel()
                    and source.is_contiguous()
                    and source.data_ptr() == backing.data_ptr()
                ):
                    pinned = source
                    self.receipt["direct_pinned_hits"] += 1
                else:
                    pinned = self._borrow_pinned(slot, key, source.shape, source.dtype)
                    pinned.copy_(source)
                # Keep the collation dict subclass and its static-layout metadata.
                batch[key] = pinned.to(self.device, non_blocking=True)
                used += pinned.numel() * pinned.element_size()
            action_idx = getattr(batch, "action_token_indices", None)
            if action_idx is not None and action_idx.device.type == "cpu":
                backing = buffers.get(self._ACTION_INDICES_SLOT_KEY)
                if (
                    backing is not None
                    and backing.dtype == action_idx.dtype
                    and backing.numel() >= action_idx.numel()
                    and action_idx.is_contiguous()
                    and action_idx.data_ptr() == backing.data_ptr()
                ):
                    pinned_idx = action_idx
                    self.receipt["direct_pinned_hits"] += 1
                else:
                    pinned_idx = self._borrow_pinned(
                        slot, self._ACTION_INDICES_SLOT_KEY, action_idx.shape, action_idx.dtype
                    )
                    pinned_idx.copy_(action_idx)
                batch.action_token_indices = pinned_idx.to(self.device, non_blocking=True)
                used += pinned_idx.numel() * pinned_idx.element_size()
            event = self.stream.record_event()
        self.events[slot] = event
        self._slot_ready[slot] = False
        self.pending = (number, batch, event)
        self.receipt["selected_batches"] += 1
        self.receipt["lookahead_batches"] += int(lookahead)
        self.receipt["transferred_bytes"] += used
        self.receipt["pinned_bytes_peak"] = max(self.receipt["pinned_bytes_peak"], self._live_pinned_bytes())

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
        action_idx = getattr(batch, "action_token_indices", None)
        if action_idx is not None and action_idx.device.type == "cuda":
            action_idx.record_stream(consumer)
        return batch
