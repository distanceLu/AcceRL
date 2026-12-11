"""PyTorch DDP-style Policy engine with microstep no_sync and Fused AdamW.

Replaces DeepSpeed ZeRO-2 for model-free trajectory-JIT Policy training on
high-VRAM GPUs where trainable LoRA + head parameters are only ~1-2% of the
frozen 7B VLA backbone.

Key properties:
- Zero NCCL collectives during microstep backward() calls (micros 0..GAS-1),
  collapsing GAS+1 ZeRO-2 collectives per update into ONE single coalesced
  FP32 all_reduce at the optimizer boundary.
- Because backward() never invokes distributed collectives, rank-local forward
  exceptions cannot deadlock peers before the deferred boundary vote.
- Preserves exact DeepSpeed ZeRO-2 BF16 FusedAdamW numerics: BF16 model weights
  in place (preserving torch.compile, FrozenFP8Linear, and CUDA IPC storage),
  FP32 master parameters, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, and
  global L2 gradient norm clipping at 1.0.
- Safely handles unused trainable parameters (e.g. proprio_projector when
  use_proprio=False, or policy LoRA/lm_head during value-only warmup).
"""
from __future__ import annotations

import torch
import torch.distributed as dist


def _copy_pairs(dsts, srcs):
    """Copy src tensors into dst tensors in-place, using _foreach_copy_ when available."""
    if not dsts:
        return
    by_sig = {}
    for dst, src in zip(dsts, srcs):
        if dst.numel() == 0:
            continue
        key = (dst.dtype, src.dtype, dst.device, src.device)
        bucket = by_sig.setdefault(key, ([], []))
        bucket[0].append(dst)
        bucket[1].append(src)
    for d_group, s_group in by_sig.values():
        if len(d_group) > 1 and hasattr(torch, "_foreach_copy_"):
            try:
                torch._foreach_copy_(d_group, s_group)
                continue
            except RuntimeError:
                pass
        for dst, src in zip(d_group, s_group):
            dst.copy_(src)


class PolicyDDPEngine(torch.nn.Module):
    backend = "pytorch_ddp_fused_adamw"
    communicates_during_backward = False

    def __init__(
        self,
        module,
        *,
        micro_batch,
        accumulation_steps,
        policy_lr,
        value_lr,
        bf16=True,
        gradient_clipping=1.0,
        world_size=None,
        use_fused=None,
        lm_head_eps=None,
    ):
        super().__init__()
        if type(micro_batch) is not int or micro_batch < 1:
            raise ValueError("PolicyDDPEngine requires a positive integer micro_batch")
        if type(accumulation_steps) is not int or accumulation_steps < 1:
            raise ValueError("PolicyDDPEngine requires a positive integer accumulation_steps")
        if gradient_clipping <= 0:
            raise ValueError("PolicyDDPEngine requires positive gradient_clipping")

        distributed = dist.is_available() and dist.is_initialized()
        if world_size is None:
            world_size = dist.get_world_size() if distributed else 1
        self.dp_world_size = int(world_size)
        if self.dp_world_size < 1:
            raise ValueError("PolicyDDPEngine requires positive world_size")

        self.module = module
        self._bf16 = bool(bf16)
        self._gradient_clipping = float(gradient_clipping)
        self._micro_batch = int(micro_batch)
        self._gas = int(accumulation_steps)
        self._global_batch = self._micro_batch * self._gas * self.dp_world_size

        raw_groups = (
            module.get_parameter_groups(lm_head_eps=lm_head_eps)
            if lm_head_eps is not None
            else module.get_parameter_groups()
        )
        self._trainable_params = []
        self._master_params = []
        master_groups = []
        device = None
        for pg in raw_groups:
            name = pg["name"]
            lr = float(policy_lr if name in ("policy", "policy_lm_head") else value_lr)
            group_masters = []
            for param in pg["params"]:
                if not param.requires_grad:
                    continue
                if device is None:
                    device = param.device
                elif param.device != device:
                    raise ValueError("PolicyDDPEngine requires all trainable parameters on one device")
                master = torch.nn.Parameter(param.detach().to(dtype=torch.float32).clone(), requires_grad=True)
                self._trainable_params.append(param)
                self._master_params.append(master)
                group_masters.append(master)
            entry = {"name": name, "params": group_masters, "lr": lr}
            if "eps" in pg:
                entry["eps"] = float(pg["eps"])
            master_groups.append(entry)

        if not self._trainable_params:
            raise ValueError("PolicyDDPEngine found no trainable parameters")

        # Keep parameters bit-identical across ranks at initialization.
        if distributed and self.dp_world_size > 1:
            with torch.no_grad():
                for param, master in zip(self._trainable_params, self._master_params):
                    dist.broadcast(master.data, src=0)
                    param.data.copy_(master.data)

        total_numel = sum(p.numel() for p in self._trainable_params)
        self._flat_grad = torch.zeros(total_numel, dtype=torch.float32, device=device)
        self._grad_slices = []
        offset = 0
        for param in self._trainable_params:
            n = param.numel()
            self._grad_slices.append(self._flat_grad[offset : offset + n].view(param.shape))
            offset += n

        fused = (device.type == "cuda") if use_fused is None else bool(use_fused)
        adamw_kwargs = dict(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        if fused:
            adamw_kwargs["fused"] = True
        else:
            adamw_kwargs["foreach"] = True
        self.optimizer = torch.optim.AdamW(master_groups, **adamw_kwargs)
        self._optimizer_fused = bool(fused)

        self.micro_steps = 0
        self.global_steps = 0
        self.skipped_steps = 0
        self.global_samples = 0
        self._last_grad_norm = None
        self.all_reduce_count = 0
        # Attributes inspected by PolicyJointBatchMode.
        self._is_gradient_accumulation_boundary = None
        self.zenflow = False
        self.inside_no_sync_ctxt = False

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def train_micro_batch_size_per_gpu(self):
        return self._micro_batch

    def gradient_accumulation_steps(self):
        return self._gas

    def train_batch_size(self):
        return self._global_batch

    def set_train_micro_batch_size(self, micro):
        if type(micro) is not int or micro < 1:
            raise ValueError("micro batch must be a positive integer")
        self._micro_batch = micro
        self._global_batch = self._micro_batch * self._gas * self.dp_world_size

    def set_train_batch_size(self, global_batch):
        denom = self._micro_batch * self.dp_world_size
        if type(global_batch) is not int or global_batch < 1 or global_batch % denom != 0:
            raise ValueError("global_batch must be divisible by micro_batch * dp_world_size")
        self._global_batch = global_batch
        self._gas = global_batch // denom

    def is_gradient_accumulation_boundary(self):
        return (self.micro_steps + 1) % self._gas == 0

    def zero_optimization_stage(self):
        return 0

    def bfloat16_enabled(self):
        return self._bf16

    def gradient_clipping(self):
        return self._gradient_clipping

    def get_global_grad_norm(self):
        return self._last_grad_norm

    def has_uncommitted_grads(self):
        return any(p.grad is not None for p in self._trainable_params)

    def zero_grad(self, set_to_none=True):
        for p in self._trainable_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        for m in self._master_params:
            m.grad = None

    def backward(self, loss):
        """Accumulate gradients locally without any inter-rank communication."""
        (loss / self._gas).backward()

    @torch.no_grad()
    def step(self):
        self.micro_steps += 1
        if self.micro_steps % self._gas != 0:
            return

        present_dsts, present_srcs = [], []
        missing_grad = False
        for param, grad_slice in zip(self._trainable_params, self._grad_slices):
            if param.grad is None:
                missing_grad = True
            else:
                present_dsts.append(grad_slice)
                present_srcs.append(param.grad.detach())
        if missing_grad:
            self._flat_grad.zero_()
        _copy_pairs(present_dsts, present_srcs)

        distributed = dist.is_available() and dist.is_initialized() and self.dp_world_size > 1
        if distributed:
            dist.all_reduce(self._flat_grad, op=dist.ReduceOp.SUM)
            self._flat_grad.div_(float(self.dp_world_size))
            self.all_reduce_count += 1

        norm = torch.linalg.vector_norm(self._flat_grad, dtype=torch.float32)
        if not bool(torch.isfinite(norm).item()):
            self.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite synchronized DDP gradient")

        grad_norm = float(norm.item())
        self._last_grad_norm = grad_norm
        clip_coef = self._gradient_clipping / (grad_norm + 1e-6)
        if clip_coef < 1.0:
            self._flat_grad.mul_(clip_coef)

        for master, grad_slice in zip(self._master_params, self._grad_slices):
            master.grad = grad_slice

        self.optimizer.step()
        _copy_pairs(self._trainable_params, self._master_params)
        self.zero_grad(set_to_none=True)

        self.global_steps += 1
        self.global_samples += self._global_batch
