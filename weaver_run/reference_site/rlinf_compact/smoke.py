"""Four real CPU FSDP ranks over synthetic rows and pinned upstream batch/loss functions.

Run in an isolated, CPU-only namespace with RLINF_UPSTREAM_ROOT, plus an empty
scratch directory. Test-only tensors deliberately keep the action layout small.
"""
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from .test_compact_cpu import Config, ToyModel, pinned_api, sample
from .runtime import activate
from .. import rlinf_compact_control as control


def worker(rank, work, mode):
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("requires CPU-only namespace")
    dist.init_process_group("gloo", init_method=(work/'group').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        run_actor(rank, work, mode)
    finally:
        dist.destroy_process_group()


def run_actor(rank, work, mode):
    ns, platform, names = pinned_api(Path(os.environ['RLINF_UPSTREAM_ROOT']))
    api = ModuleType("rlinf.utils.nested_dict_process")
    api.__dict__.update(ns)
    cls = type("TestActor", (), {name: ns[name] for name in names})
    variant, strategy = control.MODES[mode]
    with patch.dict(sys.modules, {api.__name__:api}):
        activate(cls,variant,strategy)
    a = cls()
    a._world_size, a._rank, a._training_round = 4,rank,0
    a._dp_group = dist.group.WORLD
    a.enable_sft_co_train = a.is_weight_offloaded = a.is_optimizer_offloaded = False
    a.critic_warmup_steps = a.optimizer_steps = 0
    a.device, a.amp_context, a.torch_platform = torch.device('cpu'),nullcontext(),platform
    a.cfg = Config(
        runner=Config(task_type="embodied",logger=Config(log_path=str(work/'results'))),
        rollout=Config(sampling_params=Config(temperature_train=1.6, top_k=-1)),
        actor=Config(global_batch_size=16384, micro_batch_size=32, training_backend="fsdp", seed=1234,
                     fsdp_config=Config(sharding_strategy=strategy,use_orig_params=False),
                     model=Config(model_type="openvla_oft", action_dim=7, num_action_chunks=8, add_value_head=False)),
        algorithm=Config(adv_type="grpo", loss_type="actor", reward_type="action_level",
                         logprob_type="token_level", entropy_bonus=0, kl_beta=0, group_size=8,
                         clip_ratio_low=0.2, clip_ratio_high=0.28, filter_rewards=True))
    pool = sample(16384)
    active = pool["loss_mask"].view(64,32,8,8)
    keep = [0,10,18,22][rank]  # includes an entire zero-gradient rank
    active[:21,:keep] = True
    active[21,:keep,:,:3] = True
    active[:,:keep,::2] = True
    pool["loss_mask_ratio"] = torch.where(pool["forward_inputs"]["index"][:,None]%2==0,
                                           torch.ones(16384,8),torch.full((16384,8),171/512))
    a.rollout_batches = [pool]
    a.model = FSDP(ToyModel(), sharding_strategy=getattr(ShardingStrategy,strategy.upper()),
                   device_id=a.device, use_orig_params=False)
    a.optimizer = torch.optim.AdamW(a.model.parameters(),lr=2e-5)
    for p in a.model.parameters():
        p.grad = torch.zeros_like(p)
    a.optimizer.step()
    a.optimizer.zero_grad(set_to_none=True)
    a.lr_scheduler = Config(step=lambda:None)
    a.grad_scaler = Config(scale=lambda v:v,is_enabled=lambda:False)
    a._strategy = Config(_dp_group=a._dp_group,clip_grad_norm_=lambda model:model.clip_grad_norm_(1.0))
    a.before_micro_batch = lambda model,is_last_micro_batch: nullcontext() if is_last_micro_batch else model.no_sync()

    def step():
        norm=a._strategy.clip_grad_norm_(a.model)
        a.optimizer.step()
        return float(norm), [2e-5]
    a.optimizer_step=step
    a.run_training()
    if not all(int(s['step'])==5 for s in a.optimizer.state.values()):
        raise ValueError('unexpected extra Adam step')
    total = torch.tensor(int(active.sum()))
    dist.all_reduce(total)
    dist.barrier()
    if not rank:
        print(json.dumps(control.evidence(work,mode,int(total))),flush=True)


if __name__ == '__main__':
    if len(sys.argv)!=3 or sys.argv[2] not in control.MODES or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise SystemExit("requires empty CUDA_VISIBLE_DEVICES, scratch folder and mode")
    folder=Path(sys.argv[1]).resolve()
    (folder/'compact').mkdir(parents=True)
    torch.multiprocessing.spawn(worker,args=(folder,sys.argv[2]),nprocs=4,join=True)
