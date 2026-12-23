"""Execute fewer physical actor rows for one pinned RLinf Spatial GRPO recipe.

The full rollout, group filter, advantages and upstream shuffle precede this
adapter. Each optimizer update retains its rank-local rows and fixed denominator.
The upstream loss logs (KL, clip, etc.) are means over the *physical* microbatches
and must not be compared across modes as if their buckets were unchanged.

Only preflight() is used by admission, so importing this file must not import
torch, RLinf, Ray or initialize a CUDA runtime.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from functools import wraps
import hashlib
import math
from pathlib import Path
import time


_ACTOR = "rlinf/workers/actor/embodied_fsdp_actor_worker.py"
_SOURCES = {
    _ACTOR: "43fe0fe9283879e046302925bfcb562fb178e4ecf3e7654d448fac60de1af53e",
    "rlinf/utils/nested_dict_process.py": "debd52a72ce02bb177db41ff30f6fef69363206565b8181ae3144e8d0927227c",
    "rlinf/algorithms/losses.py": "92eaa111b77af96c7041a94edf30d9f32d767f351a3449f55d1a3c45634d4cf6",
    "rlinf/algorithms/utils.py": "364e0d57e8d31b56b1c9a2c88231f3150fa73deec74814a1a5c53e0be55e4589",
    "rlinf/algorithms/registry.py": "cd53d78863fe6f9a14be9382d7742567945bbc22dc36a0c63ba7f66073cbdbd5",
    "rlinf/utils/utils.py": "a8537a9bbc289e0bc9181cabec25bdc326bd25fc6029d88a83f51d80fc98d9d5",
    "rlinf/utils/metric_utils.py": "9cce71c1f46b7733f942039c0c62bfe0174e25eeac2f7f40a4b705c2b11cff7e",
}
MODES = ("dense", "group", "compact", "align")
ROWS = 4096   # original local denominator of each of four global batches
MICRO = 32
UPDATES = 4
RANKS = 4
_MARKER = "_weaver_original_row"


def _check(ok, reason):
    if not ok:
        raise ValueError("Spatial compaction: " + reason)


def preflight(source):
    """Check the original, unmodified upstream checkout before the isolated run."""
    for name, expected in _SOURCES.items():
        data = (Path(source) / name).read_bytes()
        _check(hashlib.sha256(data).hexdigest() == expected, "source changed: " + name)
        if name == _ACTOR:
            tree = ast.parse(data, name)
    methods = {fn.name: fn.args for c in tree.body
               if isinstance(c, ast.ClassDef) and c.name == "EmbodiedFSDPActor"
               for fn in c.body if isinstance(fn, ast.FunctionDef)}
    for name in ("run_training", "_order_training_batch", "_global_batches", "train_micro_batch"):
        a = methods[name]
        args = ["self", "micro_batch", "metrics"] if name == "train_micro_batch" else ["self"]
        kw = ["is_last", "global_batch_rows"] if name == "train_micro_batch" else []
        _check([arg.arg for arg in a.args] == args and [arg.arg for arg in a.kwonlyargs] == kw,
               "incompatible " + name)
    return dict(_SOURCES)


def _recipe(actor):
    cfg = actor.cfg
    alg, model = cfg.algorithm, cfg.actor.model
    _check(actor._world_size == RANKS and cfg.actor.micro_batch_size == MICRO
           and cfg.actor.global_batch_size == ROWS * RANKS
           and cfg.actor.get("mix_envs", True) and len(actor.rollout_batches) == 1,
           "requires one shuffled pool on four ranks with global 16384 and micro 32")
    _check(cfg.runner.task_type == "embodied" and cfg.actor.training_backend == "fsdp"
           and model.model_type == "openvla_oft" and model.num_action_chunks == 8
           and model.action_dim == 7 and not model.add_value_head
           and not actor.enable_sft_co_train and not actor.critic_warmup_steps,
           "unsupported actor, auxiliary loss or value head")
    _check(alg.adv_type == "grpo" and alg.loss_type == "actor"
           and alg.reward_type == "action_level" and alg.logprob_type == "token_level"
           and alg.group_size == 8 and alg.filter_rewards and alg.get("update_epoch", 1) == 1
           and alg.entropy_bonus == 0 and alg.kl_beta == 0
           and not alg.get("importance_sampling_fix", False)
           and not alg.get("recompute_logprobs", False), "unsupported objective")


def _group_rows(mask):
    """Before upstream shuffle, rows are time-major, 256 trajectories per rank."""
    import torch
    _check(mask.shape == (UPDATES * ROWS, 8) and mask.dtype == torch.bool, "invalid pool mask")
    live = mask.detach().cpu().reshape(64, 32, 8, 8).any(dim=-1)
    # Group filtering is the only operation allowed to mask out the first
    # action of a trajectory in this recipe. Preserve *all* rows of mixed groups.
    keep = live[0, :, 0]
    _check(torch.equal(live.any(dim=0), keep[:, None].expand(-1, 8)),
           "inconsistent first-step/group mask")
    return keep[None, :, None].expand(64, 32, 8).reshape(-1)


def prepare(batch, mode, group_rows):
    """Validate the loss inputs and choose stable, local, pre-padding indices."""
    import torch
    _check(mode in MODES, "bad mode")
    mask = batch["loss_mask"]
    rows = mask.shape[0]
    _check(rows > 0 and rows % MICRO == 0 and mask.shape == (rows, 8)
           and mask.dtype == torch.bool, "invalid action mask")
    live = mask.detach().cpu().any(dim=1)
    _check(group_rows.shape == live.shape and group_rows.dtype == torch.bool
           and group_rows.device.type == "cpu" and not (live & ~group_rows).any(),
           "group dropped a live row")
    for name, size in (("loss_mask_ratio", 8), ("advantages", 8), ("prev_logprobs", 56)):
        t = batch[name]
        _check(t.shape[0] == rows and t.numel() == rows * size
               and t.dtype == torch.float32 and torch.isfinite(t).all(),
               "shape, dtype or nonfinite " + name)
    _check((batch["loss_mask_ratio"] > 0).all(), "nonpositive loss denominator")
    selected = (torch.ones_like(live) if mode == "dense" else
                group_rows if mode == "group" else live)
    return torch.nonzero(selected, as_tuple=True)[0], int(live.sum()), int(mask.sum())


def _gather_counts(actor, count):
    """Share a small integer per rank on the existing FSDP process group."""
    import torch
    from torch import distributed as dist
    group = actor._dp_group
    _check(dist.get_world_size(group) == RANKS and dist.get_rank(group) == actor._rank,
           "wrong gradient group")
    mine = torch.tensor([count], dtype=torch.int64, device=actor.device)
    peers = [torch.empty_like(mine) for _ in range(RANKS)]
    dist.all_gather(peers, mine, group=group)
    return torch.cat(peers).cpu().tolist()


@contextmanager
def _rank_gate(actor, phase):
    """Fail the whole group if a local-only check fails before FSDP collectives."""
    try:
        yield
    except Exception:
        _gather_counts(actor, -1)
        raise
    _check(min(_gather_counts(actor, 1)) == 1, "peer failed during " + phase)


def _select(tree, index, total):
    """Copy tensor leaves without moving the input pool to another device."""
    import torch
    if tree is None:
        return None
    if isinstance(tree, dict):
        return {k: _select(v, index, total) for k, v in tree.items()}
    _check(torch.is_tensor(tree) and tree.ndim and tree.shape[0] == total, "unaligned tensor tree")
    return tree.index_select(0, index.to(tree.device))


def pack(batch, selected, counts):
    """Pack one update. Return physical rows plus an audit map (-1 for padding)."""
    import torch
    rows = len(batch["loss_mask"])
    _check(len(counts) == RANKS and len(selected) in counts and 0 <= min(counts)
           and max(counts) <= rows and selected.dtype == torch.int64 and selected.ndim == 1
           and selected.device.type == "cpu", "invalid row counts")
    _check(not len(selected) or (selected[0] >= 0 and selected[-1] < rows
           and torch.all(selected[1:] > selected[:-1])), "invalid row order")
    physical = MICRO * max(1, math.ceil(max(counts) / MICRO))
    index = torch.full((physical,), -1, dtype=torch.int64)
    index[:len(selected)] = selected
    # A real input row preserves the BOS/suffix/image/action-token contracts.
    # Unused actions still go through the graph on the common last micro-batch.
    take = index.clamp_min(0)
    packed = _select(batch, take, rows)
    if physical > len(selected):
        for x in packed["forward_inputs"].values():
            if torch.is_tensor(x) and x.is_floating_point():
                _check(torch.isfinite(x[-1]).all(), "nonfinite padding donor")
        packed["loss_mask"][len(selected):] = False
        packed["loss_mask_ratio"][len(selected):] = 1.0
        packed["advantages"][len(selected):] = 0.0
    _check(int(packed["loss_mask"].sum()) == int(batch["loss_mask"].sum()),
           "effective action count changed")
    return packed, index


def _digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def install(actor_cls, mode, emit, *, balance_rows=False, probe_balance=False):
    """Patch only the pinned, explicitly selected synchronous GRPO actor."""
    import torch
    from rlinf.utils.nested_dict_process import select_nested_rows, split_dict_to_chunk

    _check(mode in MODES and callable(emit) and (not balance_rows or mode == 'compact'),
           "invalid install options")
    _check(not probe_balance or balance_rows, "probe requires redistribution")
    _check(not hasattr(actor_cls, "_weaver_compact_mode"), "already installed")
    order = actor_cls._order_training_batch
    batches = actor_cls._global_batches
    train = actor_cls.train_micro_batch

    def mark_rows(self):
        _recipe(self)
        pool, = self.rollout_batches
        group = _group_rows(pool["loss_mask"])
        _check(_MARKER not in pool, "row marker collision")
        # Follow the actual upstream permutation rather than replacing it.
        self.rollout_batches = [dict(pool, **{_MARKER: torch.arange(len(group), device="cpu")})]
        order(self)
        row_ids = self.rollout_batches[0].pop(_MARKER)
        generator = torch.Generator().manual_seed(self.cfg.actor.seed + self._rank)
        _check(torch.equal(row_ids, torch.randperm(len(group), generator=generator))
               and self._global_batch_plan == [[ROWS]] * UPDATES, "shuffle or update partition drift")
        self._weaver_row_ids = row_ids
        self._weaver_group_rows = group[row_ids]

    @wraps(order)
    def ordered(self):
        with _rank_gate(self, "upstream shuffle"):
            mark_rows(self)

    @wraps(batches)
    def planned(self):
        pool, = self.rollout_batches
        rank = self._rank
        for i, dense in enumerate(batches(self)):
            start = time.monotonic()
            window = slice(i * ROWS, (i + 1) * ROWS)
            batch = select_nested_rows(pool, window)
            groups = self._weaver_group_rows[window]
            try:
                selected, live, actions = prepare(batch, mode, groups)
                _check(len(dense) * MICRO == ROWS and
                       all(len(b["prev_logprobs"]) == MICRO for b in dense), "dense partition")
            except Exception:
                _gather_counts(self, -1)
                raise
            counts = _gather_counts(self, len(selected))
            _check(counts[rank] == len(selected) and min(counts) >= 0, "peer rejected loss inputs")
            extra = {}
            if balance_rows:
                from .balance import pack as exchange
                transfer_start = time.monotonic()
                packed, receipt = exchange(self, batch, selected, counts)
                extra.update(exchange=receipt, exchange_s=time.monotonic()-transfer_start)
            with _rank_gate(self, "packing"):
                if mode == "dense":
                    physical, indices = dense, selected
                elif balance_rows:
                    indices = range(len(packed["loss_mask"]))
                    physical = split_dict_to_chunk(packed, len(indices) // MICRO)
                    live, actions = receipt['target']['rows'], receipt['target']['actions']
                    del packed
                else:
                    packed, indices = pack(batch, selected, counts)
                    physical = split_dict_to_chunk(packed, len(indices) // MICRO)
                    del packed
                emit(dict(event="batch", rank=int(rank), index=i, mode=mode,
                          training_round=int(self._training_round), original_rows=ROWS,
                          live_rows=live, valid_actions=actions, group_rows=int(groups.sum()),
                          selected_rows=len(selected), rank_counts=counts,
                          physical_rows=len(indices), pad_rows=len(indices)-(live if balance_rows else len(selected)),
                          micro_batches=len(physical), order_sha256=_digest(self._weaver_row_ids[window]),
                          mask_sha256=_digest(batch["loss_mask"]),
                          selected_sha256=_digest(selected), old_logp_sha256=_digest(batch["prev_logprobs"]),
                          planning_seconds=time.monotonic()-start, **extra))
            if mode == "align" and i == 0 and not getattr(self, "_weaver_probed", False):
                from .align import probe
                probe(self, dense, physical, emit, train.__get__(self), indices)
                self._weaver_probed = True
            if probe_balance and i == 0 and not getattr(self, "_weaver_probed", False):
                from .align import probe
                from .migration import Layout
                with _rank_gate(self, "alignment reference"):
                    reference, _ = pack(batch, selected, counts)
                    local = split_dict_to_chunk(reference,len(reference['loss_mask']) // MICRO)
                probe(self, local, physical, emit, train.__get__(self), None, migration=Layout(counts))
                self._weaver_probed = True
                del local, reference
            if getattr(self,'_weaver_probe_repeat',False) and i==0 and not getattr(self,'_weaver_probed',False):
                from .repeat import probe
                probe(self,physical,train.__get__(self),emit,strict_update=self._weaver_strict_update)
                self._weaver_probed=True
            self._weaver_physical_rows = len(indices)
            self._weaver_finite = True
            try:
                yield physical
            finally:
                self._weaver_physical_rows = None

    @wraps(train)
    def normalized(self, micro_batch, metrics, *, is_last, global_batch_rows=None):
        _check(global_batch_rows == getattr(self, "_weaver_physical_rows", None)
               and global_batch_rows is not None, "unexpected training call")
        # run_training counts the new physical rows. Restore the original
        # denominator before the upstream loss *= micro_rows / global_rows.
        result = train(self, micro_batch, metrics, is_last=is_last, global_batch_rows=ROWS)
        self._weaver_finite &= math.isfinite(metrics["actor/total_loss"][-1])
        if is_last:
            _check(all(_gather_counts(self, int(self._weaver_finite))), "nonfinite actor loss")
        return result

    actor_cls._order_training_batch = ordered
    actor_cls._global_batches = planned
    actor_cls.train_micro_batch = normalized
    actor_cls._weaver_compact_mode = mode
