"""Synchronous Task 0 on-policy distillation probe. Launch once with torchrun on four GPUs."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time


def masked_reverse_kl_sum(student_logits, teacher_logits, valid_actions):
    """Sum the exact categorical KL(student || teacher) over executed action components."""
    import torch
    if (student_logits.ndim != 3 or student_logits.shape != teacher_logits.shape
            or student_logits.shape[:2] != (len(valid_actions), 56)
            or any(type(n) is not int or not 1 <= n <= 8 for n in valid_actions)):
        raise ValueError("Expected aligned [B,56,bins] logits and 1..8 executed actions per chunk")
    device = student_logits.device
    mask = torch.arange(56, device=device)[None, :] < 7 * torch.tensor(valid_actions, device=device)[:, None]
    log_student = student_logits[mask].float().log_softmax(-1)
    log_teacher = teacher_logits.detach()[mask].float().log_softmax(-1)
    return (log_student.exp() * (log_student - log_teacher)).sum(), sum(valid_actions) * 7


def effective_grad_scale(world_size, global_tokens):
    # DDP averages rank gradients. The objective averages valid tokens across all ranks.
    return world_size / global_tokens


def combine_inputs(items):
    import torch
    batch = {key: None if first is None else torch.cat([item[key] for item in items], dim=0)
             for key, first in items[0].items()}
    if hasattr(items[0], "unpadded_action_layout"):
        return type(items[0])(batch, unpadded_action_layout=all(i.unpadded_action_layout for i in items))
    return batch


def changed_policy_tensors(initial, final, actor_names):
    import torch
    return sum(not torch.equal(initial[name], final[name]) for name in actor_names)


def verify_frozen_vision(initial, final, frozen_names):
    import torch
    changed = 0
    for name in frozen_names:
        old, new = initial[name], final[name]
        if (old.dtype != new.dtype or old.shape != new.shape
                or not torch.equal(old.contiguous().reshape(-1).view(torch.uint8),
                                   new.contiguous().reshape(-1).view(torch.uint8))):
            changed += 1
    if changed:
        raise RuntimeError(f"Exported checkpoint changed {changed} frozen vision tensors")
    return changed


class MasterAdam:
    """Preserve sub-BF16 optimizer increments without changing the native model forward."""

    def __init__(self, parameters, lr):
        import torch
        self.parameters = list(parameters)
        self.master = [torch.nn.Parameter(p.detach().to(torch.float32, copy=True)) for p in self.parameters]
        self.optimizer = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.)

    def step(self, max_norm):
        import torch
        for param, master in zip(self.parameters, self.master):
            master.grad = None if param.grad is None else param.grad.detach().float()
            param.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.master, max_norm, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            torch._foreach_copy_(self.parameters, self.master)
        self.optimizer.zero_grad(set_to_none=True)
        return norm


def pack_chunks(chunks, micro_batch):
    import torch
    for offset in range(0, len(chunks), micro_batch):
        group = chunks[offset:offset + micro_batch]
        features = None if group[0][3] is None else torch.cat([x[3] for x in group], dim=0)
        yield combine_inputs([x[0] for x in group]), [x[1] for x in group], features


def audit_vision_replay(model, calibration, micro_batch):
    """Check the actual rollout/learner handoff against this model's native pixel forward."""
    import torch
    b1_max_diff = 0.
    for batch, _, _, features in calibration:
        if features is None or features.ndim != 3 or features.shape[0] != 1 or features.requires_grad:
            raise ValueError("Expected detached single-observation visual patch features")
        direct, cached = model(batch)[0], model(batch, vision_features=features)[0]
        if not torch.isfinite(direct).all() or not torch.equal(direct, cached):
            raise RuntimeError("Single-observation cached and direct action logits differ or are nonfinite")
        b1_max_diff = max(b1_max_diff, (direct - cached).abs().max().item())
    # The learner microbatch may select a different BF16 kernel for the visual backbone.
    # Audit that effect separately from the identity test on the original rollout batch.
    kl_sum = flips = tokens = 0
    for batch, _, features in pack_chunks(calibration, micro_batch):
        direct = model(batch)[0].double().log_softmax(-1)
        cached = model(batch, vision_features=features)[0].double().log_softmax(-1)
        kl_sum += (direct.exp() * (direct - cached)).sum().item()
        flips += (direct.argmax(-1) != cached.argmax(-1)).sum().item()
        tokens += direct.numel() // direct.shape[-1]
    mean_kl = kl_sum / tokens
    if not math.isfinite(mean_kl) or mean_kl > 0.02:
        raise RuntimeError(f"Cached B=1 features shift native learner action distributions: KL={mean_kl}")
    return dict(max_abs_logit_diff=b1_max_diff, native_to_cached_kl=mean_kl, top1_flip_fraction=flips/tokens,
                action_token_count=tokens)


def global_sum(values):
    import torch
    import torch.distributed as dist
    values = torch.as_tensor(values, device=torch.device("cuda", 0), dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return values.tolist()


def monitor(student, panel):
    import torch
    with torch.no_grad():
        total = torch.zeros((), device="cuda", dtype=torch.float64)
        tokens = 0
        for batch, valid, teacher in panel:
            loss, n = masked_reverse_kl_sum(student(batch)[0], teacher, valid)
            total += loss.double()
            tokens += n
        numerator, denom = global_sum([total.item(), tokens])
        if not math.isfinite(numerator):
            raise RuntimeError("Nonfinite student or teacher on the frozen observation panel")
        return numerator / denom


def run(args, runtime, rank, world):
    import torch
    from torch.nn.parallel import DistributedDataParallel
    from frozen_policy_eval import atomic_json

    runtime.student.eval()
    runtime.teacher.eval()
    if any(p.requires_grad for p in runtime.teacher.parameters()):
        raise ValueError("Teacher must be frozen")
    # Some historical policy snapshots include trainables on paths the action objective does not use.
    # Inputs are already on this rank's sole device. Avoid DDP reconstructing the native
    # prepared-batch dict and dropping its verified, unpadded action layout attribute.
    student = DistributedDataParallel(runtime.student, device_ids=None, broadcast_buffers=False,
                                      find_unused_parameters=True, gradient_as_bucket_view=True)
    optimizer = MasterAdam((p for p in runtime.student.parameters() if p.requires_grad), args.lr)
    receipt = dict(rank=rank, world_size=world, seed=args.seed,
                   provenance=runtime.provenance, started_unix=time.time())
    receipt_path = args.output / f"rank-{rank}.json"
    atomic_json(receipt_path, receipt)
    replay_audit = []
    bytes_per_chunk = 0
    with torch.no_grad():
        calibration = [runtime.next_chunk() for _ in range(args.chunks_per_rank)]
        if args.reuse_student_vision:
            import torch.distributed as dist
            audit = audit_vision_replay(runtime.student, calibration, args.micro_batch)
            audit["rank"] = rank
            if args.reuse_teacher_vision:
                teacher_audit = audit_vision_replay(runtime.teacher, calibration, args.micro_batch)
                audit.update({"teacher_" + key: value for key, value in teacher_audit.items()})
            features = calibration[0][3]
            bytes_per_chunk = features.numel() * features.element_size()
            audit.update(bytes_per_chunk=bytes_per_chunk, shape=list(features.shape), dtype=str(features.dtype))
            del features
            replay_audit = [None] * world
            dist.all_gather_object(replay_audit, audit)
            if rank == 0:
                atomic_json(args.output / "vision_replay_audit.json", replay_audit)
        panel = [(batch, valid, runtime.teacher(batch)[0].detach())
                 for batch, valid, _ in pack_chunks(calibration, args.micro_batch)]
    before = monitor(runtime.student, panel)
    if before < 1e-7:
        raise ValueError("Initial teacher/student distributions are indistinguishable on the diagnostic panel")
    if rank == 0:
        atomic_json(args.output / "initial_panel.json", dict(reverse_kl=before, chunks=world * len(calibration)))
    del calibration

    steps = effective_steps = total_actions = episodes = wins = reused_chunks = 0
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    for step in range(1, args.updates + 1):
        # Reserve time for serializing the native snapshot. The outer worker separately budgets frozen eval.
        stop_votes, = global_sum([int(time.time() >= args.deadline_unix - 45)])
        if stop_votes:
            break
        started_step = time.monotonic()
        with torch.no_grad():
            chunks = [runtime.next_chunk() for _ in range(args.chunks_per_rank)]
        local_actions = sum(x[1] for x in chunks)
        outcomes = [x[2] for x in chunks if x[2] is not None]
        actions, finished, successes = global_sum([local_actions, len(outcomes), sum(outcomes)])
        rollout_seconds = time.monotonic() - started_step
        scale = effective_grad_scale(world, 7 * actions)
        local_kl = torch.zeros((), device="cuda", dtype=torch.float64)
        for i, (batch, counts, features) in enumerate(pack_chunks(chunks, args.micro_batch)):
            if args.reuse_student_vision and features is None:
                raise RuntimeError("Missing rollout vision features during training")
            last = (i + 1) * args.micro_batch >= len(chunks)
            with nullcontext() if last else student.no_sync():
                with torch.no_grad():
                    teacher_logits = runtime.teacher(batch, vision_features=features if args.reuse_teacher_vision else None)[0]
                logits = student(batch, vision_features=features)[0]
                summed, _ = masked_reverse_kl_sum(logits, teacher_logits, counts)
                (summed * scale).backward()
                local_kl += summed.detach().double()
            if features is not None:
                reused_chunks += features.shape[0]
        norm = optimizer.step(1.).item()
        numerator, = global_sum([local_kl.item()])
        if not math.isfinite(numerator):
            raise RuntimeError("Nonfinite training KL")
        effective_steps += int(norm > 0)
        total_actions += int(actions)
        episodes += int(finished)
        wins += int(successes)
        steps = step
        if rank == 0:
            row = dict(step=step, unix=time.time(), valid_actions=int(actions), total_actions=total_actions,
                       valid_tokens=int(actions)*7, reverse_kl=numerator/(7*actions), grad_norm=norm,
                       seconds=time.monotonic()-started_step, rollout_seconds=rollout_seconds, episodes=episodes, successes=wins)
            with (args.output / "training_metrics.jsonl").open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(row, allow_nan=False) + "\n")
            if step == 1 or step % 10 == 0:
                print(json.dumps(row), flush=True)
        if step % 40 == 0 and rank == 0:
            runtime.save_student(args.output / "latest_weights.pt", step)
    if effective_steps == 0:
        raise RuntimeError("No nonzero optimizer update completed")
    after = monitor(runtime.student, panel)
    total_reused, = global_sum([reused_chunks])
    peak_memory = torch.cuda.max_memory_allocated()
    if rank == 0:
        runtime.save_student(args.output / "latest_weights.pt", steps)
        def state(path):
            return torch.load(path, mmap=True, weights_only=True, map_location="cpu")["models"]["policy"]["state_dict"]
        names = [n for n, param in runtime.student.named_parameters() if param.requires_grad]
        initial, final = state(args.student), state(args.output / "latest_weights.pt")
        changed = changed_policy_tensors(initial, final, names)
        changed_frozen = verify_frozen_vision(initial, final, runtime.frozen_vision_names)
        if changed == 0:
            raise RuntimeError("Exported student did not change any trainable actor tensor")
    import torch.distributed as dist
    dist.barrier()
    receipt.update(updates_completed=steps, effective_updates=effective_steps, finished_unix=time.time(),
                   peak_training_allocated_bytes=peak_memory)
    atomic_json(receipt_path, receipt)
    dist.barrier()
    if rank == 0:
        result = dict(updates_completed=steps, effective_updates=effective_steps, target_updates=args.updates,
                      seed=args.seed, learning_rate=args.lr, chunks_per_rank=args.chunks_per_rank,
                      micro_batch=args.micro_batch, world_size=world, actual_training_actions=total_actions,
                      training_episodes=episodes, training_successes=wins, initial_panel_kl=before,
                      final_panel_kl=after, changed_actor_tensors=changed,
                      trainable_actor_tensors=len(names), frozen_vision_tensors=len(runtime.frozen_vision_names),
                      changed_frozen_vision_tensors=changed_frozen, freeze_student_vision=args.freeze_student_vision,
                      reuse_student_vision=args.reuse_student_vision, reuse_teacher_vision=args.reuse_teacher_vision,
                      student_vision_reused_training_chunks=int(total_reused), student_vision_cache_bytes_per_chunk=bytes_per_chunk,
                      teacher_vision_reused_training_chunks=int(total_reused) if args.reuse_teacher_vision else 0,
                      vision_replay_audit=replay_audit, rank0_peak_training_allocated_bytes=peak_memory,
                      training_started_unix=started, completed_unix=time.time(),
                      stop_reason="target_updates" if steps == args.updates else "deadline",
                      checkpoint=str(args.output / "latest_weights.pt"))
        atomic_json(args.output / "training_result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--chunks-per-rank", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--freeze-student-vision", action="store_true")
    parser.add_argument("--reuse-student-vision", action="store_true")
    parser.add_argument("--reuse-teacher-vision", action="store_true")
    parser.add_argument("--deadline-unix", type=float, default=math.inf)
    args = parser.parse_args()
    if (not 0 < args.micro_batch <= args.chunks_per_rank or args.updates < 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Require positive updates, lr and micro-batch <= chunks-per-rank")
    if args.reuse_student_vision and not args.freeze_student_vision or args.reuse_teacher_vision and not args.reuse_student_vision:
        parser.error("Student reuse requires frozen vision; teacher reuse also requires student reuse")
    if args.student.samefile(args.teacher):
        parser.error("Student and teacher checkpoints must differ")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4 or int(os.environ["LOCAL_RANK"]) != rank or rank not in range(world):
        raise RuntimeError("This probe expects one four-rank local group")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from task0_distill_runtime import Task0Runtime, bind_rank_egl
    bind_rank_egl(rank)
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        runtime = Task0Runtime(args.student, args.teacher, rank=rank, world_size=world,
                               seed=args.seed, deadline=args.deadline_unix, freeze_student_vision=args.freeze_student_vision,
                               reuse_student_vision=args.reuse_student_vision, reuse_teacher_vision=args.reuse_teacher_vision)
        try:
            run(args, runtime, rank, world)
        finally:
            runtime.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
