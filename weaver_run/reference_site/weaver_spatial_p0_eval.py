"""Sharded 4-GPU WEAVER P0 evaluator for public LIBERO-Spatial single-image checkpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def select_eval_device(visible, index):
    devices = [value.strip() for value in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or not 0 <= index < len(devices):
        raise ValueError("Select one available CUDA device from the inherited job lease")
    return devices[index]


def shard_cases(cases, shard_index, num_shards):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard specification: {shard_index}/{num_shards}")
    return [case for idx, case in enumerate(cases) if idx % num_shards == shard_index]


def summarize_rows(rows, modes):
    by_mode = {}
    per_task = {}
    for mode in modes:
        mrows = [r for r in rows if r["mode"] == mode]
        succ = sum(1 for r in mrows if r["success"])
        by_mode[mode] = {
            "successes": succ,
            "episodes": len(mrows),
            "success_rate": (succ / len(mrows)) if mrows else 0.0,
        }
    for tid in sorted({int(r.get("task_id", 0)) for r in rows}):
        tentry = {}
        for mode in modes:
            trows = [r for r in rows if r["mode"] == mode and int(r.get("task_id", 0)) == tid]
            succ = sum(1 for r in trows if r["success"])
            tentry[mode] = {
                "successes": succ,
                "episodes": len(trows),
                "success_rate": (succ / len(trows)) if trows else 0.0,
            }
        per_task[str(tid)] = tentry
    return by_mode, per_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weaver-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=Path("/mnt/data/lcx1/dong/WEAVER/library/models/Openvla-oft-SFT-libero-spatial-traj1"),
    )
    parser.add_argument("--num-images-in-input", type=int, default=1)
    parser.add_argument("--all-spatial-tasks", action="store_true")
    parser.add_argument("--lease-device-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=["greedy", "stochastic"], default=["greedy", "stochastic"])
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()

    weaver_root = args.weaver_root.resolve()
    sys.path.insert(0, str(weaver_root))
    sys.path.insert(0, str(weaver_root / "weaver_run" / "engine"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if os.environ.get("ACCERL_EVAL_RENDER_BACKEND", "egl") != "egl":
        raise ValueError("WEAVER P0 evaluator requires EGL")

    from frozen_policy_eval import atomic_json, digest, make_plan, verify_single_gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = select_eval_device(
        os.environ.get("CUDA_VISIBLE_DEVICES", ""), args.lease_device_index
    )
    gpu = verify_single_gpu()

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("TensorFlow is still allowed to allocate evaluator GPU memory")

    import numpy as np
    import torch
    from environment_rendering import verify_environment_renderer
    from experiments.robot.libero.libero_utils import GenerateConfig
    from initial_state_env import initial_state_pool_metadata, reset_with_initial_state
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK
    from rl.actor_critic_model_discrete import ActorCritic
    from rl.libero_env import LiberoEnvWrapper
    from rl.utils import prepare_one_obs

    descriptors = [
        {"name": n, "sha256": "0" * 64, "metadata": {}, "path": "case-template"}
        for n in ("baseline", "final")
    ]
    all_cases = make_plan(
        descriptors,
        benchmark="libero_spatial",
        modes=args.modes,
        all_spatial_tasks=args.all_spatial_tasks,
    )["cases"]
    cases = shard_cases(all_cases, args.shard_index, args.num_shards)

    ckpt_dir = args.pretrained_checkpoint.resolve()
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Pretrained checkpoint missing: {ckpt_dir}")
    identity = dict(
        protocol="weaver_public_p0_eval_v1",
        pretrained_checkpoint=str(ckpt_dir),
        num_images_in_input=args.num_images_in_input,
        all_spatial_tasks=bool(args.all_spatial_tasks),
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        cases_sha256=digest(cases),
        modes=args.modes,
        action_horizon=220,
        reset_steps=10,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(identity=identity, gpu=gpu, complete=False, rows=[])
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("Existing WEAVER P0 shard differs from requested identity")
    rows = result["rows"]
    if result["complete"]:
        return

    cfg = GenerateConfig(
        pretrained_checkpoint=str(ckpt_dir),
        use_l1_regression=False,
        use_diffusion=False,
        use_film=False,
        num_images_in_input=args.num_images_in_input,
        use_proprio=False,
        load_in_8bit=False,
        load_in_4bit=False,
        center_crop=True,
        num_open_loop_steps=NUM_ACTIONS_CHUNK,
        unnorm_key="libero_spatial_no_noops",
        checkpoint2=None,
    )
    torch.manual_seed(0)
    dtype = torch.bfloat16
    model = ActorCritic(cfg, torch_dtype=dtype).cuda().eval()
    model.requires_grad_(False)
    if cfg.unnorm_key not in model.vla.norm_stats:
        raise ValueError(f"Pretrained base model lacks norm_stats for {cfg.unnorm_key!r}")

    envs = {}
    verified_renderer = False
    try:
        deadline = time.monotonic() + args.timeout_seconds
        for case in cases[len(rows):]:
            tid = int(case.get("task_id", 0))
            if tid not in envs:
                env = LiberoEnvWrapper(benchmark_name="libero_spatial", task_id=tid, image_size=224, render_mode="rgb_array")
                if not verified_renderer:
                    result["renderer"] = verify_environment_renderer()
                    verified_renderer = True
                pool = initial_state_pool_metadata(env)
                if pool["count"] != 50 or env.max_episode_steps != 220 or env.num_steps_wait != 10:
                    raise ValueError(f"Simulator or initial states differ for task {tid}")
                envs[tid] = env
            env = envs[tid]
            obs, reset_info = reset_with_initial_state(env, case["initial_state_id"], case["env_seed"])
            torch.manual_seed(case["action_seed"])
            torch.cuda.manual_seed_all(case["action_seed"])
            steps = chunks = 0
            total_return = 0.0
            token_hash = hashlib.sha256()
            while steps < 220:
                if time.monotonic() >= deadline:
                    raise TimeoutError("WEAVER P0 evaluation timed out")
                inputs = prepare_one_obs(cfg, model.processor, obs, env.task_description, dtype)
                with torch.inference_mode():
                    batch = model.prepare_inputs_batch([inputs])
                    logits, _ = model(batch)
                    _, tokens, actions = model.post_process(logits, deterministic=[case["deterministic"]])
                    actions_env = model.vla._unnormalize_actions(actions[0], cfg.unnorm_key).astype(np.float32)
                    token_hash.update(tokens.detach().cpu().contiguous().numpy().tobytes())
                chunks += 1
                for action in actions_env:
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    total_return += float(reward)
                    if not np.isfinite(total_return):
                        raise ValueError("Nonfinite evaluation return")
                    if terminated or truncated:
                        if truncated and not terminated and steps != 220:
                            raise ValueError(f"Unexpected early truncation at step {steps}")
                        success = bool(info.get("is_success", False))
                        row = dict(
                            case,
                            initial_state_hash=reset_info["initial_state_hash"],
                            reset_env_steps=reset_info["reset_env_steps"],
                            steps=steps,
                            action_chunks=chunks,
                            action_tokens_sha256=token_hash.hexdigest(),
                            episode_return=total_return,
                            success=success,
                            termination="success" if success else "horizon" if truncated else "terminated",
                        )
                        rows.append(row)
                        atomic_json(args.output, result)
                        if len(rows) % 10 == 0 or len(rows) == len(cases):
                            print(
                                f"[weaver-p0 shard {args.shard_index}/{args.num_shards}] "
                                f"{len(rows)}/{len(cases)} T{tid} {case['pair_id']} "
                                f"success={success} steps={steps}",
                                flush=True,
                            )
                        break
                    if steps == 220:
                        raise ValueError("Spatial environment did not truncate at action 220")
                else:
                    continue
                break
        result["complete"] = True
        by_mode, per_task = summarize_rows(rows, args.modes)
        result["by_mode"] = by_mode
        result["per_task"] = per_task
        atomic_json(args.output, result)
    finally:
        for env in envs.values():
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
