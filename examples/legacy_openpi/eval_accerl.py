#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
from datetime import datetime


REPO = Path(__file__).resolve().parents[2]
ENV_DIR = Path("/mnt/data1/lcx1/env_pi")
LIBERO = Path("/mnt/data1/LIBERO")
LIBERO_MODEL = ENV_DIR / "weights/pi05_libero_pt/model.safetensors"
BASE_MODEL = ENV_DIR / "weights/pi05_base_pt/model.safetensors"
ASSETS = LIBERO_MODEL.parent / "assets"
CKPT_ROOT = REPO / "output/legacy_openpi/checkpoints"

for name, value in {
    "OPENPI_DATA_HOME": ENV_DIR / "cache/openpi",
    "LIBERO_CONFIG_PATH": ENV_DIR / "libero",
    "NUMBA_CACHE_DIR": ENV_DIR / "cache/numba",
    "MPLCONFIGDIR": ENV_DIR / "cache/matplotlib",
    "XDG_CACHE_HOME": ENV_DIR / "cache",
    "NUMBA_DISABLE_JIT": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
}.items():
    os.environ.setdefault(name, str(value))

sys.dont_write_bytecode = True
sys.path.insert(0, str(LIBERO))

import numpy as np
import torch

from accerl.legacy.rl import libero_rendering
from accerl.legacy.AcceRL_run.pi05_utils import (
    Pi05AcceRLConfig,
    build_pi05_actor_critic,
    postprocess_action_chunk,
    prepare_one_obs,
    run_rollout_forward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare pi0.5 policies on fixed LIBERO evaluation tasks.")
    parser.add_argument("--models", nargs="+", choices=["pi05_base", "pi05_libero", "accerl"],
                        default=["pi05_base", "pi05_libero", "accerl"])
    parser.add_argument("--base-ckpt", type=Path, default=BASE_MODEL)
    parser.add_argument("--libero-ckpt", type=Path, default=LIBERO_MODEL)
    parser.add_argument("--accerl-ckpt", type=Path, default=None,
                        help="AcceRL trainable.pt, complete DeepSpeed model-state file, or step directory. Default: latest.")
    parser.add_argument("--accerl-init-ckpt", type=Path, default=LIBERO_MODEL)
    parser.add_argument("--accerl-trainable-scope", choices=["action_expert_and_heads", "rl_heads_only", "full_model"],
                        default="action_expert_and_heads")
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--benchmark", default="libero_spatial",
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"])
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per task and model.")
    parser.add_argument("--max-episode-steps", type=int, default=300)
    parser.add_argument("--execute-horizon", type=int, default=1)
    parser.add_argument("--num-denoise-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=REPO / "output/legacy_openpi/eval")
    libero_rendering.add_render_arguments(parser)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_episode_steps < 1 or args.num_denoise_steps < 1:
        parser.error("episodes, max-episode-steps and num-denoise-steps must be positive")
    if not 1 <= args.execute_horizon <= 10 or args.seed < 0 or min(args.task_ids) < 0:
        parser.error("execute-horizon must be 1..10; seed and task IDs must be nonnegative")
    if len(set(args.models)) != len(args.models) or len(set(args.task_ids)) != len(args.task_ids):
        parser.error("models and task IDs must be unique")
    return args


def resolve_accerl_checkpoint(path: Path | None) -> Path:
    path = CKPT_ROOT if path is None else path
    if path.is_dir() and (path / "latest.json").is_file():
        tag = json.loads((path / "latest.json").read_text())["tag"]
        path = path / f"{tag}-trainable.pt"
    elif path.is_dir():
        path = path / "mp_rank_00_model_states.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def load_policy(args: argparse.Namespace, label: str, checkpoints: dict[str, str]):
    initial_path = args.accerl_init_ckpt if label == "accerl" else Path(checkpoints[label])
    cfg = Pi05AcceRLConfig(
        checkpoint_path=str(initial_path),
        reference_dir=str(args.assets_dir / "physical-intelligence/libero"),
        assets_dir=str(args.assets_dir),
        libero_repo_dir=str(LIBERO),
        checkpoint_uses_extra_delta_transform=False,
        num_denoise_steps=args.num_denoise_steps,
        action_chunk_steps=args.execute_horizon,
        trainable_scope=args.accerl_trainable_scope,
    )
    adapter, model, nested = build_pi05_actor_critic(cfg, device=args.device)
    if label == "accerl":
        checkpoint = Path(checkpoints[label])
        if checkpoint.name == "mp_rank_00_model_states.pt":
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)["module"]
            model.load_state_dict(state, strict=True)
        else:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
            if set(state) != expected:
                raise RuntimeError(
                    f"AcceRL checkpoint does not match requested trainable scope. "
                    f"Missing: {sorted(expected - set(state))[:10]}, extra: {sorted(set(state) - expected)[:10]}"
                )
            model.load_state_dict(state, strict=False)
        del state
    model.eval()
    print(f"Loaded {label}: {checkpoints[label]}", flush=True)
    return adapter, model, nested


def evaluate_task(args, label, adapter, nested, task_id):
    env = adapter.make_libero_env(task_suite_name=args.benchmark, task_id=task_id,
                                  seed=args.seed, cycle_init_states=True)
    rows = []
    try:
        for episode in range(args.episodes):
            episode_seed = args.seed + episode
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            observation = env.reset()
            initial_state = int(observation["init_state_index"])
            steps = 0
            reward_sum = 0.0
            success = False
            ended = False
            while steps < args.max_episode_steps and not ended:
                model_obs = prepare_one_obs(adapter, observation, adapter.default_prompt)
                with torch.no_grad():
                    rollout = run_rollout_forward(nested, model_obs, deterministic=True, return_values=False)
                actions = postprocess_action_chunk(adapter, rollout.actions, observation,
                                                  min(args.execute_horizon, args.max_episode_steps - steps))
                for action in actions:
                    result = env.step(action)
                    if len(result) == 5:
                        observation, reward, terminated, truncated, info = result
                        done = terminated or truncated
                    else:
                        observation, reward, done, info = result
                    steps += 1
                    reward_sum += float(reward)
                    success = bool(env.check_success())
                    ended = success or bool(done) or steps >= args.max_episode_steps
                    if ended:
                        break
            row = {"model": label, "task_id": task_id, "episode": episode,
                   "seed": episode_seed, "init_state_index": initial_state, "success": success,
                   "env_steps": steps, "return": reward_sum}
            rows.append(row)
            print(json.dumps(row), flush=True)
            yield row
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    libero_rendering.prepare_evaluation(args.render_backend, args.render_gpu, device=args.device)
    checkpoints = {}
    for label in args.models:
        path = (resolve_accerl_checkpoint(args.accerl_ckpt) if label == "accerl"
                else args.base_ckpt if label == "pi05_base" else args.libero_ckpt)
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}. Download/convert the model or specify its checkpoint path.")
        checkpoints[label] = str(path.resolve())
    if "accerl" in checkpoints and not args.accerl_init_ckpt.is_file():
        raise FileNotFoundError(args.accerl_init_ckpt)

    out = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(checkpoints=checkpoints, sampling_method="flow_ode", camera_resolution=256,
                  checkpoint_uses_extra_delta_transform=False)
    (out / "args.json").write_text(json.dumps(config, indent=2))
    summaries = []
    print(f"Results directory: {out}", flush=True)
    with (out / "episodes.jsonl").open("w") as episode_file:
        for label in args.models:
            adapter, model, nested = load_policy(args, label, checkpoints)
            for task_id in args.task_ids:
                rows = []
                for row in evaluate_task(args, label, adapter, nested, task_id):
                    episode_file.write(json.dumps(row) + "\n")
                    episode_file.flush()
                    rows.append(row)
                successes = sum(row["success"] for row in rows)
                summary = {"model": label, "checkpoint": checkpoints[label], "task_id": task_id,
                           "episodes": len(rows), "successes": successes,
                           "success_rate": successes / len(rows),
                           "success_rate_percent": 100 * successes / len(rows),
                           "mean_env_steps": float(np.mean([row["env_steps"] for row in rows]))}
                summaries.append(summary)
                (out / "results.json").write_text(json.dumps(summaries, indent=2))
                print(json.dumps(summary, indent=2), flush=True)
            del adapter, nested, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
