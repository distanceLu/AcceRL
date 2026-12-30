#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from datetime import datetime


REPO = Path(__file__).resolve().parent
ENV_DIR = Path("/mnt/data1/lcx1/env_pi")
LIBERO = Path("/mnt/data1/LIBERO")
CKPT_ROOT = REPO / "output/checkpoints"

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

import numpy as np
import torch

from accerl.core.config import load_config
from accerl.core.interfaces import BackendSpec
from accerl.envs.libero import add_render_arguments
from accerl.runtime.evaluator import evaluate_task
from accerl.runtime.checkpoint import metadata_path


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    selected, _ = pre.parse_known_args()
    config = load_config(selected.config)
    backend = BackendSpec(config["factory"], {}).backend()
    parser = argparse.ArgumentParser(description="Evaluate a policy on LIBERO tasks.")
    parser.add_argument("--config")
    add_render_arguments(parser)
    parser.add_argument("--libero-repo-dir", type=Path, default=config.get("defaults", {}).get("libero_repo_dir", LIBERO))
    labels = [*getattr(backend, "baseline_labels", ()), "accerl"]
    parser.add_argument("--models", nargs="+", choices=labels, default=labels)
    if hasattr(backend, "add_eval_arguments"):
        backend.add_eval_arguments(parser)
    parser.add_argument("--accerl-ckpt", type=Path, default=None,
                        help="AcceRL weights, DeepSpeed step directory, run directory, or experiment root.")
    parser.add_argument("--benchmark", default="libero_spatial",
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"])
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per task and model.")
    parser.add_argument("--max-episode-steps", type=int, default=300)
    parser.add_argument("--execute-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=REPO / "output/eval")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_episode_steps < 1:
        parser.error("episodes and max-episode-steps must be positive")
    if args.execute_horizon < 1 or args.seed < 0 or min(args.task_ids) < 0:
        parser.error("execute-horizon must be positive; seed and task IDs must be nonnegative")
    if len(set(args.models)) != len(args.models) or len(set(args.task_ids)) != len(args.task_ids):
        parser.error("models and task IDs must be unique")
    return args


def resolve_accerl_checkpoint(path: Path | None, benchmark: str = "libero_spatial", task_id: int = 0) -> Path:
    path = CKPT_ROOT if path is None else path
    if path.is_dir():
        task_dir = path / benchmark / f"task_{task_id}"
        manifest = max(task_dir.glob("*/latest.json"), default=None)
        if manifest is None and (path / "latest.json").is_file() and not (path / benchmark).is_dir():
            # A specific run directory or a legacy experiment root.
            manifest = path / "latest.json"
        if manifest is not None:
            tag = json.loads(manifest.read_text())["tag"]
            path = manifest.parent / f"{tag}-trainable.pt"
        elif (path / "mp_rank_00_model_states.pt").is_file():
            path = path / "mp_rank_00_model_states.pt"
        else:
            raise FileNotFoundError(f"No saved checkpoint for {benchmark}/task_{task_id} under {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def load_policy(args, label, checkpoints):
    config = load_config(args.config)
    factory = config["factory"]
    checkpoint = Path(checkpoints[label])
    sidecar = metadata_path(checkpoint)
    if label == "accerl" and sidecar.is_file():
        spec = BackendSpec(**json.loads(sidecar.read_text()))
        if spec.factory != factory:
            raise ValueError("Checkpoint backend differs from configuration; select its --config")
    else:
        backend = BackendSpec(factory, {}).backend()
        spec = BackendSpec(factory, backend.legacy_eval_options(args, label, checkpoints))
    backend = spec.backend()
    policy = backend.build_policy(spec.options, "eval", args.device)
    if label == "accerl":
        full = checkpoint.name == "mp_rank_00_model_states.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=not full)
        policy.load_weights(state["module"] if full else state, full=full)
    policy.model.eval()
    print(f"Loaded {label}: {checkpoint}", flush=True)
    return backend.build_io(spec.options), policy


def main() -> None:
    args = parse_args()
    if getattr(args, "render_backend", "osmesa") == "egl":
        from openpi.shared.libero_rendering import prepare_evaluation

        prepare_evaluation(args.render_backend, args.render_gpu, args.device)
    else:
        os.environ.update(ACCERL_RENDER_BACKEND="osmesa", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
    backend = BackendSpec(load_config(args.config)["factory"], {}).backend()
    checkpoints = {}
    for label in args.models:
        if label == "accerl":
            path = args.accerl_ckpt
            if path is None or path.is_dir():
                path = resolve_accerl_checkpoint(path, args.benchmark, args.task_ids[0])
        else:
            path = backend.baseline_path(args, label)
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}. Download/convert the model or specify its checkpoint path.")
        checkpoints[label] = str(path.resolve())

    out = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(checkpoints=checkpoints, deterministic=True)
    (out / "args.json").write_text(json.dumps(config, indent=2))
    summaries = []
    print(f"Results directory: {out}", flush=True)
    with (out / "episodes.jsonl").open("w") as episode_file:
        for label in args.models:
            io, policy = load_policy(args, label, checkpoints)
            for task_id in args.task_ids:
                rows = []
                for row in evaluate_task(args, label, io, policy, task_id):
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
            del io, policy
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
