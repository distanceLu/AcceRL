"""Replay identical LIBERO actions in fresh OSMesa and EGL processes.

Run with the project's Python, for example:
    python examples/pi05_libero/compare_rendering.py --render-gpu GPU-... --entry accerl
Use --entry openpi for the standalone adapter or --backend osmesa for a CPU smoke test.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
ENV_DIR = Path("/mnt/data1/lcx1/env_pi")


def make_environment(args):
    from openpi.shared.libero_rendering import prepare_evaluation

    prepare_evaluation(args.backend, args.render_gpu, "cpu")
    options = dict(task_suite_name="libero_spatial", task_id=args.task_id, seed=args.seed,
                   cycle_init_states=True, hard_reset=False)
    if args.entry == "accerl":
        from accerl.envs.libero import make_env

        env, _ = make_env(args.libero_repo_dir, **options)
        return env

    from openpi.policies.libero_adapter import Pi05LiberoAdapter

    adapter = Pi05LiberoAdapter(libero_repo_dir=args.libero_repo_dir, device="cpu",
                                  assets_dir=args.assets_dir)
    return adapter.make_libero_env(**options)


def record_frame(trace, env, obs):
    state = env.get_sim_state()
    if not np.isfinite(state).all():
        raise ValueError("Invalid MuJoCo state")
    trace["state"].append(state.copy())
    for key in CAMERAS:
        frame = obs[key]
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8 or not np.ptp(frame):
            raise ValueError(f"Invalid or blank camera frame: {key}")
        trace[key].append(frame.copy())


def replay(args):
    np.random.seed(args.seed)
    actions = np.random.default_rng(args.seed).uniform(-0.1, 0.1, (args.episodes, args.steps, 7))
    actions[:, :, -1] = -1
    trace = {key: [] for key in ("state", "initial_state", "outcomes", *CAMERAS)}
    reset_times, step_times = [], []
    started = time.perf_counter()
    env = make_environment(args)
    startup = time.perf_counter() - started
    try:
        for episode in actions:
            started = time.perf_counter()
            obs = env.reset()
            reset_times.append(time.perf_counter() - started)
            trace["initial_state"].append(obs["init_state_index"])
            record_frame(trace, env, obs)
            for action in episode:
                started = time.perf_counter()
                obs, reward, done, *rest = env.step(action)
                step_times.append(time.perf_counter() - started)
                truncated = rest[0] if len(rest) == 2 else False
                trace["outcomes"].append((reward, done, truncated, env.check_success()))
                record_frame(trace, env, obs)
                if done or truncated:
                    break
    finally:
        env.close()

    seconds = sum(step_times) + sum(reset_times)
    print(json.dumps({
        "backend": args.backend, "entry": args.entry, "task_id": args.task_id,
        "initial_states": trace["initial_state"], "startup_seconds": startup,
        "reset_ms_p50_p95": (np.percentile(reset_times, [50, 95]) * 1000).tolist(),
        "step_ms_p50_p95": (np.percentile(step_times, [50, 95]) * 1000).tolist(),
        "steps_per_second": len(step_times) / sum(step_times),
        "steps_per_second_with_reset": len(step_times) / seconds,
    }), flush=True)
    if args.trace:
        np.savez(args.trace, seconds=seconds, **trace)


def compare(cpu_path, gpu_path):
    with np.load(cpu_path) as cpu, np.load(gpu_path) as gpu:
        np.testing.assert_array_equal(cpu["initial_state"], gpu["initial_state"])
        np.testing.assert_array_equal(cpu["outcomes"], gpu["outcomes"])
        np.testing.assert_allclose(cpu["state"], gpu["state"], rtol=0, atol=1e-7)
        differences = {}
        for key in CAMERAS:
            delta = np.abs(cpu[key].astype(np.int16) - gpu[key])
            differences[key] = {"mean_abs_error": float(delta.mean()), "max_abs_error": int(delta.max())}
        print(json.dumps({"physics_and_outcomes_match": True, "pixel_differences": differences,
                          "egl_speedup_with_reset": float(cpu["seconds"] / gpu["seconds"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=("accerl", "openpi"), default="accerl")
    parser.add_argument("--backend", choices=("compare", "osmesa", "egl"), default="compare")
    parser.add_argument("--render-gpu", help="Physical GPU UUID for EGL")
    parser.add_argument("--task-id", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--libero-repo-dir", default="/mnt/data1/LIBERO")
    parser.add_argument("--assets-dir", default=str(ENV_DIR / "weights/pi05_libero_pt/assets"))
    parser.add_argument("--trace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.episodes, args.steps) < 1 or min(args.task_id, args.seed) < 0:
        parser.error("Episodes and steps must be positive, task ID and seed nonnegative")
    if args.backend != "osmesa" and not args.render_gpu:
        parser.error("--render-gpu GPU-... is required for EGL")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(ENV_DIR / "libero"))
    os.environ.setdefault("OPENPI_DATA_HOME", str(ENV_DIR / "cache/openpi"))
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.backend != "compare":
        replay(args)
        return
    with tempfile.TemporaryDirectory() as folder:
        cpu, gpu = Path(folder) / "cpu.npz", Path(folder) / "gpu.npz"
        for backend, path in (("osmesa", cpu), ("egl", gpu)):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--backend", backend, "--trace", str(path)],
                           check=True)
        compare(cpu, gpu)


if __name__ == "__main__":
    main()
