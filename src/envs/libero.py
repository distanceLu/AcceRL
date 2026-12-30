import os
from pathlib import Path
import torch
import signal
from typing import Any

import numpy as np


def add_render_arguments(parser):
    # The generic runtime can be installed without the optional pi05 dependency.
    try:
        from openpi.shared.libero_rendering import add_render_arguments as add_options
    except ModuleNotFoundError as exc:
        if exc.name not in {"openpi", "openpi.shared", "openpi.shared.libero_rendering"}:
            raise
        if os.getenv("ACCERL_RENDER_BACKEND", os.getenv("MUJOCO_GL")) == "egl":
            parser.error("EGL requires the OpenPI rendering module")
        parser.set_defaults(render_backend="osmesa", render_gpu="inference")
        return
    add_options(parser)


def reset_env(env: Any, timeout_seconds: float) -> dict[str, Any]:
    def handle_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"LIBERO reset exceeded {timeout_seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, handle_timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        result = env.reset()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
    return result[0] if isinstance(result, tuple) else result


def step_env(env: Any, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
    result = env.step(action)
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        return observation, float(reward), bool(terminated), bool(truncated), info
    observation, reward, done, info = result
    return observation, float(reward), bool(done), False, info


def make_env(repo_dir, task_suite_name: str = "libero_spatial", task_id: int = 0, **kwargs: Any) -> Any:
    """Create a Libero environment from the configured Libero repository."""

    import sys

    libero_repo_dir = Path(repo_dir)
    if str(libero_repo_dir) not in sys.path:
        sys.path.insert(0, str(libero_repo_dir))

    backend = os.getenv("ACCERL_RENDER_BACKEND", os.getenv("MUJOCO_GL", "osmesa"))
    if backend == "egl":
        from openpi.shared.libero_rendering import prepare_environment, verify_renderer

        prepare_environment()
    try:
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError as exc:
        raise ImportError(
            f"Could not import LIBERO from {libero_repo_dir}. "
            "Use the Libero environment and ensure the repo path is on PYTHONPATH."
        ) from exc

    benchmark_dict = benchmark.get_benchmark_dict()
    if task_suite_name not in benchmark_dict:
        raise KeyError(f"Unknown Libero task suite {task_suite_name!r}; available: {list(benchmark_dict)}")
    task_suite = benchmark_dict[task_suite_name]()
    task = task_suite.get_task(task_id)
    task_language = str(task.language).strip()
    if not task_language:
        raise ValueError(f"LIBERO task {task_suite_name}/{task_id} has an empty language instruction")
    bddl_file = Path(task.bddl_file)
    if not bddl_file.exists():
        fallback_candidates = [
            libero_repo_dir / "libero" / "libero" / "bddl_files" / task_suite_name / bddl_file.name,
            libero_repo_dir / "libero" / "bddl_files" / task_suite_name / bddl_file.name,
            libero_repo_dir / "bddl_files" / task_suite_name / bddl_file.name,
        ]
        for fallback in fallback_candidates:
            if fallback.exists():
                bddl_file = fallback
                break
    seed = kwargs.pop("seed", 0) if "seed" in kwargs else 0
    cycle_init_states = bool(kwargs.pop("cycle_init_states", False))
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=kwargs.pop("camera_heights", 256),
        camera_widths=kwargs.pop("camera_widths", 256),
        ignore_done=kwargs.pop("ignore_done", True),
        **kwargs,
    )
    if backend == "egl":
        try:
            env.renderer_info = verify_renderer(env)
        except Exception:
            env.close()
            raise
    if hasattr(env, "seed"):
        env.seed(seed)

    try:
        init_states = task_suite.get_task_init_states(task_id)
    except Exception as exc:
        # LIBERO's loader predates PyTorch 2.6, where torch.load changed its
        # default to weights_only=True. These repository-provided benchmark
        # states contain NumPy arrays and therefore require the legacy mode.
        if "Weights only load failed" not in str(exc):
            raise
        from libero.libero import get_libero_path

        init_states_path = os.path.join(
            get_libero_path("init_states"),
            task.problem_folder,
            task.init_states_file,
        )
        init_states = torch.load(init_states_path, weights_only=False)
    if len(init_states) == 0:
        raise ValueError(f"LIBERO task {task_suite_name}/{task_id} has no benchmark initial states")
    initial_state_index = seed % len(init_states)
    reset_count = 0
    original_reset = env.reset

    def reset_to_benchmark_state() -> Any:
        nonlocal reset_count
        original_reset()
        state_index = (initial_state_index + reset_count) % len(init_states) if cycle_init_states else initial_state_index
        observation = env.set_init_state(np.asarray(init_states[state_index]))
        reset_count += 1
        for _ in range(15):
            zero_action = np.zeros(7, dtype=np.float32)
            zero_action[-1] = -1.0
            observation, *_ = env.step(zero_action)
        if isinstance(observation, tuple):
            observation = observation[0]
        observation = dict(observation)
        observation["task_description"] = task_language
        observation["init_state_index"] = state_index
        return observation

    env.reset = reset_to_benchmark_state
    print(
        {
            "event": "libero_env_initialized",
            "task_suite": task_suite_name,
            "task_id": task_id,
            "task_name": task.name,
            "task_language": task_language,
            "seed": seed,
            "init_state_index": initial_state_index,
            "cycle_init_states": cycle_init_states,
            "camera_resolution": [256, 256],
            "renderer": getattr(env, "renderer_info", {"backend": backend, "physics": "cpu"}),
            "bddl_file": str(bddl_file),
        },
        flush=True,
    )
    return env, task_language
