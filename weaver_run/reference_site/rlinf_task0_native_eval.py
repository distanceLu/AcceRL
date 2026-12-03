"""Evaluate an RLinf actor with WEAVER's official Task 0 cases and per-action cutoff."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


POOL_SHA = "d6c90cf807e9ed78cab49de59fe56ade565b000e0c1dbd7d85e0b7d8a448204e"


def select_eval_device(visible, index):
    devices = [value.strip() for value in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or not 0 <= index < len(devices):
        raise ValueError("Select one available CUDA device from the inherited job lease")
    return devices[index]


def wire_native_and_weaver(weaver_root):
    # Both trees ship 'prismatic' and 'experiments'. Pin the native policy package
    # first, then use WEAVER's simulator helpers from the admitted source worktree.
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("TensorFlow is still allowed to allocate evaluator GPU memory")
    import prismatic
    if Path(prismatic.__file__).resolve().is_relative_to(weaver_root):
        raise RuntimeError("RLinf evaluator imported the WEAVER copy of prismatic")
    sys.path.insert(1, str(weaver_root))
    from rl.libero_env import LiberoEnvWrapper
    from experiments.robot.libero import libero_utils
    if not Path(libero_utils.__file__).resolve().is_relative_to(weaver_root):
        raise RuntimeError("Simulator helpers did not load from the admitted WEAVER worktree")
    return LiberoEnvWrapper


def reference_cases(modes):
    from frozen_policy_eval import make_plan

    descriptors = [{"name": n, "sha256": "0" * 64, "metadata": {}, "path": "case-template"}
                   for n in ("baseline", "final")]
    return make_plan(descriptors, benchmark="libero_spatial", modes=modes)["cases"]


def native_observation(raw):
    import numpy as np
    from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image, quat2axisangle

    state = np.concatenate((raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"].copy()),
                            raw["robot0_gripper_qpos"]))
    return {"main_images": np.ascontiguousarray(get_libero_image(raw)),
            "wrist_images": np.ascontiguousarray(get_libero_wrist_image(raw)),
            "states": np.asarray(state, dtype=np.float32)}


def request_actions(model, observation, description, case):
    import numpy as np
    import torch

    batch = {key: torch.from_numpy(array).unsqueeze(0) for key, array in observation.items()}
    batch["task_descriptions"] = [description]
    with torch.inference_mode():
        actions, info = model.predict_action_batch(env_obs=batch, do_sample=not case["deterministic"],
                                                   temperature=1.0, top_k=0, calculate_logprobs=False,
                                                   calculate_values=False)
    actions = torch.as_tensor(actions).detach().float().cpu().numpy()
    tokens = info["forward_inputs"]["action_tokens"].detach().cpu().numpy()
    if actions.shape != (1, 8, 7) or tokens.shape != (1, 8, 7) or not np.isfinite(actions).all():
        raise ValueError("RLinf OFT returned an invalid action chunk or token layout")
    # LiberoEnvWrapper.step performs the gripper mapping.
    return actions[0], tokens[0]


def run_case(env, model, case, deadline, device="cuda"):
    import numpy as np
    import torch
    from initial_state_env import reset_with_initial_state

    observation, reset_info = reset_with_initial_state(env, case["initial_state_id"], case["env_seed"])
    torch.manual_seed(case["action_seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(case["action_seed"])
    steps = chunks = 0
    total_return = 0.0
    token_hash = hashlib.sha256()
    while steps < 220:
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen evaluation timed out")
        actions, tokens = request_actions(model, observation, env.task_description, case)
        chunks += 1
        token_hash.update(np.ascontiguousarray(tokens).tobytes())
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total_return += float(reward)
            if not np.isfinite(total_return):
                raise ValueError("Nonfinite evaluation return")
            if terminated or truncated:
                if truncated and not terminated and steps != 220:
                    raise ValueError("Unexpected early truncation")
                return dict(case, initial_state_hash=reset_info["initial_state_hash"],
                            reset_env_steps=reset_info["reset_env_steps"], steps=steps,
                            action_chunks=chunks, action_tokens_sha256=token_hash.hexdigest(),
                            episode_return=total_return, success=bool(info["is_success"]),
                            termination="success" if info["is_success"] else "horizon" if truncated else "terminated")
            if steps == 220:
                raise ValueError("Task 0 environment did not truncate at action 220")
    raise AssertionError("Episode ended without a terminal record")


def load_policy(config_dir, weights):
    import torch
    from hydra import compose, initialize_config_dir
    from rlinf.models import get_model

    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base="1.1"):
        cfg = compose(config_name="spatial_task0_async_colocated")
    policy = get_model(cfg.rollout.model)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        policy.load_state_dict(state, strict=True)
    return policy.to("cuda:0").eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weaver-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).resolve().parent / "rlinf_config")
    parser.add_argument("--lease-device-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="RLinf actor/model_state_dict/full_weights.pt for endpoint")
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=["greedy", "stochastic"], default=["greedy"])
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()
    if (args.weights is None) != (args.policy_step == 0) or args.policy_step < 0:
        parser.error("Supply --weights and a positive --policy-step together for the endpoint")
    weaver_root = args.weaver_root.resolve()
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != weaver_root]
    sys.path.insert(0, str(weaver_root / "weaver_run" / "engine"))
    from frozen_policy_eval import atomic_json, digest, file_sha, verify_single_gpu

    if os.environ.get("ACCERL_EVAL_RENDER_BACKEND", "egl") != "egl":
        raise ValueError("Task 0 comparator requires EGL")
    os.environ["CUDA_VISIBLE_DEVICES"] = select_eval_device(
        os.environ.get("CUDA_VISIBLE_DEVICES", ""), args.lease_device_index
    )
    gpu = verify_single_gpu()
    from environment_rendering import verify_environment_renderer
    from initial_state_env import initial_state_pool_metadata
    LiberoEnvWrapper = wire_native_and_weaver(weaver_root)

    class NativeInputEnv(LiberoEnvWrapper):
        def _prepare_obs(self, raw):
            # Keep RLinf's orientation and full 256px camera buffers for its own processor.
            return native_observation(raw)

    cases = reference_cases(args.modes)
    model_path = Path(os.environ["RLINF_SPATIAL_MODEL_DIR"]).resolve()
    lora_path = Path(os.environ["RLINF_SPATIAL_LORA_DIR"]).resolve()
    receipt = model_path.parent / "tensor_parity.json"
    if not model_path.is_dir() or not lora_path.is_dir() or not receipt.is_file():
        raise FileNotFoundError("Spatial model, adapter or exporter parity receipt is missing")
    provenance = dict(model_path=str(model_path), lora_path=str(lora_path), export_receipt_sha256=file_sha(receipt),
                      weights_path=str(args.weights.resolve()) if args.weights else None,
                      weights_sha256=file_sha(args.weights) if args.weights else None, policy_step=args.policy_step)
    identity = dict(protocol="rlinf_native_weaver_task0_v1", cases_sha256=digest(cases), modes=args.modes,
                    initial_pool_sha256=POOL_SHA, action_horizon=220, reset_steps=10,
                    stochastic_temperature=1.0, stochastic_top_k=0, **provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(identity=identity, gpu=gpu, complete=False, rows=[])
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("Existing result describes another checkpoint, mode or case plan")
    rows = result["rows"]
    if len(rows) > len(cases) or any(any(row[k] != v for k, v in case.items())
                                     for row, case in zip(rows, cases)):
        raise ValueError("Saved episodes do not match the official case order and seeds")
    if result["complete"]:
        if len(rows) != len(cases):
            raise ValueError("Incomplete episode set marked complete")
        return
    env = NativeInputEnv(benchmark_name="libero_spatial", task_id=0, image_size=224, render_mode="rgb_array")
    try:
        result["renderer"] = verify_environment_renderer()
        pool = initial_state_pool_metadata(env)
        if pool["count"] != 50 or pool["sha256"] != POOL_SHA or env.max_episode_steps != 220 or env.num_steps_wait != 10:
            raise ValueError("Simulator or initial states differ from the WEAVER Task 0 reference")
        model = load_policy(args.config_dir, args.weights)
        deadline = time.monotonic() + args.timeout_seconds
        for case in cases[len(rows):]:
            row = run_case(env, model, case, deadline)
            rows.append(row)
            atomic_json(args.output, result)
            print(f"{len(rows)}/{len(cases)} {case['pair_id']} success={row['success']} steps={row['steps']}", flush=True)
        result["complete"] = True
        result["by_mode"] = {mode: {"successes": sum(r["success"] for r in rows if r["mode"] == mode),
                                    "episodes": sum(r["mode"] == mode for r in rows)} for mode in args.modes}
        atomic_json(args.output, result)
    finally:
        env.close()


if __name__ == "__main__":
    main()
