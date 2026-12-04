"""Strict 220-action-cutoff RLinf evaluator for Spatial Task 0 A/B and Spatial-10 public checkpoints."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


TASK0_POOL_SHA = "d6c90cf807e9ed78cab49de59fe56ade565b000e0c1dbd7d85e0b7d8a448204e"


def select_eval_device(visible, index):
    devices = [value.strip() for value in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or not 0 <= index < len(devices):
        raise ValueError("Select one available CUDA device from the inherited job lease")
    return devices[index]


def shard_cases(cases, shard_index, num_shards):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard specification: {shard_index}/{num_shards}")
    return [case for idx, case in enumerate(cases) if idx % num_shards == shard_index]


def wire_native_and_weaver(weaver_root):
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


def reference_cases(modes, *, all_spatial_tasks=False):
    from frozen_policy_eval import make_plan

    descriptors = [
        {"name": n, "sha256": "0" * 64, "metadata": {}, "path": "case-template"}
        for n in ("baseline", "final")
    ]
    return make_plan(
        descriptors,
        benchmark="libero_spatial",
        modes=modes,
        all_spatial_tasks=all_spatial_tasks,
    )["cases"]


def weaver_preprocess_rgb(img):
    """Apply WEAVER's exact resize_image_for_policy (224) -> center_crop_image (0.9) transform."""
    import numpy as np
    from PIL import Image
    from experiments.robot.openvla_utils import center_crop_image, resize_image_for_policy

    resized = resize_image_for_policy(img, (224, 224))
    cropped = center_crop_image(Image.fromarray(resized).convert("RGB"))
    return np.ascontiguousarray(np.asarray(cropped, dtype=np.uint8))


def native_observation(raw, *, preprocess="rlinf"):
    import numpy as np
    from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image, quat2axisangle

    main_img = np.ascontiguousarray(get_libero_image(raw))
    wrist_img = np.ascontiguousarray(get_libero_wrist_image(raw))
    if preprocess == "weaver":
        main_img = weaver_preprocess_rgb(main_img)
        wrist_img = weaver_preprocess_rgb(wrist_img)
    elif preprocess != "rlinf":
        raise ValueError(f"Unsupported preprocess mode: {preprocess!r}")
    state = np.concatenate((
        raw["robot0_eef_pos"],
        quat2axisangle(raw["robot0_eef_quat"].copy()),
        raw["robot0_gripper_qpos"],
    ))
    return {
        "main_images": main_img,
        "wrist_images": wrist_img,
        "states": np.asarray(state, dtype=np.float32),
    }


def request_actions(model, observation, description, case):
    import numpy as np
    import torch

    batch = {key: torch.from_numpy(array).unsqueeze(0) for key, array in observation.items()}
    batch["task_descriptions"] = [description]
    with torch.inference_mode():
        actions, info = model.predict_action_batch(
            env_obs=batch,
            do_sample=not case["deterministic"],
            temperature=1.0,
            top_k=0,
            calculate_logprobs=False,
            calculate_values=False,
        )
    actions = torch.as_tensor(actions).detach().float().cpu().numpy()
    tokens = info["forward_inputs"]["action_tokens"].detach().cpu().numpy()
    if actions.shape != (1, 8, 7) or tokens.shape != (1, 8, 7) or not np.isfinite(actions).all():
        raise ValueError("RLinf OFT returned an invalid action chunk or token layout")
    return actions[0], tokens[0]


def run_case(env, model, case, deadline, device="cuda", *, action_fn=request_actions, expected_state_hash=None):
    import numpy as np
    import torch
    from initial_state_env import reset_with_initial_state

    observation, reset_info = reset_with_initial_state(env, case["initial_state_id"], case["env_seed"])
    if reset_info["reset_env_steps"] != 10 or (
            expected_state_hash is not None and reset_info["initial_state_hash"] != expected_state_hash):
        raise ValueError(f"Reset differs from the paired evaluation protocol: {case['pair_id']}")
    torch.manual_seed(case["action_seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(case["action_seed"])
    steps = chunks = 0
    total_return = 0.0
    token_hash = hashlib.sha256()
    while steps < 220:
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen evaluation timed out")
        actions, tokens = action_fn(model, observation, env.task_description, case)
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
                return dict(
                    case,
                    initial_state_hash=reset_info["initial_state_hash"],
                    reset_env_steps=reset_info["reset_env_steps"],
                    steps=steps,
                    action_chunks=chunks,
                    action_tokens_sha256=token_hash.hexdigest(),
                    episode_return=total_return,
                    success=bool(info["is_success"]),
                    termination="success" if info["is_success"] else "horizon" if truncated else "terminated",
                )
            if steps == 220:
                raise ValueError("Spatial environment did not truncate at action 220")
    raise AssertionError("Episode ended without a terminal record")


def load_policy(config_dir, config_name, weights, overrides=()):
    import torch
    from hydra import compose, initialize_config_dir
    from rlinf.models import get_model

    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base="1.1"):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    policy = get_model(cfg.rollout.model)
    load_audit = {"loaded_weights": False, "strict": True}
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        try:
            policy.load_state_dict(state, strict=True)
            load_audit = {"loaded_weights": True, "strict": True, "tensor_count": len(state)}
        except RuntimeError as exc:
            # FSDP full_weights can include/omit auxiliary value_head keys depending on save path.
            res = policy.load_state_dict(state, strict=False)
            bad_missing = [k for k in res.missing_keys if "value_head" not in k]
            bad_unexpected = [k for k in res.unexpected_keys if "value_head" not in k]
            if bad_missing or bad_unexpected:
                raise RuntimeError(
                    f"Non-value-head key mismatch loading {weights}: "
                    f"missing={bad_missing[:8]} unexpected={bad_unexpected[:8]}"
                ) from exc
            load_audit = {
                "loaded_weights": True,
                "strict": False,
                "tensor_count": len(state),
                "missing_value_keys": list(res.missing_keys),
                "unexpected_value_keys": list(res.unexpected_keys),
            }
    return policy.to("cuda:0").eval(), cfg, load_audit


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
    task_ids = sorted({int(r.get("task_id", 0)) for r in rows})
    for tid in task_ids:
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
    parser.add_argument("--config-dir", type=Path, default=Path(__file__).resolve().parent / "rlinf_config")
    parser.add_argument("--config-name", default="spatial10_public_traj1_async_colocated")
    parser.add_argument("--all-spatial-tasks", action="store_true")
    parser.add_argument("--preprocess", choices=("rlinf", "weaver"), default="rlinf")
    parser.add_argument("--lease-device-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Optional RLinf actor full_weights.pt for endpoint")
    parser.add_argument("--mujoco-337-package", type=Path)
    parser.add_argument("--paired-stage1c-shard", type=Path)
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=["greedy", "stochastic"], default=["greedy"])
    parser.add_argument("--override", action="append", default=[], help="Extra Hydra override(s)")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()
    if (args.weights is None) != (args.policy_step == 0) or args.policy_step < 0:
        parser.error("Supply --weights and a positive --policy-step together for the endpoint")

    weaver_root = args.weaver_root.resolve()
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != weaver_root]
    sys.path.insert(0, str(weaver_root / "weaver_run" / "engine"))
    from frozen_policy_eval import atomic_json, digest, file_sha, verify_single_gpu

    if os.environ.get("ACCERL_EVAL_RENDER_BACKEND", "egl") != "egl":
        raise ValueError("Spatial strict evaluator requires EGL")
    os.environ["CUDA_VISIBLE_DEVICES"] = select_eval_device(
        os.environ.get("CUDA_VISIBLE_DEVICES", ""), args.lease_device_index
    )
    gpu = verify_single_gpu()
    from environment_rendering import verify_environment_renderer
    from initial_state_env import initial_state_pool_metadata
    LiberoEnvWrapper = wire_native_and_weaver(weaver_root)
    from weaver_run.reference_site.weaver_spatial_p0_eval import engine_identity, read_stage1c_reference
    engine = engine_identity(args.mujoco_337_package) if args.mujoco_337_package else None

    preprocess_mode = args.preprocess

    class SpatialInputEnv(LiberoEnvWrapper):
        def _prepare_obs(self, raw):
            return native_observation(raw, preprocess=preprocess_mode)

    all_cases = reference_cases(args.modes, all_spatial_tasks=args.all_spatial_tasks)
    cases = shard_cases(all_cases, args.shard_index, args.num_shards)

    model, cfg, load_audit = load_policy(args.config_dir, args.config_name, args.weights, args.override)
    model_path = str(Path(str(cfg.rollout.model.model_path)).resolve())
    lora_raw = cfg.rollout.model.get("lora_path", None)
    lora_path = str(Path(str(lora_raw)).resolve()) if lora_raw else None

    identity = dict(
        protocol="rlinf_strict_spatial_eval_v1",
        config_name=args.config_name,
        all_spatial_tasks=bool(args.all_spatial_tasks),
        preprocess=args.preprocess,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        cases_sha256=digest(cases),
        modes=args.modes,
        action_horizon=220,
        reset_steps=10,
        stochastic_temperature=1.0,
        stochastic_top_k=0,
        model_path=model_path,
        lora_path=lora_path,
        num_images_in_input=int(cfg.rollout.model.num_images_in_input),
        weights_path=str(args.weights.resolve()) if args.weights else None,
        weights_sha256=file_sha(args.weights) if args.weights else None,
        policy_step=args.policy_step,
    )
    reference = {}
    if engine:
        identity["engine"] = engine
    if args.paired_stage1c_shard:
        if not engine or args.modes != ["greedy", "stochastic"] or args.preprocess != "weaver":
            raise ValueError("Full paired Spatial evaluation requires both modes, matched images, and MuJoCo 3.3.7")
        previous = read_stage1c_reference(args.paired_stage1c_shard, gpu, args.shard_index, model_path, all_cases=True)
        if len(cases) != len(previous) or any(
                any(old[key] != val for key, val in case.items()) for case, old in zip(cases, previous)):
            raise ValueError("RLinf cases differ from the ordered WEAVER seeds and IDs")
        reference = {r["pair_id"]: r["initial_state_hash"] for r in previous}
        identity["paired_stage1c_sha256"] = file_sha(args.paired_stage1c_shard)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(identity=identity, gpu=gpu, load_audit=load_audit, complete=False, rows=[])
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("Existing result describes another checkpoint, mode, shard, or preprocess plan")
    rows = result["rows"]
    if len(rows) > len(cases) or any(
        any(row[k] != v for k, v in case.items()) for row, case in zip(rows, cases)
    ):
        raise ValueError("Saved episodes do not match the official case order and seeds")
    if result["complete"]:
        if len(rows) != len(cases):
            raise ValueError("Incomplete episode set marked complete")
        return

    envs = {}
    verified_renderer = False
    try:
        deadline = time.monotonic() + args.timeout_seconds
        for case in cases[len(rows):]:
            tid = int(case.get("task_id", 0))
            if tid not in envs:
                env = SpatialInputEnv(benchmark_name="libero_spatial", task_id=tid, image_size=224, render_mode="rgb_array")
                if not verified_renderer:
                    result["renderer"] = verify_environment_renderer()
                    verified_renderer = True
                pool = initial_state_pool_metadata(env)
                if pool["count"] != 50 or env.max_episode_steps != 220 or env.num_steps_wait != 10:
                    raise ValueError(f"Simulator or initial states differ for task {tid}")
                if tid == 0 and not args.all_spatial_tasks and pool["sha256"] != TASK0_POOL_SHA:
                    raise ValueError("Task 0 initial-state pool SHA differs from reference")
                envs[tid] = env
            row = run_case(envs[tid], model, case, deadline, expected_state_hash=reference.get(case["pair_id"]))
            rows.append(row)
            atomic_json(args.output, result)
            if len(rows) % 10 == 0 or len(rows) == len(cases):
                print(
                    f"[shard {args.shard_index}/{args.num_shards} {args.preprocess}] "
                    f"{len(rows)}/{len(cases)} T{tid} {case['pair_id']} "
                    f"success={row['success']} steps={row['steps']}",
                    flush=True,
                )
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
