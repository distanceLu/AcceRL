"""Strict 220-action-cutoff RLinf evaluator for Spatial Task 0 A/B and Spatial-10 public checkpoints."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback


TASK0_POOL_SHA = "d6c90cf807e9ed78cab49de59fe56ade565b000e0c1dbd7d85e0b7d8a448204e"
LOCAL_TOKEN_HASH = "action_tokens_local_i64le_sha256"


class _EpisodeTokenHashes:
    """Keep native bytes and, when possible, hash local OFT IDs as little-endian int64."""

    def __init__(self):
        self.raw = hashlib.sha256()
        self.local = hashlib.sha256()
        self.offset = None

    def update(self, tokens):
        import numpy as np

        ids = np.ascontiguousarray(tokens)
        self.raw.update(ids.tobytes())
        if self.local is None:
            return
        # RLinf 28dea4b uses full vocabulary IDs. ActorCritic uses the 256-row
        # action head. Both hash the whole predicted chunk, including its unused tail.
        if ids.dtype.kind not in "iu" or ids.size != 8 * 7:
            self.local = None
            return
        low, high = int(ids.min()), int(ids.max())
        offset = 0 if low < 256 else 32000 - 256
        if low < offset or high >= offset + 256 or self.offset not in (None, offset):
            # An unknown format invalidates the whole canonical digest, not the raw one.
            self.local = None
            return
        self.offset = offset
        local_ids = ids.astype("<i8", copy=False)
        if offset:
            local_ids = (local_ids - offset).astype("<i8", copy=False)
        self.local.update(local_ids.tobytes())

    def fields(self):
        result = {"action_tokens_sha256": self.raw.hexdigest()}
        if self.local is not None and self.offset is not None:
            result[LOCAL_TOKEN_HASH] = self.local.hexdigest()
        return result


def select_eval_device(visible, index):
    devices = [value.strip() for value in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or not 0 <= index < len(devices):
        raise ValueError("Select one available CUDA device from the inherited job lease")
    return devices[index]


def shard_cases(cases, shard_index, num_shards):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard specification: {shard_index}/{num_shards}")
    return [case for idx, case in enumerate(cases) if idx % num_shards == shard_index]


def subset_shard_cases(cases, task_ids, shard_index, num_shards):
    """Give every GPU greedy and stochastic cases, keeping same-task inference batches contiguous."""
    groups = {}
    for case in cases:
        if case["task_id"] in task_ids:
            groups.setdefault((case["task_id"], case["mode"]), []).append(case)
    selected = []
    for (task, _), group in groups.items():
        local_index = (shard_index - task_ids.index(task)) % num_shards
        selected.extend(shard_cases(group, local_index, num_shards))
    return selected


def match_subset_reference(cases, reference_rows):
    index = {r["pair_id"]: r for r in reference_rows}
    if len(index) != len(reference_rows):
        raise ValueError("Duplicate original paired Spatial cases")
    result = {}
    for case in cases:
        prior = index.get(case["pair_id"])
        if (prior is None or any(prior[key] != value for key, value in case.items())
                or not prior.get("initial_state_hash")):
            raise ValueError("Subset case differs from the original Spatial seeds and IDs")
        result[case["pair_id"]] = prior["initial_state_hash"]
    return result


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


def request_actions_batch(model, observations, descriptions, deterministic, *, temperature=1.0, top_k=0):
    import numpy as np
    import torch

    bsz = len(observations)
    batch = {
        key: torch.from_numpy(np.stack([obs[key] for obs in observations], axis=0))
        for key in observations[0]
    }
    batch["task_descriptions"] = list(descriptions)
    with torch.inference_mode():
        actions, info = model.predict_action_batch(
            env_obs=batch,
            do_sample=not deterministic,
            temperature=temperature,
            top_k=top_k,
            calculate_logprobs=False,
            calculate_values=False,
        )
    actions = torch.as_tensor(actions).detach().float().cpu().numpy()
    tokens = info["forward_inputs"]["action_tokens"].detach().cpu().numpy()
    if actions.shape != (bsz, 8, 7) or tokens.shape != (bsz, 8, 7) or not np.isfinite(actions).all():
        raise ValueError(f"RLinf OFT returned an invalid batched action chunk: {actions.shape}, {tokens.shape}")
    return actions, tokens


def group_case_batches(cases, batch_size, *, single_stochastic=False):
    """Partition ordered cases into contiguous same-(task_id, mode) batches of size <= batch_size."""
    if batch_size < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {batch_size}")
    batches = []
    current = []
    current_key = None
    for case in cases:
        key = (int(case.get("task_id", 0)), case["mode"])
        limit = 1 if single_stochastic and case["mode"] == "stochastic" else batch_size
        if current and (key != current_key or len(current) >= limit):
            batches.append(current)
            current = []
        current.append(case)
        current_key = key
    if current:
        batches.append(current)
    return batches


def _env_worker_main(conn, weaver_root_str, preprocess_mode, mujoco_337_str, all_spatial_tasks):
    env = None
    current_tid = None
    try:
        # Env workers use CPU MuJoCo + hardware EGL via inherited MUJOCO_EGL_DEVICE_ID /
        # ACCERL_RENDER_BINDING. Clearing CUDA_VISIBLE_DEVICES prevents robosuite 1.4 from
        # rejecting non-zero EGL ordinals against a single-GPU UUID mask and ensures zero CUDA VRAM use.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        weaver_root = Path(weaver_root_str).resolve()
        sys.path[:] = [p for p in sys.path if Path(p).resolve() != weaver_root]
        sys.path.insert(0, str(weaver_root / "weaver_run" / "engine"))
        LiberoEnvWrapper = wire_native_and_weaver(weaver_root)
        from environment_rendering import verify_environment_renderer
        from initial_state_env import initial_state_pool_metadata, reset_with_initial_state

        if mujoco_337_str:
            from weaver_run.reference_site.weaver_spatial_p0_eval import engine_identity
            engine_identity(Path(mujoco_337_str))

        class SpatialInputEnv(LiberoEnvWrapper):
            def _prepare_obs(self, raw):
                return native_observation(raw, preprocess=preprocess_mode)

        renderer_info = None
        verified_tasks = set()
        native_eval = preprocess_mode == "upstream_grpo"
        horizon, reset_steps = (512, 15) if native_eval else (220, 10)
        steps = 0
        total_return = 0.0
        conn.send(("ready", None))

        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break
            if cmd == "reset":
                _, tid, state_id, env_seed, expected_state_hash, pair_id = msg
                if current_tid != tid:
                    if env is not None:
                        env.close()
                        env = None
                    if native_eval:
                        from weaver_run.reference_site.rlinf_native_paired_env import native_paired_env
                        env = native_paired_env(tid)
                    else:
                        env = SpatialInputEnv(
                            benchmark_name="libero_spatial", task_id=tid, image_size=224, render_mode="rgb_array",
                        )
                    current_tid = tid
                    if renderer_info is None:
                        renderer_info = verify_environment_renderer()
                    if tid not in verified_tasks:
                        pool = initial_state_pool_metadata(env)
                        if pool["count"] != 50 or env.max_episode_steps != horizon or env.num_steps_wait != reset_steps:
                            raise ValueError(f"Simulator or initial states differ for task {tid}")
                        if tid == 0 and not all_spatial_tasks and pool["sha256"] != TASK0_POOL_SHA:
                            raise ValueError("Task 0 initial-state pool SHA differs from reference")
                        verified_tasks.add(tid)
                obs, reset_info = reset_with_initial_state(env, state_id, env_seed)
                if reset_info["reset_env_steps"] != reset_steps or (
                    expected_state_hash is not None
                    and reset_info["initial_state_hash"] != expected_state_hash
                ):
                    raise ValueError(f"Reset differs from the paired evaluation protocol: {pair_id}")
                steps = 0
                total_return = 0.0
                conn.send(("reset_ok", obs, reset_info, env.task_description, renderer_info))
            elif cmd == "step_chunk":
                _, actions = msg
                done_payload = None
                obs = None
                for action in actions:
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    total_return += float(reward)
                    if not math.isfinite(total_return):
                        raise ValueError("Nonfinite evaluation return")
                    if terminated or truncated:
                        if truncated and not terminated and steps != horizon:
                            raise ValueError("Unexpected early truncation")
                        done_payload = dict(
                            steps=steps,
                            episode_return=total_return,
                            success=bool(info["is_success"]),
                            termination="success" if info["is_success"] else "horizon" if truncated else "terminated",
                        )
                        break
                    if steps == horizon:
                        raise ValueError(f"Spatial environment did not truncate at action {horizon}")
                conn.send(("step_ok", obs, done_payload))
            else:
                raise ValueError(f"Unknown env worker command: {cmd!r}")
    except BaseException as exc:
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


class SubprocSpatialEnvPool:
    """Spawned CPU/EGL environment worker pool for batched GPU evaluation."""

    def __init__(self, num_workers, weaver_root, preprocess_mode, mujoco_337_package, all_spatial_tasks, deadline):
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        mujoco_str = str(mujoco_337_package) if mujoco_337_package else None
        try:
            for _ in range(num_workers):
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                proc = ctx.Process(
                    target=_env_worker_main,
                    args=(child_conn, str(weaver_root), preprocess_mode, mujoco_str, bool(all_spatial_tasks)),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)
            for idx in range(num_workers):
                tag, payload = self._recv(idx, deadline)
                if tag != "ready":
                    raise RuntimeError(f"Eval env worker {idx} failed to initialize: {payload}")
        except BaseException:
            self.close()
            raise

    def _recv(self, idx, deadline):
        conn = self._conns[idx]
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Frozen evaluation timed out waiting for environment worker")
            if conn.poll(min(1.0, remaining)):
                msg = conn.recv()
                if msg[0] == "error":
                    raise RuntimeError(f"Eval env worker {idx} error: {msg[1]}")
                return msg
            if not self._procs[idx].is_alive():
                raise RuntimeError(
                    f"Eval env worker {idx} exited unexpectedly with code {self._procs[idx].exitcode}"
                )

    def reset_batch(self, cases, reference, deadline):
        for idx, case in enumerate(cases):
            tid = int(case.get("task_id", 0))
            expected_hash = reference.get(case["pair_id"]) if reference else None
            self._conns[idx].send(("reset", tid, case["initial_state_id"], case["env_seed"], expected_hash, case["pair_id"]))
        results = []
        for idx in range(len(cases)):
            tag, obs, reset_info, desc, renderer_info = self._recv(idx, deadline)
            if tag != "reset_ok":
                raise RuntimeError(f"Unexpected reset reply from worker {idx}: {tag}")
            results.append((obs, reset_info, desc, renderer_info))
        return results

    def step_batch(self, worker_indices, actions_batch, deadline):
        for idx, actions in zip(worker_indices, actions_batch):
            self._conns[idx].send(("step_chunk", actions))
        results = []
        for idx in worker_indices:
            tag, obs, done_payload = self._recv(idx, deadline)
            if tag != "step_ok":
                raise RuntimeError(f"Unexpected step reply from worker {idx}: {tag}")
            results.append((obs, done_payload))
        return results

    def close(self):
        for conn in self._conns:
            try:
                conn.send(("close",))
            except Exception:
                pass
        for proc in self._procs:
            try:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2)
            except Exception:
                pass
        for conn in self._conns:
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()


def run_cases_batched(pool, model, batch_cases, deadline, device="cuda", *,
                      action_batch_fn=request_actions_batch, reference=None):
    import torch

    if not batch_cases:
        return [], None
    deterministic = bool(batch_cases[0]["deterministic"])
    if any(bool(c["deterministic"]) != deterministic for c in batch_cases):
        raise ValueError("Batched cases must share the same deterministic mode")

    torch.manual_seed(batch_cases[0]["action_seed"])
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(batch_cases[0]["action_seed"])

    resets = pool.reset_batch(batch_cases, reference, deadline)
    observations = [r[0] for r in resets]
    reset_infos = [r[1] for r in resets]
    descriptions = [r[2] for r in resets]
    renderer_info = next((r[3] for r in resets if r[3] is not None), None)

    chunks = [0] * len(batch_cases)
    token_hashes = [_EpisodeTokenHashes() for _ in batch_cases]
    completed = [None] * len(batch_cases)
    active = list(range(len(batch_cases)))

    while active:
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen evaluation timed out")
        actions_batch, tokens_batch = action_batch_fn(
            model,
            [observations[i] for i in active],
            [descriptions[i] for i in active],
            deterministic,
        )
        for pos, slot in enumerate(active):
            chunks[slot] += 1
            token_hashes[slot].update(tokens_batch[pos])
        step_results = pool.step_batch(active, actions_batch, deadline)
        next_active = []
        for slot, (next_obs, done_payload) in zip(active, step_results):
            if done_payload is not None:
                completed[slot] = dict(
                    batch_cases[slot],
                    initial_state_hash=reset_infos[slot]["initial_state_hash"],
                    reset_env_steps=reset_infos[slot]["reset_env_steps"],
                    steps=done_payload["steps"],
                    action_chunks=chunks[slot],
                    **token_hashes[slot].fields(),
                    episode_return=done_payload["episode_return"],
                    success=done_payload["success"],
                    termination=done_payload["termination"],
                )
            else:
                observations[slot] = next_obs
                next_active.append(slot)
        active = next_active

    if any(row is None for row in completed):
        raise AssertionError("Batched episode finished without a terminal record")
    return completed, renderer_info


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
    token_hash = _EpisodeTokenHashes()
    while steps < 220:
        if time.monotonic() >= deadline:
            raise TimeoutError("Frozen evaluation timed out")
        actions, tokens = action_fn(model, observation, env.task_description, case)
        chunks += 1
        token_hash.update(tokens)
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
                    **token_hash.fields(),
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
    parser.add_argument("--task-ids", help="Three official task IDs from the paired Spatial suite")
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
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--override", action="append", default=[], help="Extra Hydra override(s)")
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()
    if (args.weights is None) != (args.policy_step == 0) or args.policy_step < 0:
        parser.error("Supply --weights and a positive --policy-step together for the endpoint")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be >= 1")
    if args.task_ids is not None and not (args.all_spatial_tasks and args.paired_stage1c_shard
                                          and args.mujoco_337_package and args.preprocess == "weaver"):
        parser.error("--task-ids requires the Spatial suite, paired reference shards, WEAVER images and MuJoCo 3.3.7")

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
    from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids
    task_ids = parse_task_ids(args.task_ids)
    if task_ids:
        cases = subset_shard_cases(all_cases, task_ids, args.shard_index, args.num_shards)
    else:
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
    if args.eval_batch_size > 1:
        identity["eval_batch_size"] = args.eval_batch_size
    if task_ids:
        from frozen_policy_eval import APPROVED_GPUS
        if args.num_shards != len(APPROVED_GPUS) or gpu != APPROVED_GPUS[args.shard_index]:
            raise ValueError("Subset evaluation requires the original four leased GPUs in order")
        # Greedy-only and two-mode plans can place the same case on different shards.
        # Match against the original four shard identities by stable pair ID in both cases.
        original = []
        reference_hashes = []
        for i, uuid in enumerate(APPROVED_GPUS):
            path = args.paired_stage1c_shard.with_name(f"public_p0_weaver_shard{i}.json")
            original.extend(read_stage1c_reference(path, uuid, i, model_path, all_cases=True))
            reference_hashes.append(file_sha(path))
        reference = match_subset_reference(cases, original)
        identity.update(task_ids=list(task_ids), paired_stage1c_shas=reference_hashes,
                        stochastic_case_batch_size=1)
    elif args.paired_stage1c_shard:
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
    pool = None
    verified_renderer = False
    try:
        deadline = time.monotonic() + args.timeout_seconds
        pending = cases[len(rows):]
        if args.eval_batch_size > 1 and pending:
            batches = group_case_batches(pending, args.eval_batch_size, single_stochastic=bool(task_ids))
            pool_size = max(len(batch) for batch in batches)
            pool = SubprocSpatialEnvPool(
                pool_size,
                weaver_root,
                preprocess_mode,
                args.mujoco_337_package,
                args.all_spatial_tasks,
                deadline,
            )
            for batch_cases in batches:
                batch_rows, renderer_info = run_cases_batched(
                    pool,
                    model,
                    batch_cases,
                    deadline,
                    reference=reference,
                )
                if not verified_renderer and renderer_info is not None:
                    result["renderer"] = renderer_info
                    verified_renderer = True
                rows.extend(batch_rows)
                atomic_json(args.output, result)
                tid = int(batch_cases[0].get("task_id", 0))
                succ_batch = sum(1 for r in batch_rows if r["success"])
                print(
                    f"[shard {args.shard_index}/{args.num_shards} {args.preprocess} bs={len(batch_cases)}] "
                    f"{len(rows)}/{len(cases)} T{tid} {batch_cases[0]['mode']} "
                    f"batch_wins={succ_batch}/{len(batch_rows)}",
                    flush=True,
                )
        else:
            for case in pending:
                tid = int(case.get("task_id", 0))
                if tid not in envs:
                    env = SpatialInputEnv(benchmark_name="libero_spatial", task_id=tid, image_size=224, render_mode="rgb_array")
                    if not verified_renderer:
                        result["renderer"] = verify_environment_renderer()
                        verified_renderer = True
                    pool_meta = initial_state_pool_metadata(env)
                    if pool_meta["count"] != 50 or env.max_episode_steps != 220 or env.num_steps_wait != 10:
                        raise ValueError(f"Simulator or initial states differ for task {tid}")
                    if tid == 0 and not args.all_spatial_tasks and pool_meta["sha256"] != TASK0_POOL_SHA:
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
        if pool is not None:
            pool.close()
        for env in envs.values():
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
