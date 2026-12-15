"""Sharded 4-GPU WEAVER P0 evaluator for public LIBERO-Spatial single-image checkpoints."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def spatial_freeze_vit(weights, *, training_run_id=None):
    """Read the training flag from the experiment that owns this snapshot."""
    if weights is None:
        return False
    path = Path(weights).resolve()
    # Use the source experiment, never the unified evaluator's output directory.
    training = next((p for p in path.parents if p.name == "training" and p.parent.name == "formal_v3"), None)
    if training is None:
        return False
    root = training.parent.parent
    spec_path = root / "experiment.json"
    if not spec_path.is_file():
        return False  # Legacy standalone snapshots still undergo exact trainable-name checks.
    spec = json.loads(spec_path.read_bytes())
    frozen = spec.get("freeze_vit", False)
    if (type(frozen) is not bool or spec.get("label") != root.name
            or Path(spec.get("root", "")).resolve() != root):
        raise ValueError("Invalid Spatial experiment identity or freeze_vit recipe")
    argv = spec.get("job", {}).get("argv")
    if argv is not None and ("--freeze-vit" in argv) != frozen:
        raise ValueError("Spatial freeze_vit recipe differs from the training command")
    receipt = root / "training_queue_receipt.json"
    if training_run_id is not None and receipt.is_file():
        if json.loads(receipt.read_bytes()).get("run_id") != training_run_id:
            raise ValueError("Spatial training run differs from the snapshot")
    return frozen


@contextmanager
def actor_freeze_vit(frozen):
    """Scope the ActorCritic constructor's environment to this single-model shard."""
    key = "ACCERL_FREEZE_VIT"
    previous = os.environ.get(key)
    os.environ[key] = "1" if frozen else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def select_eval_device(visible, index):
    devices = [value.strip() for value in visible.split(",")]
    if not all(devices) or len(set(devices)) != len(devices) or not 0 <= index < len(devices):
        raise ValueError("Select one available CUDA device from the inherited job lease")
    return devices[index]


def shard_cases(cases, shard_index, num_shards):
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard specification: {shard_index}/{num_shards}")
    return [case for idx, case in enumerate(cases) if idx % num_shards == shard_index]


def paired_subset_cases(all_cases, originals, task_ids, shard_index, num_shards, modes):
    from weaver_run.reference_site.rlinf_spatial_eval import match_subset_reference, subset_shard_cases
    cases = subset_shard_cases([c for c in all_cases if c['mode'] in modes], task_ids, shard_index, num_shards)
    return cases, match_subset_reference(cases, originals)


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


def read_stage1c_reference(path, gpu, index, checkpoint, *, all_cases=False):
    data = json.loads(path.read_bytes())
    identity = data["identity"]
    if (not data["complete"] or data["gpu"] != gpu or identity["shard_index"] != index
            or identity["pretrained_checkpoint"] != str(checkpoint) or identity["num_images_in_input"] != 1
            or (identity["num_shards"], identity["action_horizon"], identity["reset_steps"]) != (4, 220, 10)
            or not identity["all_spatial_tasks"] or identity["modes"] != ["greedy", "stochastic"]
            or data["renderer"]["requested"]["uuid"] != gpu or data["renderer"]["backend"] != "egl"):
        raise ValueError(f"Unexpected Stage 1C reference identity: {path}")
    rows = data["rows"] if all_cases else [r for r in data["rows"] if r["task_id"] == 5 and r["mode"] == "greedy"]
    if len(rows) != len({(r["task_id"], r["initial_state_id"], r["mode"]) for r in rows}) or any(
            r["reset_env_steps"] != 10 or r["deterministic"] != (r["mode"] == "greedy")
            or r["steps"] > 220 for r in rows):
        raise ValueError(f"Inconsistent Stage 1C episodes: {path}")
    return rows


def engine_identity(installation):
    import mujoco
    libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                        if "/libmujoco.so." in line})
    expected = str((installation / "libmujoco.so.3.3.7").resolve())
    if (mujoco.mj_versionString() != "3.3.7" or mujoco.__version__ != "3.3.7"
            or Path(mujoco.__file__).resolve().parent != installation.resolve() or libraries != [expected]):
        raise RuntimeError(f"Unexpected MuJoCo installation or mapped libraries: {libraries}")
    return {"version": mujoco.mj_versionString(), "package": mujoco.__file__, "mapped_libraries": libraries}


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
    parser.add_argument("--task-ids", help="Three original Spatial task IDs from the paired comparison")
    parser.add_argument("--lease-device-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=["greedy", "stochastic"], default=["greedy", "stochastic"])
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--stage1c-reference", type=Path)
    parser.add_argument("--mujoco-337-package", type=Path)
    parser.add_argument("--weights", type=Path, help="Optional immutable WEAVER training policy snapshot")
    parser.add_argument("--rlinf-full-weights", type=Path, help="Optional RLinf PPO/GRPO full_weights.pt checkpoint")
    parser.add_argument("--rlinf-lora-rank", type=int, default=32)
    parser.add_argument("--rlinf-lora-alpha", type=int, default=32)
    parser.add_argument("--policy-step", type=int, default=0)
    parser.add_argument("--trace-first-action", action="store_true")
    parser.add_argument("--probe-order", choices=("forward", "reverse"))
    parser.add_argument("--probe-profile", choices=("native", "workspace", "strict", "no_cudnn_sdp"))
    parser.add_argument("--probe-capture", type=Path)
    parser.add_argument("--eval-profile", choices=("native", "no_cudnn_sdp"))
    parser.add_argument("--shard-lane", type=int, choices=range(6))
    parser.add_argument("--lane-count", type=int, choices=(2, 4, 6))
    args = parser.parse_args()
    if ((args.shard_lane is None) != (args.lane_count is None)
            or args.shard_lane is not None and args.shard_lane >= args.lane_count):
        parser.error("Provide matching lane number and lane count")
    if args.shard_lane is not None and (args.eval_profile != "no_cudnn_sdp" or not args.weights or
            not args.trace_first_action or args.modes != ["greedy", "stochastic"] or args.output.exists()):
        parser.error("Each lane needs fresh paired AcceRL results, tracing and no_cudnn_sdp")
    if args.eval_profile and (args.probe_order or not args.task_ids or not args.stage1c_reference):
        parser.error("Use --eval-profile only on complete paired Spatial evaluations")
    if args.probe_capture is not None and not args.probe_order:
        parser.error("Fixed inputs are only valid for replay probes")
    if bool(args.probe_order) != bool(args.probe_profile) or (args.probe_order and (
            args.trace_first_action or not args.weights or not args.task_ids or
            args.output.name != f"probe_shard{args.shard_index}.json" or args.output.exists())):
        parser.error("Probe needs a fresh paired-policy diagnostic directory and a profile")
    if args.weights is not None and args.rlinf_full_weights is not None:
        parser.error("Supply at most one of --weights or --rlinf-full-weights")
    has_trained = (args.weights is not None) or (args.rlinf_full_weights is not None)
    if (not has_trained) != (args.policy_step == 0) or args.policy_step < 0:
        parser.error("Supply --weights or --rlinf-full-weights together with a positive --policy-step")

    weaver_root = args.weaver_root.resolve()
    sys.path.insert(0, str(weaver_root))
    sys.path.insert(0, str(weaver_root / "weaver_run" / "engine"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if os.environ.get("ACCERL_EVAL_RENDER_BACKEND", "egl") != "egl":
        raise ValueError("WEAVER P0 evaluator requires EGL")

    from frozen_policy_eval import atomic_json, digest, load_snapshot, make_plan, restore_policy, verify_single_gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = select_eval_device(
        os.environ.get("CUDA_VISIBLE_DEVICES", ""), args.lease_device_index
    )
    gpu = verify_single_gpu()
    engine = engine_identity(args.mujoco_337_package) if args.mujoco_337_package else None

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    if tf.config.get_visible_devices("GPU"):
        raise RuntimeError("TensorFlow is still allowed to allocate evaluator GPU memory")

    import numpy as np
    import torch
    if args.probe_profile == "strict":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    if (args.probe_profile or args.eval_profile) == "no_cudnn_sdp":
        torch.backends.cuda.enable_cudnn_sdp(False)
    from environment_rendering import verify_environment_renderer
    from experiments.robot.libero.libero_utils import GenerateConfig
    from initial_state_env import initial_state_pool_metadata
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK
    from rl.actor_critic_model_discrete import ActorCritic
    from rl.libero_env import LiberoEnvWrapper
    from rl.utils import prepare_one_obs
    from weaver_run.reference_site.rlinf_spatial_eval import run_case

    descriptors = [
        {"name": n, "sha256": "0" * 64, "metadata": {}, "path": "case-template"}
        for n in ("baseline", "final")
    ]
    all_cases = make_plan(
        descriptors,
        benchmark="libero_spatial",
        modes=["greedy", "stochastic"] if args.stage1c_reference else args.modes,
        all_spatial_tasks=args.all_spatial_tasks,
    )["cases"]
    cases = shard_cases(all_cases, args.shard_index, args.num_shards)

    ckpt_dir = args.pretrained_checkpoint.resolve()
    reference_hashes = {}
    if args.task_ids:
        from frozen_policy_eval import APPROVED_GPUS
        from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids
        tasks = parse_task_ids(args.task_ids)
        if (not args.all_spatial_tasks or not args.stage1c_reference or not engine or args.num_images_in_input != 1
                or args.num_shards != len(APPROVED_GPUS) or gpu != APPROVED_GPUS[args.shard_index]):
            raise ValueError("Paired Spatial subset requires original four GPU shards and MuJoCo 3.3.7")
        originals = []
        for idx, uuid in enumerate(APPROVED_GPUS):
            path = args.stage1c_reference.with_name(f"public_p0_weaver_shard{idx}.json")
            originals.extend(read_stage1c_reference(path, uuid, idx, ckpt_dir, all_cases=True))
        cases, reference_hashes = paired_subset_cases(all_cases, originals, tasks, args.shard_index,
                                                     args.num_shards, args.modes)
    elif args.stage1c_reference:
        if (not engine or not args.all_spatial_tasks or args.num_shards != 4
                or args.modes not in (["greedy"], ["greedy", "stochastic"])
                or args.num_images_in_input != 1):
            raise ValueError("Stage 1C replay requires its single-camera four-shard protocol")
        all_modes = args.modes == ["greedy", "stochastic"]
        old = read_stage1c_reference(args.stage1c_reference, gpu, args.shard_index, ckpt_dir, all_cases=all_modes)
        if not all_modes:
            cases = [case for case in cases if case["task_id"] == 5 and case["mode"] == "greedy"]
        if cases != [{key:row[key] for key in case} for case,row in zip(cases,old)] or len(cases) != len(old):
            raise ValueError("Generated cases differ from the ordered historical seeds or IDs")
        reference_hashes = {row["pair_id"]:row["initial_state_hash"] for row in old}
    if args.shard_lane is not None:
        from weaver_run.reference_site.spatial_eval_lanes import split
        cases, reference_hashes, lane = split(cases, reference_hashes, args.shard_lane, args.lane_count)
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
    if args.trace_first_action:
        identity["first_action_trace_version"] = 1
    if args.shard_lane is not None:
        identity["lane"] = lane
    if args.eval_profile:
        identity["eval_backend"] = dict(profile=args.eval_profile,
            cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
            flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
            math_sdp=torch.backends.cuda.math_sdp_enabled(),
            efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch=str(torch.__version__), cuda=torch.version.cuda,
            cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"))
    if args.stage1c_reference:
        identity.update(engine=engine, stage1c_shard=str(args.stage1c_reference),
                        stage1c_sha256=hashlib.sha256(args.stage1c_reference.read_bytes()).hexdigest(),
                        task_id=5 if not args.task_ids and args.modes == ["greedy"] else None, center_crop=True, use_proprio=False, checkpoint2=None,
                        inference_batch_size=1)
    if args.task_ids:
        identity.update(task_ids=list(tasks), paired_state_hashes_sha256=digest(reference_hashes))
    if engine:
        identity["engine"] = engine
    payload = None
    if args.weights:
        load_deadline = time.time() + args.timeout_seconds
        payload, descriptor = load_snapshot(args.weights, load_deadline)
        metadata = descriptor["metadata"]
        if args.task_ids and payload["manifest"]["metadata"]["initial_state_queue"]["scheduler"]["config"].get("train_task_ids") != list(tasks):
            raise ValueError("Training snapshot has a different Spatial task subset")
        recipe = metadata["args"]
        if (Path(recipe["pretrained_checkpoint"]).resolve() != ckpt_dir or recipe["benchmark"] != "libero_spatial"
                or recipe["num_images_in_input"] != 1 or recipe["use_proprio"] or recipe["checkpoint2"] is not None
                or not recipe["use_bf16"] or metadata["policy_step"] != args.policy_step):
            raise ValueError("Training snapshot differs from the public Spatial single-camera BF16 policy recipe")
        identity.update(weights_path=descriptor["path"], weights_sha256=descriptor["sha256"],
                        policy_step=args.policy_step, training_run_id=metadata["training_run_id"])
        freeze_vit = spatial_freeze_vit(descriptor["path"], training_run_id=metadata["training_run_id"])
        if freeze_vit:
            identity["freeze_vit"] = True
    rlinf_weights_sha = None
    if args.rlinf_full_weights:
        from weaver_run.reference_site.rlinf_weight_bridge import _file_sha256
        rlinf_path = args.rlinf_full_weights.resolve()
        if not rlinf_path.is_file():
            raise FileNotFoundError(f"RLinf checkpoint missing: {rlinf_path}")
        rlinf_weights_sha = _file_sha256(rlinf_path)
        identity.update(rlinf_weights_path=str(rlinf_path), rlinf_weights_sha256=rlinf_weights_sha,
                        rlinf_lora_rank=int(args.rlinf_lora_rank), rlinf_lora_alpha=int(args.rlinf_lora_alpha),
                        policy_step=args.policy_step)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(identity=identity, gpu=gpu, complete=False, rows=[])
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("Existing WEAVER P0 shard differs from requested identity")
    rows = result["rows"]
    if (len(rows) > len(cases) or any(any(row.get(k) != v for k, v in case.items())
                                     for row, case in zip(rows, cases))
            or result["complete"] and len(rows) != len(cases)):
        raise ValueError("Saved cases differ from the requested ordered Spatial evaluation")
    if result["complete"]:
        return

    if payload is not None:
        with actor_freeze_vit(freeze_vit):
            model, cfg, dtype = restore_policy(payload, load_deadline)
        result["load_audit"] = dict(
            freeze_vit=freeze_vit, frozen_vit_tensor_count=getattr(model, "_frozen_vit_tensor_count", 0),
            weights_sha256=descriptor["sha256"], trainable_names_sha256=metadata["trainable_names_sha256"],
            training_run_id=metadata["training_run_id"], policy_step=metadata["policy_step"])
        del payload
    else:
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
        with actor_freeze_vit(False):
            model = ActorCritic(cfg, torch_dtype=dtype).cuda().eval()
        model.requires_grad_(False)
        if args.rlinf_full_weights:
            from weaver_run.reference_site.rlinf_weight_bridge import load_rlinf_weights_into_actor_critic
            load_audit = load_rlinf_weights_into_actor_critic(
                args.rlinf_full_weights,
                model,
                lora_rank=int(args.rlinf_lora_rank),
                lora_alpha=int(args.rlinf_lora_alpha),
            )
            result["load_audit"] = load_audit
    if cfg.unnorm_key not in model.vla.norm_stats:
        raise ValueError(f"Pretrained base model lacks norm_stats for {cfg.unnorm_key!r}")

    if args.probe_order:
        from weaver_run.reference_site.replay_forward import run_probe_shard
        return run_probe_shard(args, model, cfg, dtype, cases, reference_hashes, result,
                               LiberoEnvWrapper, prepare_one_obs, verify_environment_renderer, atomic_json)

    if args.trace_first_action:
        from weaver_run.reference_site.first_action_trace import model_sha256, trace_first_action
        model_digest = model_sha256(model)
        result.setdefault("trace_sessions", []).append(dict(
            first_row=len(rows), model_sha256=model_digest, python_hash_seed=os.environ.get("PYTHONHASHSEED"),
            torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ))

    def action_chunk(policy, observation, description, case):
        inputs = prepare_one_obs(cfg, policy.processor, observation, description, dtype)
        with torch.inference_mode():
            batch = policy.prepare_inputs_batch([inputs])
            logits, _ = policy(batch)
            _, tokens, actions = policy.post_process(logits, deterministic=[case["deterministic"]])
            actions_env = policy.vla._unnormalize_actions(actions[0], cfg.unnorm_key).astype(np.float32)
            if args.trace_first_action and not first_action:
                first_action.update(trace_first_action(model_digest, envs[tid], observation,
                                                       inputs, logits, tokens, actions_env))
            return actions_env, tokens.detach().cpu().contiguous().numpy()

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
            first_action = {}
            row = run_case(envs[tid], model, case, deadline, action_fn=action_chunk,
                           expected_state_hash=reference_hashes.get(case["pair_id"]))
            if args.trace_first_action:
                row["first_action"] = first_action
            rows.append(row)
            atomic_json(args.output, result)
            if len(rows) % 10 == 0 or len(rows) == len(cases):
                print(f"[weaver-p0 shard {args.shard_index}/{args.num_shards}] {len(rows)}/{len(cases)} "
                      f"T{tid} {case['pair_id']} success={row['success']} steps={row['steps']}", flush=True)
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
