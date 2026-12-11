"""Paired official Spatial GRPO and #202 step-28 evaluation on the four-card queue lease."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.reference_site import rlinf_spatial10_run as site
from weaver_run.reference_site import rlinf_spatial_eval as ev

TASKS = (5, 7, 8)
MODES = ("greedy", "stochastic")
PROTOCOLS = ("local", "native")
MODELS = ("official", "step28")
HF_REPO = "RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-spatial"
REVISION = "618a800660cebba0306d716222d6e40d2cf101f9"
RELEASE = site.PUBLIC_MODEL.parent / HF_REPO.split("/")[1]
RECEIPT = RELEASE.parent / "rlinf_grpo_spatial_download.done.json"
RUN202 = site.STAGE1C_ROOT.parent / "261210_tri_grpo_sync41_480k"
CHECKPOINT = RUN202 / "spatial3_public_traj1_sync_grpo/checkpoints/global_step_28/actor/model_state_dict/full_weights.pt"
CHECKPOINT_SHA = "233250c7520dad50f2deb3c3c59d5634d1bb399021cd7ebb7e58553bf959684d"
AUXILIARY = {"value_head.head_l1.weight", "value_head.head_l1.bias", "value_head.head_l2.weight",
             "value_head.head_l2.bias", "value_head.head_l3.weight"}


def verify_release_keys(policy_keys, release_keys):
    missing = policy_keys - release_keys
    extras = release_keys - policy_keys
    if missing or extras != AUXILIARY:
        raise ValueError(f"Official actor weights mismatch: missing={sorted(missing)}, extra={sorted(extras)}")


def audit_loaded_release(model):
    import torch
    from safetensors import safe_open
    index = json.loads((RELEASE / "model.safetensors.index.json").read_bytes())["weight_map"]
    loaded = model.state_dict()
    verify_release_keys(set(loaded), set(index))
    # Verify the actual HF loader's resulting tensors, including any dtype conversion.
    for filename in sorted(set(index.values())):
        with safe_open(RELEASE / filename, framework="pt", device="cpu") as shard:
            indexed = {k for k, f in index.items() if f == filename}
            if set(shard.keys()) != indexed:
                raise ValueError(f"Official release index mismatch in {filename}")
            for name in sorted(indexed - AUXILIARY):
                expected = shard.get_tensor(name)
                actual = loaded[name].detach().cpu()
                if not torch.equal(actual, expected.to(actual.dtype)):
                    raise ValueError(f"HF loader differs from official release at tensor {name}")
    return dict(strict_policy_match=True, tensor_count=len(loaded), unused_critic=sorted(AUXILIARY))


def case_signature(rows):
    sig = {(r["task_id"], r["initial_state_id"], r["mode"]):
           (r["env_seed"], r["action_seed"], r["initial_state_hash"]) for r in rows}
    expected = {(t, i, m) for t in TASKS for i in range(50) for m in MODES}
    if len(sig) != len(rows) or set(sig) != expected:
        raise ValueError("Cross-evaluation did not cover the 150 paired cases in both modes")
    return sig


def cutoff_summary(rows, horizon):
    if any(not 1 <= r["steps"] <= horizon for r in rows):
        raise ValueError("Episode length outside protocol horizon")
    counts = {}
    for cutoff in sorted({220, horizon}):
        masked = [dict(r, success=r["success"] and r["steps"] <= cutoff) for r in rows]
        counts[str(cutoff)] = ev.summarize_rows(masked, MODES)[0]
    return counts


def validate_artifacts():
    data = json.loads(RECEIPT.read_bytes())
    if (data.get("ok") is not True or data["repo_id"] != HF_REPO or data["revision"] != REVISION
            or not data["files"]):
        raise ValueError("Unexpected official Spatial GRPO download receipt")
    for name, f in data["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or (RELEASE / name).stat().st_size != f["bytes"]:
            raise ValueError(f"Official release file differs from download receipt: {name}")
    index = json.loads((RELEASE / "model.safetensors.index.json").read_bytes())["weight_map"]
    if not set(index.values()) <= set(data["files"]):
        raise ValueError("Release receipt does not cover every policy shard")
    sft_index = json.loads((site.PUBLIC_MODEL / "model.safetensors.index.json").read_bytes())["weight_map"]
    verify_release_keys(set(sft_index), set(index))
    with CHECKPOINT.open("rb") as f:
        ckpt_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if ckpt_sha != CHECKPOINT_SHA:
        raise ValueError("Local GRPO actor does not match the frozen #202 step-28 SHA")
    return dict(official_model=str(RELEASE), official_revision=REVISION, official_policy_keys=len(sft_index),
                checkpoint=str(CHECKPOINT), checkpoint_sha256=ckpt_sha,
                official_receipt_sha256=hashlib.sha256(RECEIPT.read_bytes()).hexdigest())


def gpu_shard(root, model_name, rank):
    sys.path.insert(0, str(REPO / "weaver_run/engine"))
    from frozen_policy_eval import atomic_json, digest, verify_single_gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = site.GPU_UUIDS[rank]
    os.environ["ACCERL_EVAL_RENDER_BACKEND"] = "egl"
    gpu = verify_single_gpu()
    # RLinf's own prismatic implementation must win import precedence over WEAVER's.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != REPO]
    ev.wire_native_and_weaver(REPO)
    from weaver_run.reference_site.weaver_spatial_p0_eval import engine_identity, read_stage1c_reference
    engine = engine_identity(site.MUJOCO_337)
    original = []
    for i, uuid in enumerate(site.GPU_UUIDS):
        path = site.STAGE1C_ROOT / f"public_p0_weaver_shard{i}.json"
        original.extend(read_stage1c_reference(path, uuid, i, site.PUBLIC_MODEL, all_cases=True))
    cases = ev.subset_shard_cases(ev.reference_cases(list(MODES), all_spatial_tasks=True), TASKS, rank, 4)
    reference = ev.match_subset_reference(cases, original)
    weights = CHECKPOINT if model_name == "step28" else None
    model, cfg, audit = ev.load_policy(site.CONFIG, "spatial3_public_traj1_sync_grpo", weights)
    if (Path(cfg.rollout.model.model_path).resolve() != (site.PUBLIC_MODEL if weights else RELEASE).resolve()
            or cfg.rollout.model.is_lora or cfg.rollout.model.add_value_head or cfg.rollout.model.num_images_in_input != 1):
        raise ValueError("Crossover requires the identified, full, single-camera GRPO actor")
    if weights:
        if not audit.get("strict") or not audit.get("loaded_weights") or audit.get("tensor_count") != 982:
            raise ValueError(f"Incomplete local actor load: {audit}")
    else:
        audit = audit_loaded_release(model)
    for protocol in PROTOCOLS:
        native = protocol == "native"
        horizon, warmup, temperature = (512, 15, 1.6) if native else (220, 10, 1.0)
        prefix = "upstream_grpo" if native else "weaver"
        path = root / f"{model_name}_{protocol}_shard{rank}.json"
        identity = dict(model=model_name, weights_sha256=CHECKPOINT_SHA if weights else None,
                        revision=REVISION if not weights else None, source_model=str(cfg.rollout.model.model_path),
                        protocol=protocol, requested_cases=digest(cases), action_horizon=horizon,
                        reset_steps=warmup, reset_gripper=-1 if not native else 0, temperature=temperature,
                        sample_top_k=-1 if native else 0, top_p=1.0, engine=engine, gpu=gpu,
                        rlinf_commit=site.RLINF_COMMIT, sampling_rounds=1, preprocessing=prefix,
                        greedy_batch_size=8, stochastic_batch_size=1, case_seeds="paired_project_plan")
        result = dict(identity=identity, gpu=gpu, complete=False, load_audit=audit, rows=[])
        if path.exists():
            result = json.loads(path.read_bytes())
            if result["identity"] != identity:
                raise ValueError(f"Conflicting shard provenance: {path}")
        rows = result["rows"]
        if len(rows) > len(cases) or any(any(row.get(k) != v for k, v in case.items())
                                         for row, case in zip(rows, cases)):
            raise ValueError(f"Frozen shard diverged from admitted case order: {path}")
        if result["complete"] and len(rows) == len(cases):
            continue
        deadline = time.monotonic() + 7200
        batches = ev.group_case_batches(cases[len(rows):], 8, single_stochastic=True)
        if batches:
            pool = ev.SubprocSpatialEnvPool(max(map(len, batches)), REPO, prefix, site.MUJOCO_337, True, deadline)
            try:
                call = partial(ev.request_actions_batch, temperature=temperature, top_k=-1 if native else 0)
                for batch in batches:
                    new, renderer = ev.run_cases_batched(pool, model, batch, deadline, action_batch_fn=call, reference=reference)
                    if renderer["backend"] != "egl" or renderer["requested"]["uuid"] != gpu:
                        raise ValueError("Unexpected EGL binding")
                    for row in new:
                        row["first_success_step"] = row["steps"] if row["success"] else None
                    rows.extend(new)
                    result["renderer"] = renderer
                    atomic_json(path, result)
            finally:
                pool.close()
        result["complete"] = True
        atomic_json(path, result)


def inner_run(root):
    site._verify_inside_gpus(root)
    signature = None
    report = {}
    for model in MODELS:
        def run(rank):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=site.GPU_UUIDS[rank],
                       RLINF_SPATIAL_MODEL_DIR=str(RELEASE if model == "official" else site.PUBLIC_MODEL))
            subprocess.run([str(site.VENV / "bin/python"), "-Bu", str(HERE), "--output", str(root),
                            "--shard", str(rank), "--model", model], env=env, check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(4)))
        for protocol in PROTOCOLS:
            paths = [root / f"{model}_{protocol}_shard{r}.json" for r in range(4)]
            result = site.merge_eval_shards(paths, MODES)
            sig = case_signature(result["rows"])
            if signature is not None and sig != signature:
                raise ValueError("Mismatched case seeds or initial-state hashes across policies/protocols")
            signature = sig
            result["prefix_success"] = cutoff_summary(result["rows"], 512 if protocol == "native" else 220)
            site.base_run.write_result(root / f"{model}_{protocol}_full.json", result)
            report[f"{model}_{protocol}"] = {k: v for k, v in result.items() if k != "rows"}
            if model == "step28" and protocol == "local":
                original = json.loads((RUN202 / "frozen_step_28_rlinf_full.json").read_bytes())["rows"]
                original_hash = {r["pair_id"]: r["action_tokens_sha256"] for r in original if r["mode"] == "greedy"}
                current = [r for r in result["rows"] if r["mode"] == "greedy"]
                if set(original_hash) != {r["pair_id"] for r in current}:
                    raise ValueError("Historical step-28 greedy cases differ from the crossover")
                report["historical_greedy_repeat"] = dict(
                    total=len(current), exact_action_sequences=sum(
                        original_hash[r["pair_id"]] == r["action_tokens_sha256"] for r in current),
                    historical_wins=sum(r["success"] for r in original if r["mode"] == "greedy"),
                    repeat_wins=sum(r["success"] for r in current))
    site.base_run.write_result(root / "cross_eval.json", report)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inside", choices=("check", "run"))
    parser.add_argument("--shard", type=int, choices=range(4))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.shard is not None:
        gpu_shard(root, args.model, args.shard)
        return
    if args.inside == "check":
        import torch
        import mujoco
        from hydra import compose, initialize_config_dir
        from rlinf.envs.sim.libero.libero_env import LiberoEnv
        from rlinf.envs.action_utils import prepare_actions_for_libero
        if subprocess.check_output(["git", "-C", str(site.SOURCE), "rev-parse", "HEAD"], text=True).strip() != site.RLINF_COMMIT:
            raise ValueError("Unexpected RLinf source revision")
        with initialize_config_dir(config_dir=str(site.SOURCE / "examples/embodiment/config"), version_base="1.1"):
            cfg = compose(config_name="libero_spatial_grpo_openvlaoft")
        if (cfg.env.eval.reset_gripper_open or cfg.env.eval.max_episode_steps != 512
                or cfg.env.eval.get("num_steps_wait", 15) != 15 or cfg.rollout.sampling_params.temperature_eval != 1.6
                or mujoco.__version__ != "3.3.7"):
            raise ValueError("Official evaluator or simulator differs from the pinned protocol")
        audit = validate_artifacts()
        print(json.dumps(dict(valid=True, cuda_initialized=torch.cuda.is_initialized(),
                              rlinf_git_commit=site.RLINF_COMMIT, **audit)))
        return
    if args.inside == "run":
        inner_run(root)
        return
    if args.check_only:
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".rlinf-cross-check-") as scratch:
            wrapped(Path(scratch), "check")
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") not in (list(site.GPU_UUIDS), ["4","5","6","7"]):
        raise ValueError("Cross-evaluation requires the four GPU4-7 lease")
    wrapped(root, "run")


def wrapped(root, phase):
    for dirname in ("tmp", "cache", "home", "libero-config"):
        (root / dirname).mkdir(exist_ok=True, parents=True)
    shutil.copyfile(site.BASE / "libero-config/config.yaml", root / "libero-config/config.yaml")
    gpu = phase == "run"
    subprocess.run([*site.base_run.namespace_argv(root, enable_gpu=gpu), str(site.VENV / "bin/python"),
                    "-Bu", str(HERE), "--output", str(root), "--inside", phase], check=True,
                   env=site.environment_for(root, gpu))


if __name__ == "__main__":
    cli()
