"""Unified 4-GPU frozen evaluator for AcceRL + RLinf 3-task (T5, T7, T8) main-table verification.

Runs Shared Public SFT P0 plus all requested AcceRL and RLinf 480k checkpoints through the
EXACT SAME weaver_spatial_p0_eval.py entrypoint (ActorCritic, MuJoCo 3.3.7, NVIDIA EGL,
Stage 1C initial states/seeds, action_horizon=220, reset_steps=10, inference_batch_size=1,
150 greedy + 150 stochastic). Matching seeds and state IDs alone do not guarantee
identical trajectories across launches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "weaver_run" / "engine"))

from weaver_run.reference_site import rlinf_spatial10_run as site
from weaver_run.reference_site.rlinf_spatial_eval import LOCAL_TOKEN_HASH
from weaver_run.reference_site.rlinf_weight_bridge import verify_rlinf_p0_base_parity
from weaver_run.reference_site.weaver_spatial_p0_eval import spatial_freeze_vit

TASKS = (5, 7, 8)
MODES = ("greedy", "stochastic")
EVAL_PROFILES = ("native", "no_cudnn_sdp")
RESERVED_OUTPUT_NAMES = {"submission.json", "gpu_binding.json", "unified_eval_summary.json"}
EXPERIMENTS_ROOT = Path("/mnt/data/lcx1/dong/WEAVER/experiments")

DEFAULT_ARMS = (
    ("p0_public_sft", "p0", None),
    ("accerl_cos_gate41", "accerl", "261210_tri_native_boost_cos_gate41"),
    ("accerl_cos_static41", "accerl", "261210_tri_native_cos_static41"),
    ("accerl_cos_gate73", "accerl", "261210_tri_native_boost_cos_gate73"),
    ("accerl_cos_static73", "accerl", "261210_tri_native_cos_static73"),
    ("rlinf_ppofix_sched41", "rlinf", "261210_tri_rlinf_ppofix_sched41"),
    ("rlinf_ppofix_mps41", "rlinf", "261210_tri_rlinf_ppofix_mps41"),
    ("rlinf_ppofix_partial41", "rlinf", "261210_tri_rlinf_ppofix_partial41"),
    ("rlinf_grpo_sync41", "rlinf", "261210_tri_grpo_sync41_480k"),
)


def resolve_arm_spec(name: str, kind: str, exp_label: str | None, *, experiments_root: Path = EXPERIMENTS_ROOT, milestone: str = "480000") -> dict:
    if kind == "p0":
        return {
            "name": name,
            "kind": "p0",
            "experiment": None,
            "weights": None,
            "policy_step": 0,
            "original_eval_full": None,
        }
    exp_dir = experiments_root / str(exp_label)
    if kind == "accerl":
        m_dir = exp_dir / "formal_v3" / "training" / "action_milestones" / str(milestone)
        measure_path = m_dir / "measurement.json"
        weights_path = m_dir / "latest_weights.pt"
        if not measure_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Missing AcceRL {milestone} milestone in {m_dir}")
        measure = json.loads(measure_path.read_bytes())
        orig_full = exp_dir / f"frozen_actions_{milestone}" / "public_p0_weaver_full.json"
        return {
            "name": name,
            "kind": "accerl",
            "experiment": exp_label,
            "weights": str(weights_path.resolve()),
            "policy_step": int(measure["policy_step"]),
            "freeze_vit": spatial_freeze_vit(weights_path),
            "known_action_steps": measure.get("known_action_steps"),
            "original_eval_full": str(orig_full.resolve()) if orig_full.is_file() else None,
        }
    if kind == "rlinf":
        tc_path = exp_dir / "training_complete.json"
        if not tc_path.is_file():
            raise FileNotFoundError(f"Missing RLinf training_complete.json in {exp_dir}")
        tc = json.loads(tc_path.read_bytes())
        weights_path = Path(tc["full_weights"]).resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing RLinf full_weights.pt: {weights_path}")
        orig_full = exp_dir / "frozen_final_rlinf_full.json"
        return {
            "name": name,
            "kind": "rlinf",
            "experiment": exp_label,
            "weights": str(weights_path),
            "policy_step": int(tc["global_step"]),
            "lora_rank": 32,
            "lora_alpha": 32,
            "original_eval_full": str(orig_full.resolve()) if orig_full.is_file() else None,
        }
    raise ValueError(f"Unsupported arm kind: {kind!r}")


def parse_arms(arms_arg: str | None, *, experiments_root: Path = EXPERIMENTS_ROOT) -> list[dict]:
    catalog = {name: (kind, exp) for name, kind, exp in DEFAULT_ARMS}
    selected_tokens = [a.strip() for a in arms_arg.split(",") if a.strip()] if arms_arg else [x[0] for x in DEFAULT_ARMS]
    specs = []
    seen = set()
    for token in selected_tokens:
        if "=" in token:
            alias, rest = token.split("=", 1)
            alias = alias.strip()
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias)
                    or alias in RESERVED_OUTPUT_NAMES or ":" not in rest):
                raise ValueError(f"Invalid custom unified-eval arm spec {token!r}; expected alias=accerl:label[@milestone] or alias=rlinf:label")
            kind, target = rest.split(":", 1)
            kind = kind.strip()
            target = target.strip()
            milestone = "480000"
            if "@" in target:
                target, milestone = target.split("@", 1)
                target, milestone = target.strip(), milestone.strip()
            if kind not in ("accerl", "rlinf") or not target or not milestone.isdigit():
                raise ValueError(f"Invalid custom unified-eval arm spec {token!r}")
            spec = resolve_arm_spec(alias, kind, target, experiments_root=experiments_root, milestone=milestone)
        else:
            if token not in catalog:
                raise ValueError(f"Unknown unified-eval arm(s): {[token]}; choices={list(catalog)}")
            spec = resolve_arm_spec(token, *catalog[token], experiments_root=experiments_root)
        if spec["name"] in seen:
            raise ValueError(f"Duplicate unified-eval arm name: {spec['name']!r}")
        seen.add(spec["name"])
        specs.append(spec)
    return specs


def _case_signature(rows: list[dict]) -> dict:
    sig = {
        (r["task_id"], r["initial_state_id"], r["mode"]): (
            r["env_seed"],
            r["action_seed"],
            r["initial_state_hash"],
        )
        for r in rows
    }
    expected = {(t, i, m) for t in TASKS for i in range(50) for m in MODES}
    if len(sig) != len(rows) or set(sig) != expected:
        raise ValueError("Unified evaluation did not cover all 150 paired cases in both greedy and stochastic modes")
    return sig


def _repeatability_vs_original(current_rows: list[dict], original_full_path: str | None, *, kind: str) -> dict | None:
    if not original_full_path or not Path(original_full_path).is_file():
        return None
    orig_rows = json.loads(Path(original_full_path).read_bytes()).get("rows", [])
    orig_g = {r["pair_id"]: r for r in orig_rows if r.get("mode") == "greedy"}
    curr_g = {r["pair_id"]: r for r in current_rows if r.get("mode") == "greedy"}
    if not orig_g or set(orig_g) != set(curr_g):
        return None
    # Native RLinf hashes cover full vocabulary IDs, whereas unified evaluation
    # hashes relative IDs. A legacy digest cannot be converted after the fact.
    field = LOCAL_TOKEN_HASH
    rows = [*orig_g.values(), *curr_g.values()]
    if not all(r.get(field) for r in rows) and kind == "accerl":
        field = "action_tokens_sha256"  # Same ActorCritic encoding on both paths.
    comparable = all(r.get(field) for r in rows)
    exact_tokens = sum(orig_g[pid][field] == curr_g[pid][field] for pid in orig_g) if comparable else None
    return {
        "greedy_cases": len(curr_g),
        "greedy_token_hashes_comparable": comparable,
        "greedy_token_hash_field": field if comparable else None,
        "exact_greedy_token_matches": exact_tokens,
        "original_greedy_wins": sum(int(bool(r["success"])) for r in orig_g.values()),
        "unified_greedy_wins": sum(int(bool(r["success"])) for r in curr_g.values()),
    }


def check_only(arms: list[dict], *, skip_base_parity: bool = False) -> dict:
    model_receipt = site.PUBLIC_MODEL.parent / "spatial_traj1_download.done.json"
    model = json.loads(model_receipt.read_bytes())
    if (not model.get("ok") or model.get("repo_id") != "Haozhan72/Openvla-oft-SFT-libero-spatial-traj1"
            or any((site.PUBLIC_MODEL / name).stat().st_size != info["bytes"] for name, info in model["files"].items())):
        raise ValueError("Public Spatial SFT checkpoint differs from its download receipt")
    for idx in range(4):
        ref = site.STAGE1C_ROOT / f"public_p0_weaver_shard{idx}.json"
        if not ref.is_file():
            raise FileNotFoundError(f"Missing Stage 1C reference shard: {ref}")
    if not site.MUJOCO_337.is_dir():
        raise FileNotFoundError(f"Missing MuJoCo 3.3.7 package: {site.MUJOCO_337}")

    parity = None
    if not skip_base_parity:
        peft_arm = next((a for a in arms if a["kind"] == "rlinf" and "grpo" not in a["name"]), None)
        if peft_arm is not None:
            parity = verify_rlinf_p0_base_parity(Path(peft_arm["weights"]), site.PUBLIC_MODEL)
    return {
        "valid": True,
        "tasks": list(TASKS),
        "modes": list(MODES),
        "public_model": str(site.PUBLIC_MODEL.resolve()),
        "arm_count": len(arms),
        "arms": [{k: a[k] for k in ("name", "kind", "experiment", "policy_step", "weights", "freeze_vit")
                  if k in a} for a in arms],
        "p0_base_parity": parity,
    }


def verify_host_binding(root: Path) -> None:
    lease = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if lease != list(site.GPU_UUIDS):
        raise ValueError("Unified evaluation requires the dispatcher's ordered GPU 4-7 UUID lease")
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    devices = {}
    for line in inventory.splitlines():
        index, uuid = line.split(",", 1)
        devices[int(index)] = uuid.strip()
    if [devices.get(i) for i in range(4, 8)] != lease:
        raise ValueError(f"Physical GPUs 4-7 do not match the dispatcher lease: {devices}")
    site.base_run.write_result(root / "gpu_binding.json", {
        "inventory": inventory.splitlines(), "cuda_visible_devices": lease,
    })


def select_workers(arms, workers, profile, trace):
    """Apply the measured H20 setting only to the isolated, verified AcceRL protocol."""
    if workers is None:
        paired = (profile == "no_cudnn_sdp" and trace and arms
                  and all(arm.get("kind") == "accerl" for arm in arms))
        workers = 6 if paired else 1
    check_workers(arms, workers, profile, trace)
    return workers


def check_workers(arms, workers, profile, trace):
    if type(workers) is not int or workers not in (1, 2, 4, 6):
        raise ValueError("Choose 1, 2, 4 or 6 evaluators per GPU")
    if workers > 1 and (profile != "no_cudnn_sdp" or not trace or not arms
                         or any(arm["kind"] != "accerl" for arm in arms)):
        raise ValueError("Parallel workers require traced no_cudnn_sdp AcceRL evaluations")


def run_unified_eval(root: Path, arms: list[dict], *, deadline_unix: float | None = None,
                     trace_first_action: bool = False, eval_profile: str | None = None,
                     eval_workers_per_gpu: int = 1) -> dict:
    check_workers(arms, eval_workers_per_gpu, eval_profile, trace_first_action)
    if eval_profile is not None:
        if (eval_profile not in EVAL_PROFILES or root.is_symlink()
                or (root / "unified_eval_summary.json").exists()
                or any(a["name"] in RESERVED_OUTPUT_NAMES or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a["name"])
                       or (root / a["name"]).exists() or (root / a["name"]).is_symlink() for a in arms)):
            raise ValueError("Profile evaluation needs fresh arm directories")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    verify_host_binding(root)
    audit = check_only(arms, skip_base_parity=False)
    report = {
        "complete": False,
        "protocol": "unified_weaver_spatial_p0_eval_v1",
        "tasks": list(TASKS),
        "modes": list(MODES),
        "public_model": audit["public_model"],
        "p0_base_parity": audit["p0_base_parity"],
        "started_unix": time.time(),
        "results": {},
    }
    summary_path = root / "unified_eval_summary.json"
    if trace_first_action:
        report["first_action_trace_version"] = 1
    if eval_profile is not None:
        report["eval_profile"] = eval_profile
        report["eval_workers_per_gpu"] = eval_workers_per_gpu
    site.base_run.write_result(summary_path, report)

    common_sig = None
    p0_scores = None
    for arm in arms:
        arm_dir = root / arm["name"]
        arm_dir.mkdir(parents=True, exist_ok=eval_profile is None)
        started = time.time()
        kwargs = dict(suite337=True, task_ids=TASKS, greedy_only=False, deadline_unix=deadline_unix)
        if trace_first_action:
            kwargs["trace_first_action"] = True
        if eval_profile is not None:
            kwargs["eval_profile"] = eval_profile
            kwargs["eval_workers_per_gpu"] = eval_workers_per_gpu
        if arm["kind"] == "accerl":
            kwargs.update(weights=Path(arm["weights"]), policy_step=arm["policy_step"])
        elif arm["kind"] == "rlinf":
            kwargs.update(
                rlinf_weights=Path(arm["weights"]),
                rlinf_lora_rank=arm.get("lora_rank", 32),
                rlinf_lora_alpha=arm.get("lora_alpha", 32),
                policy_step=arm["policy_step"],
            )
        summary = site._run_weaver_public_p0_host(arm_dir, **kwargs)
        if arm["kind"] == "accerl":
            audits = summary.get("load_audits") or []
            if (len(audits) != len(site.GPU_UUIDS) or any(a != audits[0] for a in audits)
                    or audits[0]["freeze_vit"] != arm["freeze_vit"]
                    or bool(audits[0]["frozen_vit_tensor_count"]) != arm["freeze_vit"]
                    or audits[0]["policy_step"] != arm["policy_step"]):
                raise ValueError(f"AcceRL shard load receipts disagree for {arm['name']}")
        full = json.loads((arm_dir / "public_p0_weaver_full.json").read_bytes())
        if eval_profile is not None:
            backend = summary.get("eval_backend", {})
            if (summary.get("eval_workers_per_gpu", 1) != eval_workers_per_gpu
                    or full.get("eval_workers_per_gpu", 1) != eval_workers_per_gpu):
                raise ValueError("Unexpected number of workers per GPU")
            if (backend.get("profile") != eval_profile or full.get("eval_backend") != backend
                    or report.setdefault("eval_backend", backend) != backend):
                raise ValueError("Inconsistent evaluation profile")
        if trace_first_action and not all(row.get("first_action", {}).get("model_sha256") for row in full["rows"]):
            raise ValueError(f"Missing first action trace for {arm['name']}")
        sig = _case_signature(full["rows"])
        if common_sig is None:
            common_sig = sig
        elif sig != common_sig:
            raise ValueError(f"Case seeds or initial-state hashes diverged on arm {arm['name']}")

        entry = {
            "kind": arm["kind"],
            "experiment": arm["experiment"],
            "policy_step": arm["policy_step"],
            "weights": arm["weights"],
            "eval_seconds": round(time.time() - started, 2),
            "by_mode": summary["by_mode"],
            "per_task": summary["per_task"],
            "load_audits": summary.get("load_audits"),
            "repeatability_vs_original": _repeatability_vs_original(
                full["rows"], arm.get("original_eval_full"), kind=arm["kind"]),
        }
        if arm["kind"] == "p0":
            p0_scores = summary["by_mode"]
        if p0_scores is not None:
            entry["delta_vs_p0"] = {
                m: int(summary["by_mode"][m]["successes"]) - int(p0_scores[m]["successes"])
                for m in MODES
            }
        report["results"][arm["name"]] = entry
        site.base_run.write_result(summary_path, report)
        print(
            f"[unified-eval] {arm['name']:24s} | "
            f"G={entry['by_mode']['greedy']['successes']}/150 "
            f"S={entry['by_mode']['stochastic']['successes']}/150 "
            f"({entry['eval_seconds']:.1f}s)",
            flush=True,
        )

    report["complete"] = True
    report["finished_unix"] = time.time()
    report["case_signature_sha256"] = hashlib.sha256(
        json.dumps(sorted((list(k), list(v)) for k, v in common_sig.items()), separators=(",", ":")).encode()
    ).hexdigest() if common_sig else None
    site.base_run.write_result(summary_path, report)
    return report


def submit(cli_mod, label: str, *, arms_arg: str | None = None, check_only_mode: bool = False,
           trace_first_action: bool = False, eval_profile: str | None = None,
           eval_workers_per_gpu: int | None = None) -> dict:
    if eval_profile is not None and eval_profile not in EVAL_PROFILES:
        raise ValueError("Unknown evaluation profile")
    opt = {"eval_profile": eval_profile} if eval_profile is not None else {}
    cli_mod.require(bool(label and cli_mod.LABEL.fullmatch(label)), "Choose a valid --id label")
    commit = cli_mod.revision(cli_mod.CHECKOUT)
    arms = parse_arms(arms_arg)
    eval_workers_per_gpu = select_workers(arms, eval_workers_per_gpu, eval_profile, trace_first_action)
    root = cli_mod.EXPERIMENTS / label
    sid = f"weaver-unified-eval-{label}"
    cli_mod.require(cli_mod.lookup(sid) is None and not root.exists() and not root.is_symlink(),
                    "Choose a fresh submission label and output directory")
    if eval_profile is not None:
        opt["eval_workers_per_gpu"] = eval_workers_per_gpu
    audit = check_only(arms, skip_base_parity=False)
    if check_only_mode:
        return {"check_only": True, "git_commit": commit, "trace_first_action": trace_first_action, **opt, **audit}

    cli_mod.require(cli_mod.published(cli_mod.CHECKOUT, push=True) == commit, "Published branch changed")
    cli_mod.ready(allow_waiting=True)
    runtime = cli_mod.prepare_runtime(commit, True)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    script = runtime / "weaver_run" / "reference_site" / "unified_spatial_eval.py"
    argv = [
        "/usr/bin/env", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1",
        cli_mod.PYTHON, "-Bu", str(script),
        "--output", str(root),
        *(["--arms", arms_arg] if arms_arg else []),
        *(["--trace-first-action"] if trace_first_action else []),
        *(["--eval-profile", eval_profile] if eval_profile is not None else []),
        *(["--eval-workers-per-gpu", str(eval_workers_per_gpu)] if eval_workers_per_gpu > 1 else []),
    ]
    timeout_s = max(3600, len(arms) * 1800)
    job = {
        "name": f"WEAVER unified-eval {label}",
        "submission_id": sid,
        "cwd": str(runtime),
        "argv": argv,
        "manual": False,
        "timeout_seconds": timeout_s,
    }
    submitted = cli_mod.create(job, cli_mod.QUEUE)
    cli_mod.json_write(root / "submission.json", {
        "label": label,
        "git_commit": commit,
        "arms": [a["name"] for a in arms],
        "trace_first_action": trace_first_action,
        **opt,
        "p0_base_parity": audit["p0_base_parity"],
        "submission": submitted,
    })
    return {"label": label, "git_commit": commit, "output": str(root), "arms": [a["name"] for a in arms], "job": submitted, **opt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arms", help="Comma-separated subset of arms to evaluate (default: P0 + all 8 480k endpoints)")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--trace-first-action", action="store_true")
    parser.add_argument("--eval-profile", choices=EVAL_PROFILES)
    parser.add_argument("--eval-workers-per-gpu", type=int, choices=(1, 2, 4, 6), default=1)
    parser.add_argument("--deadline-seconds", type=int, default=14400)
    args = parser.parse_args()
    arms = parse_arms(args.arms)
    check_workers(arms, args.eval_workers_per_gpu, args.eval_profile, args.trace_first_action)
    if args.check_only:
        extra = dict(eval_profile=args.eval_profile, eval_workers_per_gpu=args.eval_workers_per_gpu)
        print(json.dumps({**check_only(arms), **(extra if args.eval_profile else {})}, indent=2))
        return
    run_unified_eval(args.output, arms, deadline_unix=time.time() + args.deadline_seconds,
                     trace_first_action=args.trace_first_action, eval_profile=args.eval_profile,
                     eval_workers_per_gpu=args.eval_workers_per_gpu)


if __name__ == "__main__":
    main()
