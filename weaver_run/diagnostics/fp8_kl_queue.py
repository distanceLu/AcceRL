"""Single-entry, idempotent queue submission for the real-EGL FP8-KL causal probe."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from .fp8_kl_causal import RECIPES
from .panel_common import save


DEFAULT_TRAJ1_CKPT = (
    "/mnt/data/lcx1/dong/WEAVER/experiments/261130_l10_mf12_m95_fp8_gated"
    "/formal_v3/training/checkpoints_initial/latest_weights.pt"
)
DEFAULT_TRAJALL_CKPT = (
    "/mnt/data/lcx1/dong/WEAVER/library/warmstart/libero10_trajall_critic50_v1/latest_weights.pt"
)
DEFAULT_MPS_PIPE = "/dev/shm/mps_lcx1_gpu47_pzero2_20261020/pipe"


DEFAULT_COUNTERFACTUAL_RECIPES = [
    "bf16",
    "fp8_raw",
    "bf16_fwd_fp8_bwd",
    "fp8_keep_vision_down_proj_no_fast",
]


def make_plan(
    commit: str,
    runtime: Path,
    root: Path,
    sid: str,
    *,
    reuse_panels_dir: str | None = None,
    reuse_replay_dir: str | None = None,
) -> dict:
    return {
        "protocol": "accerl_fp8_kl_causal_probe_v2",
        "git_commit": commit,
        "repo_root": str(runtime),
        "output": str(root),
        "submission_id": sid,
        "mps_pipe_dir": DEFAULT_MPS_PIPE,
        "reuse_panels_dir": str(Path(reuse_panels_dir).resolve()) if reuse_panels_dir else None,
        "reuse_replay_dir": str(Path(reuse_replay_dir).resolve()) if reuse_replay_dir else None,
        "checkpoints": {
            "traj1": DEFAULT_TRAJ1_CKPT,
            "trajall": DEFAULT_TRAJALL_CKPT,
        },
        "panel_chunks": 64,
        "traj1_episodes_per_task": 4,
        "trajall_episodes_per_task": 3,
        "counterfactual_steps": 20,
        "horizon_action_steps": 520,
        "seed": 20261202,
        "replay_recipes": list(RECIPES.keys()),
        "counterfactual_recipes": list(DEFAULT_COUNTERFACTUAL_RECIPES),
        "max_seconds": 7200,
    }


def submit(cli, label, status=False, reuse_panels_dir=None, reuse_replay_dir=None, model_free_parity=False):
    if model_free_parity:
        cli.require(reuse_panels_dir is None and reuse_replay_dir is None,
                    "ModelFree parity uses its fixed paired EGL panel and checkpoint")
    label = label or ("model-free-cuda-parity-261204-a" if model_free_parity else "fp8-kl-causal-20261202-a")
    cli.require(cli.LABEL.fullmatch(label) is not None, "Invalid diagnostic label")
    root = cli.EXPERIMENTS / label
    sid = "weaver-fp8kl-" + label
    cli.require(len(sid) <= 64, "Submission ID is too long")
    found = cli.lookup(sid)
    if found or status:
        if found and not status:
            existing = json.loads((root / "plan.json").read_bytes())
            cli.require((existing.get("protocol") == "accerl_mf_cuda_parity_v1") == model_free_parity,
                        "Diagnostic label already belongs to another protocol")
        info = {
            "label": label,
            "submission_id": sid,
            "job_id": found["id"] if found else None,
            "state": found["state"] if found else "not_submitted",
            "output": str(root),
        }
        for name in ("progress.json", "result.json"):
            p = root / name
            if p.is_file():
                info[name[:-5]] = json.loads(p.read_bytes())
        return info

    commit = cli.published(cli.CHECKOUT, push=True)
    runtime = cli.HOME / "library" / "fp8-kl-code" / commit
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists():
        cli.revision(runtime, commit)
    else:
        cli.pin_worktree(cli.CHECKOUT, runtime, commit)

    cli.require(
        not root.exists(),
        "Diagnostic directory already exists without a queue receipt; review it before retrying",
    )
    root.mkdir(mode=0o700)
    if model_free_parity:
        from .model_free_cuda_parity import diagnostic_plan
        plan = diagnostic_plan(commit, runtime, root, sid)
        filename = "model_free_inference_abba.py"
        timeout = plan["queue_seconds"]
    else:
        plan = make_plan(commit, runtime, root, sid, reuse_panels_dir=reuse_panels_dir,
                         reuse_replay_dir=reuse_replay_dir)
        filename = "fp8_kl_causal.py"
        timeout = plan["max_seconds"] + 180
    runner = runtime / "weaver_run/diagnostics" / filename
    argv = [
        "/usr/bin/env",
        "PYTHONNOUSERSITE=1",
        "PYTHONDONTWRITEBYTECODE=1",
        cli.PYTHON,
        str(runner),
        "run",
        "--plan",
        str(root / "plan.json"),
    ]
    plan["job_argv"] = argv
    save(root / "plan.json", plan)
    try:
        cli.require(
            shutil.disk_usage(root).free >= 20 * 1024**3,
            "Diagnostic needs at least 20 GiB free output storage",
        )
        result = cli.cpu([*argv, "--validate-only"], cwd=runtime, timeout=300)
        plan["admission"] = json.loads(result.strip().splitlines()[-1])
        save(root / "plan.json", plan)
        cli.require(
            plan["admission"].get("valid") is True and plan["admission"].get("cuda_initialized") is False,
            "CPU admission failed or touched CUDA",
        )
        cli.require(cli.published(cli.CHECKOUT) == commit, "Published branch changed during admission")
        cli.revision(runtime, commit)
        rows = cli.queue_rows("select id from jobs where state in ('running','queued','blocked')")
        job = {
            "name": ("WEAVER ModelFree CUDA parity " if model_free_parity else "WEAVER FP8-KL real-EGL causal probe ") + label,
            "submission_id": sid,
            "cwd": str(runtime),
            "argv": argv,
            "manual": False,
            "timeout_seconds": timeout,
        }
        save(
            root / "experiment.json",
            {
                "profile": "model_free_cuda_parity" if model_free_parity else "fp8_kl_causal_probe",
                "git_commit": commit,
                "job": job,
                "waiting_behind": [r["id"] for r in rows],
            },
        )
        item = cli.create(job, cli.QUEUE)
        save(
            root / "submission.json",
            {
                "job_id": item["id"],
                "submission_id": sid,
                "git_commit": commit,
                "state": item["state"],
            },
        )
        return {
            "job_id": item["id"],
            "submission_id": sid,
            "state": item["state"],
            "git_commit": commit,
            "output": str(root),
            "waiting_behind": [r["id"] for r in rows],
        }
    except BaseException as exc:
        save(root / "submission_error.json", {"error": repr(exc)})
        raise
