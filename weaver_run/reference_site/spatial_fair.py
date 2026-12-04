"""Run the queued Spatial calibration within the original four-GPU reservation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, asdict

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parents[1]))
from weaver_run.reference_site.rlinf_task0_run import RLINF_COMMIT, write_result

WEAVER_SECONDS = 1680
CHECKPOINT_EVAL_SECONDS = 1250
BATCH_SECONDS = 9400
MPS_RETRY_SECONDS = 1200
FOUR_CARD_SECONDS = 14400
FIRST_ARM = "261204_sp10_fair_fwd_s1"
MPS_RETRY_SOURCE = "261204_sp10_fair_native_s2"
MPS_RETRY_LABEL = "261204_sp10_fair_mps_retry_s1"
FAIR_MODES = ("fair-short-batch", "fair-fwd-greedy", "fair-mps-retry")
SITE_ROOT = Path("/mnt/data/lcx1/dong/WEAVER")
QUEUE_DB = SITE_ROOT.parent / "need_data/experiment_queue_gpu47_20261023/queue.sqlite"


@dataclass(frozen=True)
class Candidate:
    name: str
    mode: str
    micro: int
    pipeline: int
    mps: str
    steps: int
    seconds: int


def candidates():
    # Run the matched MPS control pair early. Reserve time for each native mode.
    return [
        Candidate("full_m28", "async224full", 28, 1, "off", 16, 1020),
        Candidate("full_m28_mps100", "async224full", 28, 1, "on", 16, 1050),
        Candidate("carry_m16", "async224carry", 16, 1, "off", 16, 1050),
        Candidate("sync_m16", "sync224full", 16, 1, "off", 14, 1530),
        Candidate("full_m56", "async224full", 56, 1, "off", 16, 1020),
        Candidate("full_m16_pipe2", "async224full", 16, 2, "off", 16, 1020),
        Candidate("carry_m28", "async224carry", 28, 1, "off", 16, 1050),
        Candidate("sync_m28", "sync224full", 28, 1, "off", 14, 1530),
    ]


def winners(rows):
    best = {}
    for row in rows:
        if not row["valid"]:
            continue
        mode = row["mode"]
        if mode not in best or row["unique_actions_s"] > best[mode]["unique_actions_s"]:
            best[mode] = row
    return {mode: row["name"] for mode, row in best.items()}


def campaign_deadline():
    with sqlite3.connect(QUEUE_DB.as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute("select started_ns from jobs where submission_id=?",
                         ("weaver-run-" + FIRST_ARM,)).fetchone()
    if not row or not row[0]:
        raise RuntimeError("The first four-GPU short run has no dispatcher start timestamp")
    return row[0] / 1e9 + FOUR_CARD_SECONDS


def candidate_argv(root, case):
    return [sys.executable, "-IB", str(SITE / "rlinf_spatial_short.py"),
            "--output", str(root / case.name), "--mode", case.mode,
            "--micro", str(case.micro), "--pipeline", str(case.pipeline),
            "--mps", case.mps, "--steps", str(case.steps)]


def run_candidate(root, case, seconds):
    started = time.time()
    with (root / (case.name + ".log")).open("xb") as log:
        child = subprocess.Popen(candidate_argv(root, case), stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = child.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            status = 124
        finally:
            # Ray's launcher may exit before its last descendant.
            try:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(1)
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=5)
    report = root / case.name / "short_result.json"
    raw = json.loads(report.read_bytes()) if report.is_file() else {}
    rate = raw.get("steady_unique_consumed_valid_actions_per_sec")
    valid = status == 0 and raw.get("ok") is True and isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0
    return dict(**asdict(case), valid=bool(valid), unique_actions_s=rate,
                exit_status=status, elapsed_seconds=time.time() - started, report=str(report))


def wait_cards_released(deadline):
    from weaver_run.reference_site.rlinf_task0_run import GPU_UUIDS
    from weaver_run.reference_site.dispatcher import agent
    from weaver_run.reference_site.rlinf_spatial_short import MPS_AUTH
    server = agent.mps_authorization(MPS_AUTH)["server"]["pid"]
    while True:
        query = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,process_name",
                                         "--format=csv,noheader,nounits"], text=True, timeout=8)
        users = [line for line in query.splitlines() if line.split(",")[0].strip() in GPU_UUIDS
                 and "nvidia-cuda-mps-server" not in line]
        clients = agent.query(["nvidia-cuda-mps-control"], f"get_client_list {server}\n").strip()
        if not users and not clients:
            return
        if time.time() >= deadline:
            raise RuntimeError(f"GPU4–7 still have live CUDA clients: {users}, MPS {clients}")
        time.sleep(1)


def run_batch(root):
    deadline = min(campaign_deadline(), time.time() + BATCH_SECONDS) - 10
    from weaver_run.reference_site.rlinf_spatial_short import steady_counts
    reference_dir = root.parent / "261204_sp10_async224full_s1/rollout_counters"
    reference = steady_counts(reference_dir, 16)
    rows = [dict(name="full_m16_pos152",mode="async224full",valid=True,
                 unique_actions_s=reference["steady_unique_consumed_valid_actions_per_sec"],
                 source=str(reference_dir),details=reference)]
    for case in candidates():
        wait_cards_released(min(deadline, time.time() + 30))
        seconds = min(case.seconds, int(deadline - time.time()) - 8)
        if seconds <= 0:
            raise TimeoutError("The four-card budget is exhausted")
        rows.append(run_candidate(root, case, seconds))
        write_result(root / "fair_short_summary.json", {"candidates":rows,"fastest_measured":winners(rows),
                                                        "absolute_deadline_unix":deadline})
    if any(not row["valid"] for row in rows):
        raise RuntimeError("One or more candidate runs failed; see fair_short_summary.json")


def failed_mps_candidate(root):
    from weaver_run.reference_site.rlinf_counters.counts import events_from_directory
    if root.name != MPS_RETRY_LABEL:
        raise ValueError(f"Use the single retry label {MPS_RETRY_LABEL}")
    source = root.parent / MPS_RETRY_SOURCE
    receipt = json.loads((source / "submission.json").read_bytes())
    if (receipt["position"] != 160 or receipt["label"] != source.name
            or receipt["output"] != str(source) or receipt["mode"] != "fair-short-batch"):
        raise ValueError("Original MPS arm must belong to queue position 160")
    case = next(case for case in candidates() if case.name == "full_m28_mps100")
    report = source / case.name / "short_result.json"
    data = json.loads(report.read_bytes())
    summary = json.loads((source / "fair_short_summary.json").read_bytes())
    rows = [r for r in summary["candidates"] if r["name"] == case.name]
    if len(rows) != 1:
        raise ValueError("Missing a unique original MPS result")
    row = rows[0]
    if (any(row[k] != v for k, v in asdict(case).items()) or row["report"] != str(report)
            or any(data[k] != getattr(case, k) for k in ("mode", "micro", "pipeline", "mps", "steps"))
            or row["valid"] is not False or not row["exit_status"] or row["unique_actions_s"] is not None
            or data["ok"] is not False or not data.get("error")
            or data.get("steady_unique_consumed_valid_actions_per_sec") is not None):
        raise ValueError("Original MPS arm must have failed without a measured rate")
    directory = report.parent / "rollout_counters"
    ranks = {r["rank"] for r in events_from_directory(directory)
             if r["event"] == "trained" and r["rank_update"] == case.steps}
    if ranks == set(range(4)):
        raise ValueError("Original MPS arm already completed its measured updates")
    return case


def run_mps_retry(root):
    case = failed_mps_candidate(root)
    deadline = min(campaign_deadline(), time.time() + MPS_RETRY_SECONDS) - 20
    if time.time() >= deadline:
        raise TimeoutError("Four-card campaign deadline reached")
    wait_cards_released(min(deadline, time.time() + 30))
    seconds = min(case.seconds, int(deadline - time.time()))
    if seconds <= 0:
        raise TimeoutError("No GPU time remains for the MPS retry")
    row = run_candidate(root, case, seconds)
    write_result(root / "fair_short_summary.json", dict(candidates=[row], fastest_measured=winners([row]),
                 source=str(root.parent / MPS_RETRY_SOURCE), source_position=160, absolute_deadline_unix=deadline))
    if not row["valid"]:
        raise RuntimeError("MPS retry did not produce a valid measurement")


def checked_weights(train_root):
    receipt = json.loads((train_root / "training_queue_receipt.json").read_bytes())
    if not receipt.get("all_owned_exited") or not receipt.get("acceptance",{}).get("passed"):
        raise ValueError("Missing training acceptance or worker cleanup")
    model = train_root / "formal_v3/training/checkpoints"
    manifest = json.loads((model / "manifest.json").read_bytes())
    report = json.loads((train_root / "spatial_short_run.json").read_bytes())
    weights = model / "latest_weights.pt"
    step = int(manifest["steps"]["policy"])
    if (report["run_id"] != receipt["run_id"] or report["final"]["policy_step"] != step
            or manifest.get("reason") != "final" or step < 1
            or manifest["metadata"]["run_id"] != receipt["run_id"]
            or manifest["weights_bytes"] != weights.stat().st_size):
        raise ValueError("Missing completed train/cleanup or final policy manifest")
    digest = hashlib.sha256()
    with weights.open("rb") as fp:
        for block in iter(lambda: fp.read(4*1024*1024), b""):
            digest.update(block)
    if digest.hexdigest() != report["final"]["sha256"]:
        raise ValueError("Frozen policy differs from accepted training checkpoint")
    return weights, step


def run_eval(root):
    from weaver_run.reference_site.rlinf_spatial10_run import _run_weaver_public_p0_host
    weights, step = checked_weights(root.parent / FIRST_ARM)
    summary = _run_weaver_public_p0_host(root, suite337=True, weights=weights,
                policy_step=step, greedy_only=True, deadline_unix=min(campaign_deadline(), time.time()+CHECKPOINT_EVAL_SECONDS)-5)
    score = summary["by_mode"]["greedy"]
    if int(score["episodes"]) != 500:
        raise RuntimeError("Missing matched frozen episodes")
    write_result(root / "fair_frozen_result.json", dict(policy_step=step, source=FIRST_ARM, greedy=score,
                 reached_90_percent=int(score["successes"]) >= 450))


def check(root, mode):
    from weaver_run.reference_site.rlinf_spatial10_run import _stage1c_reference, MUJOCO_337, PUBLIC_MODEL, SOURCE
    if subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip() != RLINF_COMMIT:
        raise ValueError("RLinf source revision changed")
    if mode in ("fair-short-batch", "fair-mps-retry"):
        cases = [failed_mps_candidate(root)] if mode == "fair-mps-retry" else candidates()
        for case in cases:
            subprocess.run([*candidate_argv(root, case), "--check-only"], check=True, timeout=140)
    else:
        meta = json.loads((root.parent / FIRST_ARM / "experiment.json").read_bytes())
        if not (meta.get("spatial_comparison") and meta.get("fp8_bf16_forward") and
                meta.get("pretrained_policy") == "traj1" and PUBLIC_MODEL.is_dir() and MUJOCO_337.is_dir()):
            raise ValueError("Unexpected frozen experiment identity")
        _stage1c_reference(all_cases=True)
    print(json.dumps(dict(valid=True,cuda_initialized=False,rlinf_git_commit=RLINF_COMMIT)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=FAIR_MODES, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        check(args.output,args.mode)
    elif args.mode == "fair-fwd-greedy":
        run_eval(args.output)
    elif args.mode == "fair-mps-retry":
        run_mps_retry(args.output)
    else:
        run_batch(args.output)


if __name__ == "__main__":
    main()
