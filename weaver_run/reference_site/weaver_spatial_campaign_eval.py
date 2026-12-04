"""Evaluate native immutable WEAVER checkpoints on paired Spatial-10 cases."""
import argparse
import json
from pathlib import Path
import sys
import time

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parents[1]))
sys.path.insert(0, str(SITE.parent / "engine"))

from spatial_action_comparison import ACTION_BUDGET, MILESTONES
from weaver_run.reference_site.rlinf_spatial10_run import _run_weaver_public_p0_host, base_run


def run(root, deadline):
    training = root / "formal_v3" / "training"
    report = root / "spatial_comparison.json"
    receipt = json.loads((root / "training_queue_receipt.json").read_bytes())
    if not receipt.get("all_owned_exited") or not receipt.get("acceptance", {}).get("passed"):
        raise ValueError("Training cleanup and final audit must complete before evaluation")
    evidence = []
    renderers = [json.loads(path.read_bytes()) for path in sorted((root / "rendering").glob("real-*.json"))]
    if len(renderers) != receipt["real_workers"] or any(
            r["backend"] != "egl" or r["physics_engine"]["version"] != "3.3.7" for r in renderers):
        raise ValueError("Missing expected training-worker hardware EGL or MuJoCo receipts")
    record = dict(complete=False, milestones=evidence, renderers=renderers, training_started_ns=receipt["started_ns"],
                  evaluation_started_unix=time.time(), wall_deadline_unix=deadline)
    base_run.write_result(report, record)
    for target in MILESTONES:
        directory = training / "action_milestones" / str(target)
        measure = json.loads((directory / "measurement.json").read_bytes())
        actions = measure["known_action_steps"]
        if (measure["target_policy_actions"] != target or not target <= actions <= ACTION_BUDGET
                or target == ACTION_BUDGET and actions != ACTION_BUDGET):
            raise ValueError(f"Checkpoint action count disagrees with milestone {target}")
        out = root / ("frozen_actions_%d" % target)
        out.mkdir(exist_ok=True)
        started = time.time()
        summary = _run_weaver_public_p0_host(out, suite337=True, weights=directory / "latest_weights.pt",
                                             policy_step=measure["policy_step"], greedy_only=target < ACTION_BUDGET,
                                             deadline_unix=deadline)
        evidence.append(dict(**measure, scores=summary["by_mode"], output=str(out), evaluation_seconds=time.time()-started))
        base_run.write_result(report, record)
    record.update(complete=True, finished_unix=time.time())
    base_run.write_result(report, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    run(args.root, args.deadline)
