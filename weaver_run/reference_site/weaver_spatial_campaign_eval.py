"""Evaluate native immutable WEAVER checkpoints on paired Spatial-10 cases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE.parents[1]))
sys.path.insert(0, str(SITE.parent / "engine"))

from spatial_action_comparison import ACTION_BUDGET, MILESTONES
from weaver_run.reference_site.rlinf_spatial10_run import PUBLIC_MODEL, STAGE1C_ROOT, _run_weaver_public_p0_host, base_run
from weaver_run.reference_site.rlinf_counters.paper_task_subset import parse_task_ids


def run_p0(root, deadline):
    import fcntl
    spec = json.loads((root / "experiment.json").read_bytes())
    tasks = parse_task_ids(spec["train_task_ids"])
    model_receipt = PUBLIC_MODEL.parent / "spatial_traj1_download.done.json"
    model = json.loads(model_receipt.read_bytes())
    if (not model["ok"] or model["repo_id"] != "Haozhan72/Openvla-oft-SFT-libero-spatial-traj1"
            or any((PUBLIC_MODEL / name).stat().st_size != info["bytes"] for name, info in model["files"].items())):
        raise ValueError("Public Spatial checkpoint differs from its download receipt")
    references = [STAGE1C_ROOT / f"public_p0_weaver_shard{i}.json" for i in range(4)]
    identity = dict(git_commit=spec["git_commit"], task_ids=list(tasks), model=str(PUBLIC_MODEL.resolve()),
                    model_manifest_sha256=hashlib.sha256(model_receipt.read_bytes()).hexdigest(),
                    stage1c_shas=[hashlib.sha256(p.read_bytes()).hexdigest() for p in references],
                    engine="3.3.7", rendering="egl", eval_batch_size=1)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = root.parent.parent / "library" / "native-spatial-subset-p0" / key
    cache.mkdir(exist_ok=True, parents=True)
    marker = cache / "verified.json"
    full = cache / "public_p0_weaver_full.json"
    with (cache / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if time.time() >= deadline:
            raise TimeoutError("Native P0 evaluation deadline reached")
        reused = marker.is_file()
        if not reused:
            _run_weaver_public_p0_host(cache, suite337=True, task_ids=tasks, deadline_unix=deadline)
            base_run.write_result(marker, dict(identity=identity, full_sha256=hashlib.sha256(full.read_bytes()).hexdigest()))
        verified = json.loads(marker.read_bytes())
        contents = full.read_bytes()
        if verified["identity"] != identity or hashlib.sha256(contents).hexdigest() != verified["full_sha256"]:
            raise ValueError("Cached native P0 identity or verified episode file changed")
        panel = json.loads(contents)
        if (not panel["complete"] or panel["total_episodes"] != len(tasks)*100
                or set(panel["per_task"]) != {str(t) for t in tasks}
                or any(panel["per_task"][str(t)][m]["episodes"] != 50 for t in tasks for m in ("greedy", "stochastic"))):
            raise ValueError("Cached native P0 panel is incomplete")
    base_run.write_result(root / "spatial_p0.json", dict(**verified, complete=True, reused=reused, full=str(full),
                          by_mode=panel["by_mode"], per_task=panel["per_task"]))


def run(root, deadline):
    training = root / "formal_v3" / "training"
    report = root / "spatial_comparison.json"
    receipt = json.loads((root / "training_queue_receipt.json").read_bytes())
    spec = json.loads((root / "experiment.json").read_bytes())
    tasks = parse_task_ids(spec.get("train_task_ids"))
    budget = spec.get("policy_action_budget", ACTION_BUDGET)
    milestones = spec.get("action_milestones", MILESTONES)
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
    for target in milestones:
        directory = training / "action_milestones" / str(target)
        measure = json.loads((directory / "measurement.json").read_bytes())
        actions = measure["known_action_steps"]
        if (measure["target_policy_actions"] != target or not target <= actions <= budget
                or target == budget and actions != budget):
            raise ValueError(f"Checkpoint action count disagrees with milestone {target}")
        out = root / ("frozen_actions_%d" % target)
        out.mkdir(exist_ok=True)
        started = time.time()
        summary = _run_weaver_public_p0_host(out, suite337=True, weights=directory / "latest_weights.pt",
                                             policy_step=measure["policy_step"], greedy_only=target < budget,
                                             task_ids=tasks,
                                             deadline_unix=deadline)
        evidence.append(dict(**measure, scores=summary["by_mode"], output=str(out), evaluation_seconds=time.time()-started))
        base_run.write_result(report, record)
    record.update(complete=True, finished_unix=time.time())
    base_run.write_result(report, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--p0", action="store_true", help="Evaluate the native starting actor on paired Spatial cases")
    args = parser.parse_args()
    (run_p0 if args.p0 else run)(args.root, args.deadline)
