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


def evaluate_milestone(out, spec, tasks, deadline, weights, step, *, greedy_only):
    fast = spec.get("eval_workers_per_gpu", 1) == 6
    options = {}
    if fast:
        expected = dict(profile='no_cudnn_sdp', trace_first_action=True,
                        modes=['greedy','stochastic'], workers_per_gpu=6)
        if (spec.get("milestone_eval") != expected or tuple(tasks or ()) != (5, 7, 8)
                or not spec.get("spatial_comparison") or spec.get("spatial_short_run")):
            raise ValueError("Invalid six-worker milestone protocol")
        options = dict(trace_first_action=True, eval_profile="no_cudnn_sdp", eval_workers_per_gpu=6)
    result = _run_weaver_public_p0_host(out, suite337=True, weights=weights, policy_step=step,
                                        greedy_only=greedy_only and not fast, task_ids=tasks,
                                        deadline_unix=deadline, **options)
    if fast:
        raw = json.loads((out / "public_p0_weaver_full.json").read_bytes())
        backend = raw.get("eval_backend", {})
        audits = raw.get("load_audits", [])
        if (not raw.get("complete") or raw.get('eval_workers_per_gpu') != 6
                or raw.get("evaluator_processes") != 24
                or backend.get("profile") != "no_cudnn_sdp" or backend.get("cudnn_sdp") is not False
                or backend.get('cublas_workspace') is not None or result.get("eval_backend") != backend
                or raw.get("by_mode") != result["by_mode"]
                or set(result["by_mode"]) != {"greedy", "stochastic"}
                or any(x["episodes"] != 150 for x in result["by_mode"].values())
                or len(audits) != 4 or any(x != audits[0] or x["policy_step"] != step for x in audits)
                or len(raw["rows"]) != 300 or not all(r.get("first_action", {}).get("model_sha256") for r in raw["rows"])):
            raise ValueError("Invalid milestone backend, weights, workers or coverage")
    return result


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
    stopped_early = receipt.get("runner_final_state") == "stopped_by_user"
    record = dict(complete=False, milestones=evidence, renderers=renderers, training_started_ns=receipt["started_ns"],
                  evaluation_started_unix=time.time(), wall_deadline_unix=deadline,
                  **({"stopped_early": True} if stopped_early else {}))
    if spec.get("milestone_eval"):
        record["milestone_eval"] = spec["milestone_eval"]
    base_run.write_result(report, record)
    for target in milestones:
        directory = training / "action_milestones" / str(target)
        measure_path = directory / "measurement.json"
        if stopped_early and not measure_path.is_file():
            continue
        measure = json.loads(measure_path.read_bytes())
        actions = measure["known_action_steps"]
        if (measure["target_policy_actions"] != target or not target <= actions <= budget
                or (not stopped_early and target == budget and actions != budget)):
            raise ValueError(f"Checkpoint action count disagrees with milestone {target}")
        out = root / ("frozen_actions_%d" % target)
        out.mkdir(exist_ok=True)
        started = time.time()
        summary = evaluate_milestone(out, spec, tasks, deadline, directory / "latest_weights.pt",
                                     measure["policy_step"], greedy_only=(stopped_early or target < budget))
        evidence.append(dict(**measure, scores=summary["by_mode"], output=str(out), evaluation_seconds=time.time()-started))
        base_run.write_result(report, record)
    if stopped_early:
        final_dir = training / "checkpoints"
        final_manifest = json.loads((final_dir / "manifest.json").read_bytes())
        final_step = int(final_manifest["steps"]["policy"])
        budget_status = final_manifest.get("metadata", {}).get("budget_status", {})
        out = root / f"frozen_stopped_step_{final_step}"
        out.mkdir(exist_ok=True)
        started = time.time()
        summary = evaluate_milestone(out, spec, tasks, deadline, final_dir / "latest_weights.pt",
                                     final_step, greedy_only=False)
        evidence.append(dict(target_policy_actions=None, stopped_early=True, policy_step=final_step,
                             known_action_steps=budget_status.get("known_action_steps"),
                             known_reset_steps=budget_status.get("known_reset_steps"),
                             scores=summary["by_mode"], output=str(out), evaluation_seconds=time.time()-started))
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
