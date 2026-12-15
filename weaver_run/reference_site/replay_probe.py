"""Queue-only Spatial first-frame replay. Outputs never enter evaluation score tables."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from weaver_run.reference_site import unified_spatial_eval as ev

PROFILES = ("native", "workspace", "strict", "no_cudnn_sdp")


def parse_profiles(spec):
    names = spec.split(",")
    if len(names) != len(set(names)) or any(k not in PROFILES for k in names):
        raise argparse.ArgumentTypeError("Choose unique profiles: " + ",".join(PROFILES))
    return names


def schedule(profiles, launches):
    """Counterbalance task order, with same-order replicates in separate processes."""
    if launches not in (2, 4, 6):
        raise ValueError("Use two, four or six independent process groups per profile")
    orders = ("forward", "reverse", "reverse", "forward", "forward", "reverse")
    return [(p, orders[i]) for i in range(launches) for p in profiles]


def options(argv, *, worker):
    p = argparse.ArgumentParser(prog="run.sh replay-probe", description=__doc__)
    if worker:
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--expected-hash", required=True)
    else:
        p.add_argument("--id", dest="label", required=True)
        p.add_argument("--check-only", action="store_true")
    p.add_argument("--source", required=True, help="Completed three-task AcceRL experiment")
    p.add_argument("--milestone", choices=("120000", "240000", "360000", "480000"), default="480000")
    p.add_argument("--profiles", type=parse_profiles, default="native")
    p.add_argument("--launches", type=int, choices=(2, 4, 6), default=4)
    args = p.parse_args(argv)
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,39}", args.source):
        p.error("Use a single source experiment label")
    return args


def resolve(args, experiments):
    directory = experiments / args.source
    if directory.resolve(strict=True) != directory:
        raise ValueError("Unexpected source directory")
    spec = ev.resolve_arm_spec("probe", "accerl", args.source, experiments_root=experiments,
                               milestone=args.milestone)
    if (Path(spec["weights"]) != directory / "formal_v3/training/action_milestones" / args.milestone / "latest_weights.pt"
            or not spec["original_eval_full"]):
        raise ValueError("A complete paired training and evaluation milestone is required")
    meta = json.loads((directory / "experiment.json").read_bytes())
    full = json.loads(Path(spec["original_eval_full"]).read_bytes())
    receipts = full["load_audits"]
    if (meta.get("train_task_ids") != list(ev.TASKS) or not full["complete"] or len(receipts) != 4
            or not all(x == receipts[0] for x in receipts) or receipts[0]["policy_step"] != spec["policy_step"]
            or not re.fullmatch("[a-f0-9]{64}", receipts[0]["weights_sha256"])):
        raise ValueError("Unexpected Spatial training or model load receipts")
    spec["expected_hash"] = receipts[0]["weights_sha256"]
    ev.check_only([spec])
    return spec


def submit_probe(cli, argv):
    args = options(argv, worker=False)
    cli.require(cli.LABEL.fullmatch(args.label), "Choose a valid --id")
    commit = cli.revision(cli.CHECKOUT)
    spec = resolve(args, cli.EXPERIMENTS)
    groups = schedule(args.profiles, args.launches)
    receipt = dict(label=args.label, git_commit=commit, policy=spec, groups=groups,
                   capture="native_forward", protocol="spatial_fixed_forward_v1")
    if args.check_only:
        return dict(receipt, check_only=True)
    root = cli.EXPERIMENTS / args.label
    sid = "weaver-replay-probe-" + args.label
    cli.require(cli.lookup(sid) is None and not root.exists() and not root.is_symlink(),
                "Choose a fresh probe ID")
    cli.require(cli.published(cli.CHECKOUT, push=True) == commit, "Replay code was not published")
    cli.ready(allow_waiting=True)
    runtime = cli.prepare_runtime(commit, True)
    timeout = max(1800, 450 * (len(groups) + 1))
    command = ["/usr/bin/env", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1",
               cli.PYTHON, "-Bu", "-m", "weaver_run.reference_site.replay_probe",
               "--source", args.source, "--milestone", args.milestone, "--profiles", ",".join(args.profiles),
               "--launches", str(args.launches), "--expected-hash", spec["expected_hash"], "--output", str(root)]
    job = dict(name="WEAVER replay-probe " + args.label, submission_id=sid, cwd=str(runtime),
               argv=command, manual=False, timeout_seconds=timeout)
    root.mkdir(mode=0o700)
    cli.json_write(root / "probe_request.json", receipt)
    receipt["submission"] = cli.create(job, cli.QUEUE)
    cli.json_write(root / "submission.json", receipt)
    return receipt


def compare_cases(left, right, left_logits, right_logits):
    import numpy as np
    from weaver_run.reference_site.replay_layers import compare_layers
    for key in ("pair_id", "initial_state_hash", "action_seed", "env_seed"):
        if left[key] != right[key]:
            raise ValueError("Case identity changed: " + key)
    if left_logits.shape != right_logits.shape:
        raise ValueError("Logits shape mismatch")
    layers = compare_layers(left["layers"], right["layers"])
    first = None
    for key in ("image_sha256", "processed", "batch", "action_only"):
        if left[key] != right[key]:
            first = key
            break
    valid_trace = all(case["instrumented_exact"] and case["within_process_exact"] for case in (left, right))
    exact = left["passes"][0]["sha256"] == right["passes"][0]["sha256"]
    if not first and not exact:
        first = (layers["first_different"] if valid_trace and layers["same_order"] else None) or "logits_unlocalized"
    return dict(pair_id=left["pair_id"], first_observed=first, exact_logits=exact,
                trace_controls_pass=valid_trace, layers=layers,
                argmax_changes=int(np.count_nonzero(left_logits.argmax(-1) != right_logits.argmax(-1))),
                max_abs=float(np.abs(left_logits - right_logits).max()))


def compare_groups(a, b):
    import numpy as np
    results = []
    for i, gpu in enumerate(ev.site.GPU_UUIDS):
        docs = []
        for root in (a, b):
            doc = json.loads((root / f"probe_shard{i}.json").read_bytes())
            if not doc["complete"] or doc["gpu"] != gpu or doc["identity"]["shard_index"] != i:
                raise ValueError("Unexpected replay shard")
            # Each launch has an isolated engine symlink. Compare resolved packages
            # and the actual mapped libraries, not incidental output directory names.
            engine = doc["identity"]["engine"]
            engine["package"] = str(Path(engine["package"]).resolve(strict=True))
            docs.append(doc)
        for key in ("model_sha256", "load_audit", "identity"):
            if docs[0][key] != docs[1][key]:
                raise ValueError("Replays disagree on " + key)
        cases = [{x["pair_id"]: x for x in d["probes"]} for d in docs]
        if len(cases[0]) != 4 or cases[0].keys() != cases[1].keys():
            raise ValueError("Wrong probe roster")
        for key in sorted(cases[0]):
            left, right = [x[key] for x in cases]
            arrays = [np.load(d / f"inputs_shard{i}" / (x["file"] + ".npy"), allow_pickle=False)
                      for d, x in ((a, left), (b, right))]
            item = compare_cases(left, right, *arrays)
            results.append(dict(shard=i, **item))
    return dict(left=a.name, right=b.name, cases=results,
                unequal_logits=sum(not z["exact_logits"] for z in results),
                control_failures=sum(not z["trace_controls_pass"] for z in results),
                changed_argmax=sum(z["argmax_changes"] > 0 for z in results))


def main():
    args = options(None, worker=True)
    root = args.output.resolve(strict=True)
    if root.parent != ev.EXPERIMENTS_ROOT or root != args.output:
        raise ValueError("Probe output is outside the site")
    ev.verify_host_binding(root)
    spec = resolve(args, ev.EXPERIMENTS_ROOT)
    stages = schedule(args.profiles, args.launches)
    request = json.loads((root / "probe_request.json").read_bytes())
    if (spec["expected_hash"] != args.expected_hash or request["policy"] != spec
            or request["groups"] != [list(s) for s in stages]):
        raise ValueError("Probe plan changed after admission")
    deadline = time.time() + max(1800, 450 * (len(stages) + 1)) - 30
    summary = dict(complete=False, started_unix=time.time(), groups=[], comparisons=[],
                   git_commit=request["git_commit"], protocol=request["protocol"])
    write = ev.site.base_run.write_result
    output = root / "probe_summary.json"
    write(output, summary)
    folders = []
    for i, (profile, order) in enumerate([("native", "forward"), *stages]):
        stage = root / (f"run_{i:02d}_{profile}_{order}" if i else "capture")
        stage.mkdir(mode=0o700)
        paths = ev.site._run_weaver_public_p0_host(
            stage, suite337=True, task_ids=ev.TASKS, greedy_only=True, weights=Path(spec["weights"]),
            policy_step=spec["policy_step"], replay_probe=(order, profile, root / "capture" if i else None),
            deadline_unix=deadline)
        docs = [json.loads(p.read_bytes()) for p in paths]
        if len(docs) != 4 or any(not d["complete"] or d["profile"] != profile or d["order"] != order
                                 or len(d["probes"]) != 4 or d["load_audit"]["weights_sha256"] != args.expected_hash
                                 or d["gpu"] != ev.site.GPU_UUIDS[n] for n, d in enumerate(docs)):
            raise ValueError("Probe group failed validation")
        summary["groups"].append(dict(path=stage.name, pids=[d["pid"] for d in docs],
                                      model_hashes=[d["model_sha256"] for d in docs]))
        for prior in folders:
            summary["comparisons"].append(compare_groups(prior, stage))
        folders.append(stage)
        write(output, summary)
    summary.update(complete=True, finished_unix=time.time())
    write(output, summary)


if __name__ == "__main__":
    main()
