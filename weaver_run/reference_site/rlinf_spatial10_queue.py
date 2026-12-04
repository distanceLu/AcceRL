"""Queue admission for pinned four-GPU RLinf Spatial-10 public traj1 probes, sweeps, and 1M runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory


PROFILE = "rlinf_spatial10"
TIMEOUT_BY_MODE = {
    "probe-ab-p0": 3 * 60 * 60,
    "task5-p0-mj337": 60 * 60,
    "suite-p0-mj337": 3 * 60 * 60,
    "speed-sweep": 3 * 60 * 60,
    "train-1m": 12 * 60 * 60,
}


def receipt_for(record, row):
    return {
        "label": record["label"],
        "mode": record["mode"],
        "output": record["output"],
        "submission_id": record["job"]["submission_id"],
        "job_id": row["id"],
        "state": row["state"],
        "position": row["position"],
        "git_commit": record["git_commit"],
        "rlinf_git_commit": record["rlinf_git_commit"],
        "waiting_behind": record["waiting_behind"],
    }


def submit(
    cli,
    label,
    *,
    mode,
    rlinf_commit,
    check_only=False,
    speed_sweep_dir=None,
    lr=None,
    value_lr=None,
    critic_warmup_steps=10,
    staleness_threshold=None,
    target_env_steps=1_000_000,
    save_interval=50,
):
    cli.require(cli.LABEL.fullmatch(label), "Invalid RLinf Spatial-10 experiment label")
    cli.require(mode in TIMEOUT_BY_MODE, f"Unsupported RLinf Spatial-10 mode: {mode!r}")
    root = cli.EXPERIMENTS / label
    cli.require(root.resolve() == root, "Redirected RLinf Spatial-10 output directory")
    sid = "weaver-rlinf-sp10-" + label
    found = cli.lookup(sid)
    record_path = root / "experiment.json"
    receipt_path = root / "submission.json"
    if root.exists() or found:
        cli.require(record_path.is_file(), "Missing RLinf Spatial-10 experiment identity for this label")
        previous = json.loads(record_path.read_bytes())
        cli.require(
            previous.get("profile") == PROFILE
            and previous.get("mode") == mode
            and previous.get("label") == label
            and previous.get("output") == str(root)
            and previous.get("job", {}).get("submission_id") == sid,
            "Experiment label already belongs to another run",
        )
        if found:
            job = previous["job"]
            cli.require(
                all(found[key] == job[key] for key in ("name", "cwd", "manual", "timeout_seconds"))
                and json.loads(found["argv_json"]) == job["argv"],
                "Existing queue row differs from admission",
            )
            receipt = receipt_for(previous, found)
            if not check_only and not receipt_path.exists():
                cli.json_write(receipt_path, receipt)
            return receipt
        cli.require(set(root.iterdir()) == {record_path}, "Output has artifacts without a queue row")

    commit = cli.published(cli.CHECKOUT, push=not check_only)
    runtime = cli.HOME / "library" / "rlinf-spatial10-code" / commit
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists():
        cli.revision(runtime, commit)
    else:
        cli.pin_worktree(cli.CHECKOUT, runtime, commit)
    runner = runtime / "weaver_run/reference_site/rlinf_spatial10_run.py"
    argv = [
        cli.PYTHON, "-I", "-B", str(runner),
        "--output", str(root),
        "--mode", mode,
        "--critic-warmup-steps", str(critic_warmup_steps),
        "--target-env-steps", str(target_env_steps),
        "--save-interval", str(save_interval),
    ]
    if speed_sweep_dir is not None:
        argv += ["--speed-sweep-dir", str(speed_sweep_dir)]
    if lr is not None:
        argv += ["--lr", str(lr)]
    if value_lr is not None:
        argv += ["--value-lr", str(value_lr)]
    if staleness_threshold is not None:
        argv += ["--staleness-threshold", str(staleness_threshold)]

    output = cli.cpu([*argv, "--check-only"], cwd=runtime, timeout=300).strip().splitlines()
    cli.require(output, "RLinf Spatial-10 CPU admission returned no result")
    admission = json.loads(output[-1])
    cli.require(
        admission.get("valid") is True
        and admission.get("cuda_initialized") is False
        and admission.get("rlinf_git_commit") == rlinf_commit,
        "RLinf Spatial-10 CPU admission or pinned revision failed",
    )
    cli.require(cli.published(cli.CHECKOUT) == commit, "Published maintenance branch changed during admission")
    cli.revision(runtime, commit)
    if check_only:
        return dict(
            state="checked",
            label=label,
            mode=mode,
            output=str(root),
            git_commit=commit,
            rlinf_git_commit=rlinf_commit,
            admission=admission,
        )

    active = cli.queue_rows("select id from jobs where state in ('running','queued','blocked') order by position")
    job = dict(
        name=f"RLinf Spatial10 ({mode}) {label}",
        submission_id=sid,
        cwd=str(runtime),
        argv=argv,
        manual=False,
        timeout_seconds=TIMEOUT_BY_MODE[mode],
    )
    record = dict(
        profile=PROFILE,
        mode=mode,
        label=label,
        output=str(root),
        git_commit=commit,
        rlinf_git_commit=rlinf_commit,
        job=job,
        admission=admission,
        waiting_behind=[row["id"] for row in active],
    )
    if root.exists():
        cli.json_write(record_path, record)
    else:
        with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix=".rlinf-sp10-admit-") as stage:
            stage = Path(stage)
            cli.json_write(stage / record_path.name, record)
            stage.rename(root)
    item = cli.create(job, cli.QUEUE)
    receipt = receipt_for(record, item)
    cli.json_write(receipt_path, receipt)
    return receipt
