"""Admit one bounded, hardware-only Green Contexts probe on the GPU4–7 queue."""
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
import time

from weaver_run.reference_site.dispatcher.store import QueueStore
from weaver_run.reference_site.dispatcher.worker import GPU_UUIDS, MPS_PIPE, process_identity, same_process


HOME = Path("/mnt/data/lcx1/dong/WEAVER")
DATABASE = HOME.parent / "need_data/experiment_queue_gpu47_20261023/queue.sqlite"
REPO = Path(__file__).resolve().parents[2]
GPU_IDS = [4, 5, 6, 7]
TIMEOUT = 900
PREFIX = "weaver-green-probe-"


def _job(python, runtime, root, *, contrast):
    if type(contrast) is not bool:
        raise ValueError("Expected a boolean Green probe contrast flag")
    return dict(name="WEAVER Green Contexts probe " + root.name, submission_id=PREFIX + root.name,
                cwd=str(runtime), manual=False, timeout_seconds=TIMEOUT,
                argv=[python, "-I", "-B", str(runtime / "weaver_run/reference_site/green_probe_run.py"),
                      *(["--contrast"] if contrast else []), "--output", str(root)])


def _matches(row, job):
    return (all(row[k] == job[k] for k in ("name", "submission_id", "cwd", "manual", "timeout_seconds"))
            and json.loads(row["argv_json"]) == job["argv"])


def _receipt(record, row):
    return dict(label=record["label"], output=record["output"], git_commit=record["git_commit"],
                contrast=record.get("contrast", False),
                gpu_ids=GPU_IDS, submission_id=record["job"]["submission_id"], job_id=row["id"],
                state=row["state"], position=row["position"])


def verify_lease(root: Path, commit: str, *, contrast=False):
    """Only the exact queue launcher may initialize CUDA. No reservation or MPS changes."""
    root = Path(root)
    if (os.getuid() != 1004 or socket.gethostname() != "h20-xyff52ab-0001"
            or root.parent != HOME / "experiments" or root.resolve(strict=True) != root
            or Path.cwd() != REPO or REPO != HOME / "library/weaver-spatial-code" / commit):
        raise ValueError("Unexpected probe host, checkout or output")
    env = os.environ
    job_id = env.get("EXPERIMENT_QUEUE_JOB_ID")
    if (not job_id or env.get("EXPERIMENT_QUEUE_MANUAL") != "0"
            or env.get("EXPERIMENT_QUEUE_TIMEOUT_SECONDS") != str(TIMEOUT)
            or env.get("CUDA_VISIBLE_DEVICES") != ",".join(GPU_UUIDS)
            or env.get("CUDA_MPS_PIPE_DIRECTORY") != MPS_PIPE):
        raise ValueError("Expected the bounded GPU4–7 queue environment")
    record = json.loads((root / "experiment.json").read_bytes())
    job = record["job"]
    if (record.get("profile") != "green_probe" or record.get("git_commit") != commit
            or record.get("label") != root.name or record.get("output") != str(root)
            or record.get("gpu_ids") != GPU_IDS or record.get("contrast", False) is not contrast
            or job != _job(job["argv"][0], REPO, root, contrast=contrast)):
        raise ValueError("Green probe manifest mismatch")
    # The worker starts the process just before persisting its birth identity.
    deadline = time.monotonic() + 5
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        while True:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row or row["state"] != "running" or not row["launch_claim"] or not _matches(row, job):
                raise ValueError("No matching running Green probe claim")
            if row["identity_json"] or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    if not same_process(json.loads(row["identity_json"] or "null"), process_identity(os.getpid())):
        raise ValueError("GPU queue process birth mismatch")
    return _receipt(record, row)


def _check(cli, job, commit, *, contrast):
    with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix=".green-check-") as scratch:
        output = cli.cpu([*job["argv"][:-1], scratch, "--check-only"], cwd=job["cwd"], timeout=300,
                         env=dict(HOME=scratch, TMPDIR=scratch, XDG_CACHE_HOME=scratch))
        admission = json.loads(output.strip().splitlines()[-1])
        cli.require(admission.get("valid") is True and admission.get("cuda_initialized") is False
                    and admission.get("contrast", False) is contrast
                    and admission.get("git_commit") == commit and admission.get("gpu_ids") == GPU_IDS,
                    "Invalid Green Contexts CPU admission")
        # Exercise the real queue schema with no production worker attached.
        store = QueueStore(Path(scratch) / "private-queue")
        first = store.create(**job)
        cli.require(first["state"] == "queued" and store.create(**job)["id"] == first["id"]
                    and all(first[k] == v for k, v in job.items()), "Isolated probe queue check failed")
    return admission


def submit(cli, label, *, check_only=False, contrast=False):
    cli.require(cli.LABEL.fullmatch(label), "Invalid Green probe ID")
    root = cli.EXPERIMENTS / label
    cli.require(root.resolve() == root and not root.is_symlink(), "Redirected probe output")
    sid = PREFIX + label
    found = cli.lookup(sid)
    if check_only:
        cli.require(not root.exists() and not found, "Choose a fresh probe ID")
    commit = cli.published(cli.CHECKOUT, push=not check_only and not found)
    runtime = cli.CHECKOUT if check_only else cli.prepare_runtime(commit, True)
    job = _job(cli.PYTHON, runtime, root, contrast=contrast)
    record = dict(profile="green_probe", label=label, output=str(root), git_commit=commit,
                  git_branch=cli.BRANCH, gpu_ids=GPU_IDS, contrast=contrast, job=job)
    manifest, receipt = root / "experiment.json", root / "submission.json"
    if root.exists() or found:
        cli.require(manifest.is_file() and not manifest.is_symlink(), "Missing Green probe manifest")
        prior = json.loads(manifest.read_bytes())
        cli.require(all(prior.get(k) == v for k, v in record.items()), "Different experiment bound to ID")
        if found:
            cli.require(_matches(found, job), "Probe queue row differs from manifest")
            result = _receipt(record, found)
            if not receipt.exists():
                cli.json_write(receipt, result)
            return result
        cli.require(set(root.iterdir()) == {manifest}, "Probe artifacts exist without a queue entry")
    admission = _check(cli, job, commit, contrast=contrast)
    cli.require(cli.published(cli.CHECKOUT) == commit, "Published branch changed during admission")
    cli.revision(runtime, commit)
    if check_only:
        return dict(state="checked", label=label, git_commit=commit, gpu_ids=GPU_IDS, contrast=contrast,
                    admission=admission, isolated_queue="passed", production_submission=False)
    cli.ready(allow_waiting=True)
    record["admission"] = admission
    if root.exists():
        cli.json_write(manifest, record)
    else:
        with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix=".green-stage-") as temp:
            stage = Path(temp)
            cli.json_write(stage / manifest.name, record)
            stage.rename(root)
    item = cli.create(job, cli.QUEUE)
    result = _receipt(record, item)
    cli.json_write(receipt, result)
    return result
