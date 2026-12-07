"""Submit the four-card Task 0 on-policy distillation probe on the original station."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


TIMEOUT_SECONDS = 7200
PROFILE = "task0_distill"


def options(student, teacher, *, updates=160, chunks_per_rank=8, micro_batch=2, lr=1e-4, seed=41,
            freeze_student_vision=False, reuse_student_vision=False, reuse_teacher_vision=False):
    student, teacher = Path(student).resolve(), Path(teacher).resolve()
    if student == teacher:
        raise ValueError("Student and teacher must be distinct native checkpoints")
    if reuse_student_vision and not freeze_student_vision:
        raise ValueError("--reuse-student-vision requires --freeze-student-vision")
    if reuse_teacher_vision and not reuse_student_vision:
        raise ValueError("--reuse-teacher-vision requires --reuse-student-vision and --freeze-student-vision")
    if not (updates > 0 and 0 < micro_batch <= chunks_per_rank and math.isfinite(lr) and lr > 0
            and 0 <= seed < 2**31 - 1000):
        raise ValueError("Invalid Task 0 update, chunk batch, learning rate or seed")
    return dict(student=str(student), teacher=str(teacher), updates=updates, chunks_per_rank=chunks_per_rank,
                micro_batch=micro_batch, lr=lr, seed=seed,
                **({"freeze_student_vision": True} if freeze_student_vision else {}),
                **({"reuse_student_vision": True} if reuse_student_vision else {}),
                **({"reuse_teacher_vision": True} if reuse_teacher_vision else {}))


def parameter_args(parameters):
    argv = []
    for key, value in parameters.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv.extend([flag, str(value)])
    return argv


def submit(cli, label, parameters, *, check_only=False, source_commit=None):
    if not cli.LABEL.fullmatch(label):
        raise ValueError("Invalid Task 0 distillation experiment label")
    root = cli.EXPERIMENTS / label
    if root.resolve() != root:
        raise ValueError("Redirected experiment directory")
    sid = "weaver-task0-distill-" + label
    record_path, receipt_path = root / "experiment.json", root / "submission.json"
    found = cli.lookup(sid)
    previous = None
    if root.exists() or found:
        previous = json.loads(record_path.read_bytes())
        if source_commit is not None and previous.get("git_commit") != source_commit:
            raise ValueError("Requested commit differs from existing Task 0 experiment")
        if (previous.get("profile") != PROFILE or previous.get("output") != str(root)
                or previous.get("parameters") != parameters or previous["job"]["submission_id"] != sid):
            raise ValueError("Experiment label already belongs to a different configuration")
        if found:
            job = previous["job"]
            if (any(found[key] != job[key] for key in ("name", "cwd", "manual", "timeout_seconds"))
                    or json.loads(found["argv_json"]) != job["argv"]):
                raise ValueError("Queue fields differ from original admission")
            receipt = job_receipt(previous, found)
            if not check_only and not receipt_path.exists():
                cli.json_write(receipt_path, receipt)
            return receipt
        if set(root.iterdir()) != {record_path}:
            raise ValueError("Orphan experiment artifacts without a queue row")

    branch_head = cli.published(cli.CHECKOUT, push=not check_only)
    commit = cli.source_revision(cli.CHECKOUT, branch_head, source_commit) if source_commit is not None else branch_head
    runtime = cli.HOME / "library" / "task0-distill-code" / commit
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists():
        cli.revision(runtime, commit)
    else:
        cli.pin_worktree(cli.CHECKOUT, runtime, commit)
    runner = runtime / "weaver_run/reference_site/task0_distill_run.py"
    argv = [cli.PYTHON, "-IB", str(runner), "--output", str(root), *parameter_args(parameters)]
    admission = json.loads(cli.cpu([*argv, "--check-only"], cwd=runtime, timeout=300).strip().splitlines()[-1])
    if (admission.get("valid") is not True or admission.get("cuda_initialized") is not False
            or admission["inputs"]["student"]["sha256"] == admission["inputs"]["teacher"]["sha256"]):
        raise ValueError("CPU distillation admission failed")
    if cli.published(cli.CHECKOUT) != branch_head:
        raise ValueError("Published maintenance branch changed during admission")
    cli.revision(runtime, commit)
    if check_only:
        return dict(state="checked", label=label, git_commit=commit, admission=admission)
    job = dict(name="Spatial Task 0 distillation " + label, submission_id=sid,
               cwd=str(runtime), argv=argv, manual=False, timeout_seconds=TIMEOUT_SECONDS)
    record = dict(profile=PROFILE, label=label, output=str(root), git_commit=commit,
                  parameters=parameters, job=job, admission=admission)
    if previous is None:
        with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix=".task0-distill-") as stage:
            stage = Path(stage)
            cli.json_write(stage / record_path.name, record)
            stage.rename(root)
    elif previous != record:
        raise ValueError("Source or checkpoint identity changed since original admission")
    item = cli.create(job, cli.QUEUE)
    receipt = job_receipt(record, item)
    cli.json_write(receipt_path, receipt)
    return receipt


def job_receipt(record, row):
    return dict(label=record["label"], output=record["output"], git_commit=record["git_commit"],
                submission_id=record["job"]["submission_id"], job_id=row["id"],
                state=row["state"], position=row["position"])


def parse(parser):
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--chunks-per-rank", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--freeze-student-vision", action="store_true",
                        help="Keep the restored student vision backbone fixed throughout distillation")
    parser.add_argument("--reuse-student-vision", action="store_true",
                        help="Reuse the frozen student's rollout features for its optimizer updates")
    parser.add_argument("--reuse-teacher-vision", action="store_true",
                        help="Use the same rollout features to label states with a vision-identical teacher")
    parser.add_argument("--check-only", action="store_true")


def main(cli, args):
    import argparse
    import fcntl
    import os
    import socket

    parser = argparse.ArgumentParser(prog="./run.sh task0-distill")
    parser.add_argument("--id", required=True)
    parser.add_argument("--source-commit", help="Full training commit on the published maintenance branch")
    parse(parser)
    kwargs = vars(parser.parse_args(args))
    label, check_only, source_commit = kwargs.pop("id"), kwargs.pop("check_only"), kwargs.pop("source_commit")
    cli.require((os.getuid(), socket.gethostname()) == (1004, "h20-xyff52ab-0001") and
                (cli.HOME / ".owner").read_text() == "WEAVER server catalog v1\n", "Unexpected training server")
    with (cli.EXPERIMENTS / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(submit(cli, label, options(**kwargs), check_only=check_only,
                                source_commit=source_commit), indent=2))
