"""Run a paired Task 0 single-teacher test within one original-station four-GPU lease."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "weaver_run/engine"
sys.path[:0] = [str(REPO), str(ENGINE)]
from weaver_run.engine.frozen_policy_eval import APPROVED_GPUS, atomic_json, file_sha, load_snapshot
from weaver_run.engine.spatial_action_comparison import ENGINE as MUJOCO_DIR, engine_overlay
from weaver_run.git_version import revision
from weaver_run.reference_site.rlinf_spatial10_run import GpuTelemetryRecorder
from weaver_run.reference_site.task0_distill_queue import TIMEOUT_SECONDS, options, parameter_args, parse


LIBERO_CONFIG = Path("/mnt/data/lcx1/dong/WEAVER/experiments/261203_sp10_ab_p0_probe/weaver-libero-config/config.yaml")
EVAL_SEED = 20261026  # The official fifty Task 0 initial states and seeds used for the source snapshots.
FINAL_EVAL_RESERVE = 600


def check_inputs(parameters):
    import torch

    inputs = {}
    shared_vision_payloads = []
    for name in ("student", "teacher"):
        path = Path(parameters[name])
        if not any(path.is_relative_to(root) for root in ("/mnt/data/lcx1", "/cpfs01")):
            raise ValueError("Native checkpoint must be in the project data workspace")
        data, inputs[name] = load_snapshot(path, math.inf)
        if name == "student" and parameters.get("freeze_student_vision"):
            from weaver_run.engine.task0_distill_runtime import vision_parameters
            vision_count = len(vision_parameters(data["models"]["policy"]["state_dict"]))
            if not vision_count:
                raise ValueError("No saved vision backbone tensors for the student freeze ablation")
            inputs[name]["frozen_vision_tensors"] = vision_count
        if parameters.get("reuse_teacher_vision"):
            shared_vision_payloads.append(data)
        del data
    student, teacher = (v["metadata"] for v in (inputs["student"], inputs["teacher"]))
    if (inputs["student"]["sha256"] == inputs["teacher"]["sha256"]
            or student["args"] != teacher["args"]
            or student["args"]["benchmark"] != "libero_spatial"
            or student["trainable_names_sha256"] != teacher["trainable_names_sha256"]):
        raise ValueError("Use distinct native Spatial weights from one compatible base and action head")
    args = student["args"]
    if not Path(args["pretrained_checkpoint"]).is_dir() or (args["checkpoint2"] and not Path(args["checkpoint2"]).is_file()):
        raise ValueError("Checkpoint base files are absent")
    if not (MUJOCO_DIR / "libmujoco.so.3.3.7").is_file() or not LIBERO_CONFIG.is_file():
        raise ValueError("Missing pinned LIBERO / MuJoCo 3.3.7 environment")
    for name in ("task0_distill.py", "task0_distill_eval.py"):
        if not (ENGINE / name).is_file():
            raise ValueError(f"Missing Task 0 entry point {name}")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU admission initialized CUDA")
    admission = dict(valid=True, cuda_initialized=False, inputs=inputs)
    if shared_vision_payloads:
        from weaver_run.engine.task0_vision_identity import verify_shared_vision
        admission["shared_vision"] = verify_shared_vision(*shared_vision_payloads)
    return admission


def environment(root):
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") != list(APPROVED_GPUS):
        raise ValueError("Expected the original dispatcher's four GPU 4-7 UUIDs in order")
    overlay = engine_overlay(root)
    for child in ("home", "cache", "tmp", "libero-config"):
        (root / child).mkdir(exist_ok=True)
    shutil.copyfile(LIBERO_CONFIG, root / "libero-config/config.yaml")
    env = dict(os.environ)
    env.update(PYTHONPATH=os.pathsep.join([str(overlay), str(REPO), str(ENGINE)]),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               ACCERL_ENV_RENDER_BACKEND="egl", ACCERL_EVAL_RENDER_BACKEND="egl",
               ACCERL_EXPERIMENT_ROOT=str(root), ACCERL_REPO_ROOT=str(REPO),
               LIBERO_CONFIG_PATH=str(root / "libero-config"), HOME=str(root / "home"),
               TMPDIR=str(root / "tmp"), HF_HOME=str(root / "cache/hf"), XDG_CACHE_HOME=str(root / "cache"),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


def paired_result(initial, teacher, final):
    def index(panel):
        rows = panel["rows"]
        cases = {row["initial_state_id"]: row for row in rows}
        if (panel.get("complete") is not True or len(rows) != 50 or set(cases) != set(range(50))
                or any(not isinstance(r["success"], bool) for r in rows)):
            raise ValueError("Incomplete Spatial Task 0 panel")
        return cases

    a, b, c = map(index, (initial, teacher, final))
    for i in a:
        for key in ("initial_state_hash", "env_seed", "action_seed"):
            v = a[i].get(key)
            if v is None or v != b[i].get(key) or v != c[i].get(key) or not a[i]["initial_state_hash"]:
                raise ValueError("Initial states or seeds differed between frozen panels")
    return dict(episodes=50, student_initial_successes=sum(r["success"] for r in a.values()),
                teacher_successes=sum(r["success"] for r in b.values()), student_final_successes=sum(r["success"] for r in c.values()),
                gained=sum(not a[i]["success"] and c[i]["success"] for i in a),
                lost=sum(a[i]["success"] and not c[i]["success"] for i in a))


def verify_vision_reuse(training, parameters):
    ranks = len(APPROVED_GPUS)
    expected_chunks = ranks * parameters["chunks_per_rank"] * parameters["updates"]
    audits = training.get("vision_replay_audit", [])
    if (training.get("reuse_student_vision") is not True or training.get("world_size") != ranks
            or training.get("student_vision_reused_training_chunks") != expected_chunks
            or training.get("student_vision_cache_bytes_per_chunk", 0) <= 0
            or len(audits) != ranks or {a.get("rank") for a in audits} != set(range(ranks))
            or any(a.get("max_abs_logit_diff") != 0 for a in audits)):
        raise ValueError("Student vision reuse counts or rollout-logit equivalence checks failed")
    if parameters.get("reuse_teacher_vision") and (
        training.get("reuse_teacher_vision") is not True
        or training.get("teacher_vision_reused_training_chunks") != expected_chunks
        or any(a.get("teacher_max_abs_logit_diff") != 0 for a in audits)
    ):
        raise ValueError("Teacher vision reuse counts or rollout-logit equivalence checks failed")


def phase_run(root, phase, args, env, deadline):
    timeout = deadline - time.time()
    if timeout <= 0:
        raise TimeoutError(f"No leased time left for {phase}")
    cmd = [sys.executable, "-Bu", "-m", "torch.distributed.run", "--standalone",
           "--nnodes=1", "--nproc-per-node=4", *map(str, args), "--deadline-unix", str(deadline)]
    with (root / (phase + ".log")).open("x") as log:
        proc = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=timeout)
        except BaseException:
            # Elastic forwards TERM to all four rank processes.
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        if rc:
            raise subprocess.CalledProcessError(rc, cmd)


def run(root, parameters):
    record = json.loads((root / "experiment.json").read_bytes())
    if record["parameters"] != parameters or record["output"] != str(root):
        raise ValueError("Requested operation differs from admitted experiment")
    revision(REPO, record["git_commit"])
    started = time.time()
    deadline = started + TIMEOUT_SECONDS - 45
    result = dict(git_commit=record["git_commit"], started_unix=started, status="running", phase_seconds={})
    state_file = root / "worker_result.json"

    def invoke(name, args, until=deadline):
        result["phase"] = name
        atomic_json(state_file, result)
        before = time.monotonic()
        phase_run(root, name, args, env, until)
        result["phase_seconds"][name] = time.monotonic() - before

    def evaluate(name, weights, expected_sha):
        artifact = root / (name + ".json")
        invoke(name, [ENGINE / "task0_distill_eval.py", "--weights", weights, "--output", artifact,
                      "--seed", EVAL_SEED])
        panel = json.loads(artifact.read_bytes())
        if panel.get("weights_sha256") != expected_sha or panel.get("seed") != EVAL_SEED:
            raise ValueError(f"Unexpected frozen panel identity in {artifact}")
        return panel

    result["phase"] = "verify"
    atomic_json(state_file, result)
    try:
        env = environment(root)
        approved = record["admission"]["inputs"]
        for name in ("student", "teacher"):
            if file_sha(parameters[name], deadline) != approved[name]["sha256"]:
                raise ValueError(f"{name} checkpoint changed after CPU admission")
        initial = evaluate("student_p0", parameters["student"], approved["student"]["sha256"])
        teacher = evaluate("teacher", parameters["teacher"], approved["teacher"]["sha256"])
        train_root = root / "train"
        train_args = [ENGINE / "task0_distill.py", "--output", train_root, *parameter_args(parameters)]
        telemetry = GpuTelemetryRecorder(root / "gpu_telemetry.jsonl")
        telemetry.start()
        try:
            invoke("train", train_args, deadline - FINAL_EVAL_RESERVE)
        finally:
            atomic_json(root / "hardware_summary.json", telemetry.stop())
        training = json.loads((train_root / "training_result.json").read_bytes())
        if not 0 < training["updates_completed"] <= parameters["updates"]:
            raise ValueError("Missing optimizer updates")
        if parameters.get("freeze_student_vision") and (
            training["updates_completed"] != parameters["updates"]
            or training["frozen_vision_tensors"] != approved["student"]["frozen_vision_tensors"]
            or training["changed_frozen_vision_tensors"] != 0
        ):
            raise ValueError("Frozen vision ablation did not complete with the admitted student backbone")
        if parameters.get("reuse_student_vision"):
            verify_vision_reuse(training, parameters)
            result["student_vision_reused_training_chunks"] = training["student_vision_reused_training_chunks"]
            result["student_vision_cache_bytes_per_chunk"] = training["student_vision_cache_bytes_per_chunk"]
            if parameters.get("reuse_teacher_vision"):
                result["teacher_vision_reused_training_chunks"] = training["teacher_vision_reused_training_chunks"]
        trained = train_root / "latest_weights.pt"
        final = evaluate("student_final", trained, file_sha(trained, deadline))
        result.update(status="completed", phase="done", paired=paired_result(initial, teacher, final),
                      requested_updates=parameters["updates"], completed_updates=training["updates_completed"])
    except BaseException as error:
        result.update(status="failed", error=repr(error))
        raise
    finally:
        result["elapsed_seconds"] = round(time.time() - started, 3)
        atomic_json(state_file, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parse(parser)
    kwargs = vars(parser.parse_args())
    root, check_only = kwargs.pop("output"), kwargs.pop("check_only")
    parameters = options(**kwargs)
    if check_only:
        print(json.dumps(check_inputs(parameters)))
    else:
        run(root, parameters)
