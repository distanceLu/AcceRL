"""Short, training-only benchmarks of the pinned native RLinf Spatial runners."""
import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weaver_run.reference_site import rlinf_spatial10_run as sp
from weaver_run.reference_site.dispatcher import agent as mps_agent
from weaver_run.reference_site.rlinf_counters.counts import counts_at_checkpoints, events_from_directory

WARMUP = 10
SLOTS = 16 * 224
MPS_AUTH = mps_agent.ROOT / "source_v4_postreboot/mps_authorization.json"


def make_spec(mode, micro, pipeline, mps, steps):
    arm = sp.reference_arm(mode)
    if micro not in (16, 28, 56) or pipeline not in (1, 2) or mps not in ("off", "on"):
        raise ValueError("Unsupported microbatch, pipeline or MPS setting")
    if steps < WARMUP + 3:
        raise ValueError("Three actor updates after the ten critic warmup updates are required")
    arm["micro_batch_size"] = micro
    overrides = sp.arm_hydra_overrides(arm, max_steps=steps, save_interval=-1,
                                       critic_warmup_steps=WARMUP, lr=2e-5)
    overrides.append(f"rollout.pipeline_stage_num={pipeline}")
    if mode.startswith("async"):
        overrides.append(f"+algorithm.rollout_store_size_per_rank={pipeline}")
    return dict(mode=mode, entry=arm["entry"], micro=micro, pipeline=pipeline, mps=mps,
                steps=steps, warmup_steps=WARMUP, slots_per_update=SLOTS, overrides=overrides)


def cpu_admit(spec):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rlinf.data.schema.embodied_trajectory import RolloutGeometry
    from rlinf.envs.layout import EnvLayout

    common = sp.cpu_admission(spec["mode"], lr=2e-5)
    with initialize_config_dir(version_base="1.1", config_dir=str(sp.CONFIG)):
        cfg = compose(config_name=sp.PUBLIC_CONFIG_NAME, overrides=spec["overrides"])
        OmegaConf.resolve(cfg)
    stage = int(cfg.rollout.pipeline_stage_num)
    geometry = RolloutGeometry(EnvLayout(cfg.env.train, 4, "env.train"), stage,
                               int(cfg.actor.model.num_action_chunks), 4)
    envs_per_stage = int(cfg.env.train.total_num_envs) // (4 * stage)
    rows_per_shard = geometry.chunk_count(0) * envs_per_stage // geometry.shards_per_source(0)
    shards = geometry.shards_per_actor()
    rows = rows_per_shard * shards
    if (rows != cfg.actor.global_batch_size // 4 or rows % cfg.actor.micro_batch_size or
            (spec["mode"].startswith("async") and cfg.algorithm.rollout_store_size_per_rank != shards) or
            cfg.runner.max_steps != spec["steps"] or cfg.runner.val_check_interval != -1 or
            cfg.runner.save_interval != -1 or torch.cuda.is_initialized()):
        raise ValueError("Unexpected training geometry or disabled-checkpoint schedule")
    return dict(ok=True, valid=True, spec=spec, rows_per_rank=rows, rows_per_shard=rows_per_shard,
                shards_per_actor=shards, cuda_initialized=False, rlinf_git_commit=common["rlinf_git_commit"])


def steady_counts(directory, steps):
    events = list(events_from_directory(directory))
    cuts = []
    for update in (WARMUP, steps):
        rows = [e for e in events if e["event"] == "trained" and e["rank_update"] == update]
        if sorted(e["rank"] for e in rows) != list(range(4)):
            raise ValueError(f"Missing four-rank completion of update {update}")
        cuts.append((update, max(e["time_ns"] for e in rows)))
    seconds = (cuts[1][1] - cuts[0][1]) / 1e9
    if seconds <= 0:
        raise ValueError("Non-monotonic learner update timestamps")
    start, end = counts_at_checkpoints(directory, cuts)
    delta = {k: end[k] - v for k, v in start.items()}
    if delta["generated_valid_actions"] <= 0 or delta["unique_consumed_valid_actions"] <= 0:
        raise ValueError("No new useful environment or training data after warmup")
    return dict(steady_window_seconds=seconds, steady_step_seconds=seconds / (steps - WARMUP),
                steady_nominal_env_steps_per_sec=SLOTS * (steps-WARMUP) / seconds,
                steady_generated_valid_actions_per_sec=delta["generated_valid_actions"] / seconds,
                steady_unique_consumed_valid_actions_per_sec=delta["unique_consumed_valid_actions"] / seconds,
                counts_start=start, counts_end=end, steady_counts=delta, update_markers_ns=cuts,
                trained_versions_by_update={str(i): sorted({e["version"] for e in events
                    if e["event"] == "trained" and e["rank_update"] == i}) for i in range(WARMUP, steps + 1)})


def tb_metrics(root, spec):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(root / "tensorboard"), size_guidance={"scalars": 0})
    ea.Reload()
    offset = 1 if spec["mode"] == "sync224full" else 0
    tags = ea.Tags().get("scalars", [])
    output = {}
    for tag in tags:
        if tag not in ("time/step", "time/actor_training", "time/rollout/serve_step",
                       "time/sync_weights", "time/update_rollout_weights", "time/generate_rollouts",
                       "train/actor/grad_norm", "env/success_once", "env/episode_len") and not (
                "data_staleness" in tag or "discarded_unused_trajs" in tag):
            continue
        values = [float(e.value) for e in ea.Scalars(tag) if WARMUP < e.step + offset <= spec["steps"]]
        if values:
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Nonfinite benchmark metric: {tag}")
            output[tag] = {"mean": statistics.mean(values), "count": len(values)}
    expected = spec["steps"] - WARMUP
    for tag in ("time/step", "train/actor/grad_norm"):
        if output.get(tag, {}).get("count") != expected:
            raise ValueError(f"Missing {tag} during expected actor updates")
    return output


def role_coverage(records, actors, rollouts):
    devices = {}
    for idx, uuid in enumerate(sp.GPU_UUIDS, 4):
        devices[str(idx)] = {
            label: sorted({host for host, ns, device in records if device == uuid and ns in workers})
            for label, workers in (("actor", actors), ("rollout", rollouts))}
    complete = all(len(v["actor"]) == len(v["rollout"]) == 1 and v["actor"] != v["rollout"]
                   for v in devices.values())
    return {"complete": complete and len({p for v in devices.values() for ps in v.values() for p in ps}) == 8,
            "by_gpu_host_pids": devices}


def control(command, auth, retries):
    """Retry a transient control socket send, keeping the authorized daemon identity fixed."""
    for attempt, delay in enumerate((0, .5, 1.5, 3), 1):
        if delay:
            time.sleep(delay)
            if mps_agent.mps_authorization(MPS_AUTH) != auth:
                raise ValueError("MPS identity changed between control attempts")
        try:
            return mps_agent.query(["nvidia-cuda-mps-control"], command + "\n")
        except RuntimeError as exc:
            if str(exc).strip() != "Cannot send command to MPS control daemon process":
                raise
            retries.append(dict(command=command, attempt=attempt, time_ns=time.time_ns(), error=str(exc)))
            if mps_agent.mps_authorization(MPS_AUTH) != auth:
                raise ValueError("MPS identity changed during a transient query failure") from exc
            if attempt == 4:
                raise


def clients_by_device(snapshot, server, owned, gpu_uuids, roles=None):
    """Resolve each registered CUDA context against the four leased UUIDs."""
    records = set()
    for line in snapshot.splitlines():
        fields = line.split(maxsplit=5)
        if not fields or not fields[0].isdigit():
            continue
        pid = int(fields[0])
        if pid not in owned:
            continue
        if len(fields) < 5 or fields[2] != str(server):
            raise ValueError(f"MPS client {pid} has an unexpected server or malformed device row")
        prefix = fields[3].lower()
        matches = [uuid for uuid in gpu_uuids if uuid.lower().startswith(prefix)]
        if not prefix.startswith("gpu-") or len(matches) != 1:
            raise ValueError(f"MPS device {fields[3]} did not identify a unique leased GPU")
        records.add((pid, owned[pid], matches[0]))
        if roles is not None and len(fields) == 6:
            name = fields[5].split(".", 1)[0]
            if name in ("ray::EmbodiedFSDPActor", "ray::AsyncPPOEmbodiedFSDPActor"):
                roles["actor"].add(owned[pid])
            elif name in ("ray::MultiStepRolloutWorker", "ray::AsyncMultiStepRolloutWorker"):
                roles["rollout"].add(owned[pid])
    return records


_SNAPSHOT_DELAYS = (0, .1, .25, .5, 1, 2, 3)


def _registered(server, auth, retries):
    if auth["server"]["pid"] != server or mps_agent.mps_authorization(MPS_AUTH) != auth:
        raise ValueError("Authorized MPS identity changed while observing clients")
    ids = set(map(int, control(f"get_client_list {server}", auth, retries).split()))
    if any(pid <= 0 for pid in ids):
        raise ValueError("Invalid MPS client PID")
    return ids


def _birth(pid):
    identity = mps_agent.identity(pid)
    if not identity or identity["state"] in ("Z", "X"):
        raise ProcessLookupError(f"MPS client {pid} is exiting or unavailable")
    if identity["uid"] != os.getuid():
        raise ValueError(f"Unexpected UID for MPS client {pid}")
    return identity["birth_ticks"]


def _client_snapshot(root, server, probe, auth, retries):
    """Discard the entire snapshot on /proc races. Never retain unrelated environment data."""
    marker = (f"ACCERL_SHORT_PROBE={root}" if probe else
              f"ACCERL_ROLLOUT_COUNTER_DIR={root / 'rollout_counters'}").encode()
    launcher = f"ACCERL_MPS_LAUNCH_ROOT={root}".encode()
    live = _registered(server, auth, retries)
    owned, births, proof = {}, {}, {}
    roles = {"actor": set(), "rollout": set()}
    for pid in sorted(live):
        births[pid] = _birth(pid)
        proc = Path("/proc") / str(pid)
        entries = (proc / "environ").read_bytes().split(b"\0")
        if entries == [b""]:
            raise ProcessLookupError(f"MPS client {pid} returned an empty environment")
        if marker not in entries:
            # The inside launcher verifies GPU order before starting the role workers.
            if not probe and launcher in entries:
                continue
            raise ValueError(f"Unidentified MPS client {pid} on leased GPUs")
        nspid = next((line.split()[-1] for line in (proc / "status").read_text().splitlines()
                      if line.startswith("NSpid:")), None)
        if not nspid or not nspid.isdigit() or int(nspid) <= 0:
            raise ValueError(f"Missing PID namespace identity for MPS client {pid}")
        owned[pid] = int(nspid)
        proof[pid] = (os.readlink(proc / "ns/pid"), tuple(
            e for e in entries if e.startswith((b"CUDA_MPS_PIPE_DIRECTORY=", b"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="))))
    records = set()
    if owned and not probe:
        # NVML attributes peer memory mappings to multiple cards. The MPS server
        # reports the registered context's device in its own ps DEVICE column.
        snapshot = control(f"ps -p {server}", auth, retries)
        records = clients_by_device(snapshot, server, owned, sp.GPU_UUIDS, roles)
    if live and (_registered(server, auth, retries) != live or
                 any(_birth(pid) != birth for pid, birth in births.items())):
        raise ProcessLookupError("MPS client set or process identity changed during observation")
    return owned, records, roles, proof


def candidate_clients(root, server, *, probe=False, auth=None, retries=None, roles=None, proof=None):
    """Only publish role and worker data from a single stable registration snapshot."""
    if auth is None:
        auth = mps_agent.mps_authorization(MPS_AUTH)
    if retries is None:
        retries = []
    for attempt, delay in enumerate(_SNAPSHOT_DELAYS, 1):
        if delay:
            time.sleep(delay)
        try:
            owned, records, found, metadata = _client_snapshot(root, server, probe, auth, retries)
        except (PermissionError, FileNotFoundError, ProcessLookupError) as exc:
            retries.append(dict(command="client_snapshot", attempt=attempt, time_ns=time.time_ns(),
                                error=type(exc).__name__))
            if attempt == len(_SNAPSHOT_DELAYS):
                raise RuntimeError(f"Cannot verify MPS clients after {attempt} snapshots: {exc}") from exc
            continue
        if roles is not None:
            for name, pids in found.items():
                roles[name].update(pids)
        if proof is not None:
            proof.clear()
            proof.update(metadata)
        return owned, records


def _await_probe_exit(owned, auth, retries):
    """The sandbox has exited, but the server can still report its old client PID."""
    for delay in _SNAPSHOT_DELAYS:
        if delay:
            time.sleep(delay)
        live = _registered(auth["server"]["pid"], auth, retries)
        if live - owned.keys():
            raise ValueError("Unexpected MPS client during probe release")
        if not live:
            return
    raise RuntimeError("MPS probe still registered after sandbox exit")


def sandbox(root, *, gpu, ipc="private"):
    argv = sp.base_run.namespace_argv(root, enable_gpu=gpu)
    env = sp.environment_for(root, gpu)
    if ipc != "private":
        if ipc == "shared-shm":
            index = argv.index("--tmpfs")
            if argv[index+1] != "/dev/shm":
                raise ValueError("Unexpected shared-memory mount layout")
            argv[index:index+2] = ["--bind", "/dev/shm", "/dev/shm"]
        elif ipc == "pipe-only":
            argv += ["--dir", str(Path(mps_agent.PIPE).parent), "--bind", mps_agent.PIPE, mps_agent.PIPE]
        else:
            raise ValueError(ipc)
        env.update(CUDA_MPS_PIPE_DIRECTORY=mps_agent.PIPE, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="100")
    return argv, env


def prepare(root):
    for name in ("tmp", "home", "cache", "libero-config"):
        (root / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sp.BASE / "libero-config/config.yaml", root / "libero-config/config.yaml")


def probe_ipc(root, auth, retries):
    """Choose the least shared mount that actually serves this CUDA context."""
    code = ("import torch,time; x=torch.ones(1,device='cuda:0'); torch.cuda.synchronize(); "
            "print('MPS context probe ready',flush=True); time.sleep(4)")
    for ipc in ("pipe-only", "shared-shm"):
        ns, env = sandbox(root, gpu=True, ipc=ipc)
        env["ACCERL_SHORT_PROBE"] = str(root)
        owned = {}
        with subprocess.Popen([*ns, str(sp.VENV / "bin/python"), "-Bu", "-c", code], env=env) as child:
            deadline = time.monotonic() + 18
            try:
                while child.poll() is None and time.monotonic() < deadline:
                    owned, _ = candidate_clients(root, auth["server"]["pid"], probe=True, auth=auth, retries=retries)
                    if owned:
                        break
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    child.terminate()
        if owned:
            _await_probe_exit(owned, auth, retries)
            return ipc
    raise RuntimeError("GPU 4 context did not attach to the authorized MPS server in either mount configuration")


def worker_pids(directory):
    rollouts = set()
    for path in directory.glob("policy_images_*.json"):
        raw = path.read_text()
        if not raw.rstrip().endswith("}"):
            continue  # The first observation may still be writing this receipt.
        data = json.loads(raw)
        if data.get("transform") != "weaver_resize_jpeg_crop_0.9" or data.get("tensorflow_device") != "CPU":
            raise ValueError(f"Image receipt mismatch: {path.name}")
        rollouts.add(int(data["pid"]))
    actors = set()
    for path in directory.glob("worker-*.jsonl"):
        with path.open() as file:
            first = file.readline()
        if first.endswith("\n") and json.loads(first)["event"] == "trained":
            actors.add(int(path.stem.split("-")[-1]))
    return actors, rollouts


def worker_mps_settings(entries, expected_cap=100):
    valid_cap = f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={expected_cap}".encode() in entries
    valid_pipe = b"CUDA_MPS_PIPE_DIRECTORY=" + mps_agent.PIPE.encode() in entries
    if not valid_cap or not valid_pipe:
        raise ValueError("Unexpected worker MPS cap or pipe")
    return dict(client_cap_pct=expected_cap, authorized_pipe_matches=True)


def record_workers(root, filename, coverage, owned, ipc, server, expected_cap=100, *, proof):
    """Persist the first complete simultaneous registration, retaining only the two MPS settings."""
    rows = []
    for gpu, roles in coverage["by_gpu_host_pids"].items():
        for role, (pid,) in roles.items():
            namespace, entries = proof[pid]
            settings = worker_mps_settings(entries, expected_cap)
            rows.append(dict(gpu_index=int(gpu), role=role, host_pid=pid, namespace_pid=owned[pid],
                             pid_namespace=namespace, **settings))
    receipt = dict(time_ns=time.time_ns(), server=server, ipc=ipc, authorized_pipe=mps_agent.PIPE,
                   host_pid_namespace=os.readlink("/proc/self/ns/pid"), workers=rows, **coverage)
    sp.base_run.write_result(root / filename, receipt)
    return receipt


def train(root, spec):
    if os.getenv("CUDA_VISIBLE_DEVICES", "").split(",") != list(sp.GPU_UUIDS):
        raise ValueError("Training must run inside the four-card queue lease")
    if any((root / p).exists() for p in ("short_plan.json", "rollout_counters", "tensorboard", "short_result.json")):
        raise FileExistsError(f"Candidate output already used: {root}")
    prepare(root)
    sp.base_run.write_result(root / "short_plan.json", spec)
    retries = []
    result = dict(spec, ok=False, mps_control_retries=retries)
    telemetry = sp.GpuTelemetryRecorder(root / "gpu_telemetry.jsonl")
    try:
        auth = mps_agent.mps_authorization(MPS_AUTH)
        server = auth["server"]["pid"]
        if (float(control(f"get_active_thread_percentage {server}", auth, retries)) != 100
                or float(control("get_default_active_thread_percentage", auth, retries)) != 100):
            raise ValueError("Authorized MPS server cap changed")
        ipc = probe_ipc(root, auth, retries) if spec["mps"] == "on" else "private"
        ns, env = sandbox(root, gpu=True, ipc=ipc)
        if spec["mps"] == "on":
            env["ACCERL_MPS_LAUNCH_ROOT"] = str(root)
        command = [*ns, str(sp.VENV / "bin/python"), "-Bu", str(Path(sp.__file__).resolve()),
                   "--output", str(root), "--inside", "train-rlinf", "--mode", spec["mode"]]
        for override in spec["overrides"]:
            command.extend(["--hydra-override", override])
        telemetry.start()
        records, seen = set(), set()
        directory = root / "rollout_counters"
        mps_missed = 0
        registration = simultaneous = None
        with subprocess.Popen(command, env=env) as child:
            try:
                while child.poll() is None:
                    if simultaneous:
                        # Both the MPS registration and the native GPU work are now proven.
                        # Do not put continuous daemon traffic on the measured training window.
                        child.wait()
                        break
                    roles = {"actor": set(), "rollout": set()}
                    proof = {}
                    owned, devices = candidate_clients(root, server, auth=auth, retries=retries, roles=roles, proof=proof)
                    seen.update(owned)
                    records.update(devices)
                    if seen and spec["mps"] == "off":
                        raise RuntimeError("Off candidate attached an unexpected MPS client")
                    if spec["mps"] == "on":
                        named = role_coverage(devices, roles["actor"], roles["rollout"])
                        if named["complete"] and registration is None:
                            registration = record_workers(root, "mps_registered_workers.json", named, owned, ipc,
                                                          server, proof=proof)
                        actors, rollouts = worker_pids(directory)
                        current = role_coverage(devices, actors, rollouts)
                        if current["complete"] and simultaneous is None:
                            simultaneous = record_workers(root, "mps_active_workers.json", current, owned, ipc,
                                                          server, proof=proof)
                        result["mps_observation"] = dict(ipc=ipc, server=server,
                                                         registration=registration, simultaneous=simultaneous,
                                                         observed_client_pids=sorted(seen), **current)
                        if len(actors) == 4 and len(rollouts) == 4 and not current["complete"]:
                            mps_missed += 1
                            if mps_missed >= 3 and simultaneous is None:
                                raise RuntimeError("MPS attachment incomplete after training began")
                        else:
                            mps_missed = 0
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, command)
            finally:
                if child.poll() is None:
                    child.terminate()
        actors, rollouts = worker_pids(directory)
        coverage = role_coverage(records, actors, rollouts)
        result["mps_observation"] = dict(ipc=ipc, server=server, observed_client_pids=sorted(seen),
                                         registration=registration, simultaneous=simultaneous, **coverage)
        if len(actors) != 4 or len(rollouts) != 4:
            raise ValueError(f"Expected four training and four policy-image workers, found {actors}, {rollouts}")
        if spec["mps"] == "on" and not (coverage["complete"] and simultaneous):
            raise ValueError("MPS did not confirm an actor and rollout worker on each leased GPU")
        if mps_agent.mps_authorization(MPS_AUTH) != auth:
            raise ValueError("MPS identity changed during candidate")
        result.update(steady_counts(directory, spec["steps"]))
        # Read training metrics with the pinned RLinf tensorboard installation.
        cmd = [str(sp.VENV / "bin/python"), "-B", str(Path(__file__).resolve()),
               *spec_args(root, spec), "--inside", "metrics"]
        result["tb_metrics"] = json.loads(subprocess.check_output(cmd, env=sp.environment_for(root, False), text=True))
        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["gpu_telemetry"] = telemetry.stop()
        sp.base_run.write_result(root / "short_result.json", result)


def spec_args(root, spec):
    return ["--output", str(root), "--mode", spec["mode"], "--micro", str(spec["micro"]),
            "--pipeline", str(spec["pipeline"]), "--mps", spec["mps"], "--steps", str(spec["steps"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=sp.MODES)
    parser.add_argument("--micro", type=int, choices=(16, 28, 56), required=True)
    parser.add_argument("--pipeline", type=int, choices=(1, 2), default=1)
    parser.add_argument("--mps", choices=("off", "on"), default="off")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inside", choices=("check", "metrics"))
    args = parser.parse_args()
    root = args.output.resolve()
    spec = make_spec(args.mode, args.micro, args.pipeline, args.mps, args.steps)
    if args.inside == "check":
        print(json.dumps(cpu_admit(spec)))
    elif args.inside == "metrics":
        print(json.dumps(tb_metrics(root, spec)))
    elif args.check_only:
        with tempfile.TemporaryDirectory(prefix="rlinf-short-check-", dir=sp.BASE) as scratch:
            temp = Path(scratch)
            prepare(temp)
            ns, env = sandbox(temp, gpu=False)
            subprocess.run([*ns, str(sp.VENV / "bin/python"), "-Bu", str(Path(__file__).resolve()),
                            *spec_args(temp, spec), "--inside", "check"], env=env, check=True)
    else:
        train(root, spec)


if __name__ == "__main__":
    main()
