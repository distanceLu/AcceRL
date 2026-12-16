"""Placement and host-side verification for the native Spatial systems comparisons."""
import json
from pathlib import Path
import subprocess
import time


SYSTEM_ARMS = (
    "scheduled",
    "mps",
    "colocated",
    "separated",
    "partial",
    "sync",
    "bidir",
    "partial_mps",
    "partial_bidir",
)
CLIENT_CAP = 90
ACTOR_CLIENT_CAP = 90
ROLLOUT_CLIENT_CAP = 100
MPS_ARMS = ("scheduled", "mps", "bidir", "partial_mps", "partial_bidir")
ASYM_MPS_ARMS = ("bidir", "partial_mps", "partial_bidir")
ROLLOUT_GATE_ARMS = ("scheduled", "bidir", "partial_bidir")
ACTOR_YIELD_ARMS = ("bidir", "partial_bidir")


def expected_client_cap(arm, role):
    if arm in ASYM_MPS_ARMS:
        return str(ACTOR_CLIENT_CAP if role == "actor" else ROLLOUT_CLIENT_CAP)
    if arm in ("scheduled", "mps"):
        return str(CLIENT_CAP)
    return None


def system_shape(arm):
    if arm is not None and arm not in SYSTEM_ARMS:
        raise ValueError(f"Unknown RLinf system arm {arm}")
    ranks = 2 if arm == "separated" else 4
    return dict(actor=ranks, env=ranks, rollout=ranks)


def system_hydra_overrides(arm):
    system_shape(arm)
    if arm == "separated":
        return ["~cluster.component_placement", "+cluster.component_placement={actor:0-1,rollout:2-3,env:2-3}"]
    return []


def verify_role_receipts(directory, arm, uuids):
    expected = system_shape(arm)
    rows = []
    for role in ("actor", "rollout"):
        by_rank = [json.loads(p.read_bytes()) for p in sorted(directory.glob(f"system-{role}-*.json"))]
        if sorted(r["rank"] for r in by_rank) != list(range(expected[role])):
            raise ValueError(f"Missing {role} CUDA role receipts: {by_rank}")
        offset = 2 if role == "rollout" and arm == "separated" else 0
        for row in by_rank:
            uuid = uuids[row["rank"] + offset].lower().removeprefix("gpu-")
            if (row["uuid"].lower().removeprefix("gpu-") != uuid or row["role"] != role
                    or row["arm"] != arm or row["sm_count"] <= 0):
                raise ValueError(f"Unexpected RLinf role placement: {row}")
            expected_cap = expected_client_cap(arm, role)
            if row["client_cap"] != expected_cap:
                raise ValueError(f"CUDA client cap differs: {row}")
        rows.extend(by_rank)
    return rows


def run_system_training(root, arm, cmd, env):
    """Run only the training sandbox; the separate frozen evaluator keeps its original protocol."""
    from weaver_run.reference_site import rlinf_spatial_short as short

    if arm is None:
        subprocess.run(cmd, env=env, check=True)
        return
    system_shape(arm)
    root = Path(root)
    directory = root / "rollout_counters"
    env = dict(env, ACCERL_SYSTEM_ARM=arm)
    uses_mps = arm in MPS_ARMS
    if uses_mps:
        auth = short.mps_agent.mps_authorization(short.MPS_AUTH)
        server = auth["server"]["pid"]
        retries = []
        if (float(short.control(f"get_active_thread_percentage {server}", auth, retries)) != 100
                or float(short.control("get_default_active_thread_percentage", auth, retries)) != 100):
            raise ValueError("Host MPS server is not at its authorized 100% cap")
        ipc = short.probe_ipc(root, auth, retries)
        private, _ = short.sandbox(root, gpu=True)
        shared, shared_env = short.sandbox(root, gpu=True, ipc=ipc)
        if list(cmd[:len(private)]) != private:
            raise ValueError("Unexpected training sandbox prefix")
        cmd = [*shared, *cmd[len(private):]]
        env["ACCERL_MPS_LAUNCH_ROOT"] = str(root)
        if arm in ASYM_MPS_ARMS:
            env.update(
                CUDA_MPS_PIPE_DIRECTORY=shared_env["CUDA_MPS_PIPE_DIRECTORY"],
                CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(ROLLOUT_CLIENT_CAP),
                ACCERL_ACTOR_MPS_PERCENT=str(ACTOR_CLIENT_CAP),
                ACCERL_ROLLOUT_MPS_PERCENT=str(ROLLOUT_CLIENT_CAP),
            )
        else:
            env.update(
                CUDA_MPS_PIPE_DIRECTORY=shared_env["CUDA_MPS_PIPE_DIRECTORY"],
                CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(CLIENT_CAP),
            )

    verified = False
    proof_deadline = None
    with subprocess.Popen(cmd, env=env) as proc:
        try:
            while uses_mps and proc.poll() is None:
                proof = {}
                owned, devices = short.candidate_clients(root, server, auth=auth, retries=retries, proof=proof)
                pids = lambda role: {json.loads(p.read_bytes())["pid"] for p in directory.glob(f"system-{role}-*.json")}
                actors, rollouts = pids("actor"), pids("rollout")
                coverage = short.role_coverage(devices, actors, rollouts)
                if coverage["complete"]:
                    launch_cap = ROLLOUT_CLIENT_CAP if arm in ASYM_MPS_ARMS else CLIENT_CAP
                    short.record_workers(root, "mps_active_workers.json", coverage, owned, ipc, server,
                                         launch_cap, proof=proof)
                    verified = True
                    break
                if len(actors) == len(rollouts) == 4:
                    # Context registration predates the model forward that emits the receipt.
                    # Allow a few host control snapshots for slow daemon introspection.
                    if proof_deadline is None:
                        proof_deadline = time.monotonic() + 45
                    elif time.monotonic() > proof_deadline:
                        raise RuntimeError("Four actor and rollout registrations were not observed on host MPS")
                time.sleep(2)
            if proc.wait() != 0:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise
    if uses_mps and (not verified or short.mps_agent.mps_authorization(short.MPS_AUTH) != auth):
        raise RuntimeError("Missing or changed host MPS identity")
    rows = verify_role_receipts(directory, arm, short.sp.GPU_UUIDS)
    receipt = dict(arm=arm, shape=system_shape(arm), gpu_roles=rows, mps_verified=verified)
    if uses_mps:
        receipt["mps_control_retries"] = retries
    if arm in ROLLOUT_GATE_ARMS:
        decisions = [json.loads(line) for p in directory.glob("gate-rollout-*.jsonl") for line in p.read_text().splitlines()]
        if {r["rank"] for r in decisions} != set(range(4)):
            raise RuntimeError("Missing scheduler receipts from one or more rollout workers")
        receipt.update(decisions=len(decisions), gated_seconds=sum(r["wait_seconds"] for r in decisions),
                       engaged=any(r["wait_seconds"] > 0 for r in decisions))
    if arm in ACTOR_YIELD_ARMS:
        yield_rows = [json.loads(line) for p in directory.glob("gate-actor-yield-*.jsonl") for line in p.read_text().splitlines()]
        if {r["rank"] for r in yield_rows} != set(range(4)):
            raise RuntimeError("Missing bidirectional actor-yield receipts from one or more actor workers")
        receipt.update(
            actor_yield_steps=len(yield_rows),
            actor_yield_events=sum(int(r.get("yield_events", 0)) for r in yield_rows),
            actor_yield_seconds=sum(float(r.get("yield_total_s", 0.0)) for r in yield_rows),
            actor_yield_engaged=any(int(r.get("yield_events", 0)) > 0 for r in yield_rows),
        )
    short.sp.base_run.write_result(root / "system_resources.json", receipt)
