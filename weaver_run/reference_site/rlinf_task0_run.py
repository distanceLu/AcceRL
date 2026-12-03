"""Run the upstream RLinf async PPO Task 0 control under the site's four-card lease."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import shutil
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from weaver_run.reference_site.legacy_baseline import GPUS as GPU_UUIDS

RLINF_COMMIT = "28dea4ba95a40111eb9e2c227d86fb63d329d083"
BASE = Path("/mnt/data/lcx1/dong/rlinf-baseline-28dea4b")
SOURCE = BASE / "source"
VENV = BASE / "venv"
ACTOR = BASE / "spatial_task0_actor"
SNAPSHOT_SHA = "1050accec71095b3d4a59c9f6973236d0f51426a86ab7799a11ad594f213204e"
CONFIG = Path(__file__).resolve().parent / "rlinf_config"
NAME = "spatial_task0_async_colocated"
LEASED_PCI = ('0001:09:00.0', '0001:7f:00.0', '0001:a3:00.0', '0001:c7:00.0')


def check_card_order(inventory):
    rows = [line.split(", ", 1) for line in inventory.strip().splitlines()]
    if rows != [[str(i), uuid] for i, uuid in enumerate(GPU_UUIDS)]:
        raise ValueError(f"RLinf local ordinals do not map to the leased GPUs: {rows}")


def leased_drm_nodes(pci_by_node=None):
    if pci_by_node is None:
        pci_by_node = {node.name: (node / 'device').resolve().name.lower()
                       for node in Path('/sys/class/drm').iterdir()}
    devices = []
    for pci in LEASED_PCI:
        for kind in ('card', 'renderD'):
            names = [name for name, address in pci_by_node.items()
                     if address == pci and re.fullmatch(kind + r'\d+', name)]
            if len(names) != 1:
                raise ValueError(f'Expected one {kind} DRM node for {pci}, found {names}')
            devices.append('/dev/dri/' + names[0])
    return devices


def namespace_argv(output, *, enable_gpu):
    args = ["bwrap", "--die-with-parent", "--unshare-net", "--unshare-uts", "--hostname", "localhost", "--unshare-pid",
            "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm",
            "--bind", str(output), str(output), "--bind", str(output / "tmp"), "/tmp",
            "--chdir", str(output)]
    if enable_gpu:
        args.extend(['--dir', '/dev/dri'])
        for node in leased_drm_nodes():
            args.extend(['--dev-bind', node, node])
        devices = [f"nvidia{i}" for i in range(4, 8)]
        devices += ["nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset",
                    "nvidia-caps", "nvidia-nvlink", "nvidia-nvswitchctl"]
        devices.extend(p.name for p in sorted(Path("/dev").glob("nvidia-nvswitch[0-9]*")))
        for name in devices:
            device = Path("/dev") / name
            if device.exists():
                args.extend(["--dev-bind", device.as_posix(), device.as_posix()])
    return args


def environment(root, gpu):
    return {
        "PATH": f"{VENV}/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(root / "home"), "TMPDIR": "/tmp", "RAY_TMPDIR": "/tmp",
        "HF_HOME": str(root / "cache/hf"), "HF_HUB_OFFLINE": "1",
        "XDG_CACHE_HOME": str(root / "cache"), "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES": str(16 * 1024**3),
        "LD_LIBRARY_PATH": "/mnt/data/lcx1/yiqinworkspace/envs/rlinf_env/lib:/usr/local/cuda/lib64",
        "PYTHONPATH": str(SOURCE), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3" if gpu else "", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NCCL_SOCKET_IFNAME": "lo", "GLOO_SOCKET_IFNAME": "lo",
        "LANG": "C.UTF-8", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
        "ROBOT_PLATFORM": "LIBERO", "LIBERO_TYPE": "standard",
        "LIBERO_CONFIG_PATH": str(root / "libero-config"),
        **{k: v for k, v in os.environ.items() if k in
           ("EXPERIMENT_QUEUE_JOB_ID", "EXPERIMENT_QUEUE_MANUAL", "EXPERIMENT_QUEUE_TIMEOUT_SECONDS")},
        "EMBODIED_PATH": str(SOURCE / "examples/embodiment"),
        "RLINF_SPATIAL_MODEL_DIR": str(ACTOR / "model"),
        "RLINF_SPATIAL_LORA_DIR": str(ACTOR / "lora"), "RLINF_SPATIAL_OUTPUT_DIR": str(root)
    }


def write_result(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def verify_private_ray_address(address):
    ip = ipaddress.ip_address(address)
    if not ip.is_loopback:
        raise ValueError(f"Ray selected {address} outside the private loopback interface")
    family = socket.AF_INET if ip.version == 4 else socket.AF_INET6
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((address, 0))


def cpu_admission():
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from ray._private.services import get_node_ip_address
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.benchmark import get_benchmark_dict
    from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOEmbodiedFSDPActor
    from rlinf.workers.rollout.hf.async_huggingface_worker import AsyncMultiStepRolloutWorker

    ray_address = get_node_ip_address()
    verify_private_ray_address(ray_address)
    rev = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"], text=True)
    if rev != RLINF_COMMIT or dirty:
        raise ValueError(f"Upstream RLinf checkout differs from {RLINF_COMMIT}")
    with initialize_config_dir(version_base="1.1", config_dir=str(CONFIG)):
        cfg = compose(config_name=NAME)
        OmegaConf.resolve(cfg)
    parity = json.loads((ACTOR / "tensor_parity.json").read_bytes())
    if (parity["snapshot_sha256"] != SNAPSHOT_SHA or parity["policy_step"] != 0
            or parity["validated_backbone_tensors"] != 982 or parity["validated_lora_tensors"] != 878
            or cfg.actor.model.lora_path != parity["lora_dir"] or cfg.actor.model.model_path != parity["model_dir"]
            or not (ACTOR / "lora/adapter_model.safetensors").is_file()):
        raise ValueError("Exported actor and historical Task 0 initial snapshot disagree")
    if (list(cfg.env.train.task_id_filter) != [0] or list(cfg.env.eval.task_id_filter) != [0]
            or dict(cfg.cluster.component_placement) != {"env,rollout,actor": "0-3"}
            or cfg.actor.enable_offload or cfg.rollout.enable_offload or cfg.env.enable_offload
            or not cfg.actor.fsdp_config.get("save_full_model_weights", True)
            or cfg.runner.max_steps != 112 or cfg.runner.save_interval != 112
            or torch.cuda.is_initialized()):
        raise ValueError("CPU admission found an inconsistent async Task 0 configuration")
    suite = get_benchmark_dict()["libero_spatial"]()
    if len(suite.get_task_init_states(0)) != 50:
        raise ValueError("Unexpected Spatial Task 0 initial-state pool")
    return {"valid": True, "rlinf_git_commit": rev, "cuda_initialized": False, "ray_node_address": ray_address,
            "snapshot_sha256": SNAPSHOT_SHA, "task": suite.get_task(0).name,
            "max_updates": cfg.runner.max_steps, "num_envs": cfg.env.train.total_num_envs,
            "physical_gpu_uuids": list(GPU_UUIDS), "placement": dict(cfg.cluster.component_placement)}


def final_checkpoint(root):
    return root / NAME / "checkpoints/global_step_112/actor/model_state_dict/full_weights.pt"


def evaluate_checkpoint(root, step):
    checkpoint = final_checkpoint(root)
    if step and (not checkpoint.is_file() or not checkpoint.stat().st_size):
        raise FileNotFoundError(checkpoint)
    evaluator = Path(__file__).with_name("rlinf_task0_native_eval.py")
    def evaluate(mode, gpu_uuid):
        output = root / f"frozen_p{step}_{mode}.json"
        command = [str(VENV / "bin/python"), "-Bu", str(evaluator),
                   "--weaver-root", str(REPO), "--config-dir", str(CONFIG),
                   "--modes", mode, "--policy-step", str(step), "--output", str(output)]
        if step:
            command.extend(["--weights", str(checkpoint)])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid,
                   ACCERL_EXPERIMENT_ROOT=str(root), ACCERL_EVAL_RENDER_BACKEND="egl")
        subprocess.run(command, env=env, check=True)
        result = json.loads(output.read_bytes())
        metrics = result["by_mode"][mode]
        if not result["complete"] or metrics["episodes"] != 50:
            raise ValueError(f"Incomplete P{step} {mode} freeze evaluation")
        return metrics
    modes = ("greedy", "stochastic")
    with ThreadPoolExecutor(max_workers=len(modes)) as executor:
        return dict(zip(modes, executor.map(evaluate, modes, GPU_UUIDS[:len(modes)])))


def inner(root, phase):
    if phase == "check":
        print(json.dumps(cpu_admission()))
        return
    import torch
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                         "--format=csv,noheader"], text=True)
    check_card_order(inventory)
    if torch.cuda.device_count() != len(GPU_UUIDS):
        raise ValueError("CUDA does not see the four reserved devices")
    torch_uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in range(4)]
    if [x.lower().removeprefix("gpu-") for x in torch_uuids] != [
            x.lower().removeprefix("gpu-") for x in GPU_UUIDS]:
        raise ValueError(f"CUDA and NVML disagree on leased device order: {torch_uuids}")
    write_result(root / "gpu_binding.json", {"inventory": inventory.splitlines(), "cuda_uuids": torch_uuids})
    if phase in ("eval-p0", "eval-final"):
        step = 0 if phase == "eval-p0" else 112
        metrics = evaluate_checkpoint(root, step)
        write_result(root / f"frozen_p{step}_summary.json", metrics)
        return
    command = [str(VENV / "bin/python"), "-Bu", str(SOURCE / "examples/embodiment/train_async.py"),
               "--config-path", str(CONFIG), "--config-name", NAME]
    subprocess.run(command, check=True)
    checkpoint = final_checkpoint(root)
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError(f"Missing final full actor checkpoint: {checkpoint}")
    write_result(root / "training_complete.json", {"global_step": 112, "full_weights": str(checkpoint)})


def invoke(root, phase):
    for name in ("tmp", "home", "cache", "libero-config"):
        (root / name).mkdir(exist_ok=True)
    shutil.copyfile(BASE / "libero-config/config.yaml", root / "libero-config/config.yaml")
    gpu = phase != "check"
    cmd = [*namespace_argv(root, enable_gpu=gpu), str(VENV / "bin/python"), "-Bu",
           str(Path(__file__).resolve()), "--output", str(root), "--inside", phase]
    subprocess.run(cmd, env=environment(root, gpu), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--inside", choices=("check", "eval-p0", "train", "eval-final"))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.inside:
        inner(root, args.inside)
    elif args.check_only:
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".rlinf-check-") as scratch:
            invoke(Path(scratch), "check")
    else:
        # The dispatcher sets UUIDs on the host. Integer IDs become valid only inside bwrap.
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") != list(GPU_UUIDS):
            raise ValueError("Run through the original GPU 4–7 dispatcher")
        start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        timings = {}
        try:
            for phase in ("check", "eval-p0", "train", "eval-final"):
                began = time.monotonic()
                write_result(root / "worker_result.json", {"started": start, "state": "running", "phase": phase,
                                                           "elapsed_seconds_by_phase": timings})
                invoke(root, phase)
                timings[phase] = time.monotonic() - began
        except BaseException as err:
            write_result(root / "worker_result.json", {"started": start, "state": "failed", "phase": phase,
                                                       "elapsed_seconds_by_phase": timings, "error": str(err)})
            raise
        write_result(root / "worker_result.json", {"started": start, "state": "completed",
                                                   "elapsed_seconds_by_phase": timings})


if __name__ == "__main__":
    main()
