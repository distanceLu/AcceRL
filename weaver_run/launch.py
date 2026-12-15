"""Single-node entry for the archived original95 training recipe (Linux, four GPUs)."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = HERE / "engine"
RECIPE = HERE / "recipe"
from engine.libero_benchmark import (
    DEFAULT_BENCHMARK,
    SITE_LIBERO10_POLICY,
    SITE_LIBERO10_TRAJALL_POLICY,
    SITE_LIBERO_SPATIAL_TRAJ1_POLICY,
    SUPPORTED_BENCHMARKS,
    SUPPORTED_PRETRAINED_POLICIES,
    benchmark_spec,
    policy_asset_config,
    policy_recipe,
)
from engine.real_episode_sampling import REAL_BLOCK_SAMPLING, REAL_SAMPLING
from git_version import BRANCH, published
REFERENCE_SERVER = "h20-xyff52ab-0001"
SITE_ENTRY = Path("/mnt/data/lcx1/dong/WEAVER/run.sh")
NATIVE_DIR = Path("/mnt/data/lcx1/dong/envs/weaver-libero-20261022")
SITE_ASSETS = Path("/mnt/data/lcx1/dong/need_data/weaver_libero_offline_20261022/micro8_formal_v1/inference_bundle")
SITE_POLICY = Path("/mnt/data/lcx3/checkpoint/dsj/openvla-7b+libero_spatial_no_noops+b32+lr-0.0005+lora-r32+dropout-0.0--image_aug--parallel_dec--8_acts_chunk--discrete_acts--proprio_state--100000_chkpt")
SITE_ENCODERS = Path("/mnt/data/lcx1/dong/checkpoints/weaver_public_20261022/bundled_encoders")


def read(p):
    return json.loads(p.read_bytes())


def put(p, value):
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write((json.dumps(value,indent=2)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(p)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def settings():
    host=socket.gethostname()==REFERENCE_SERVER and not os.getenv("WEAVER_ASSETS")
    assets=Path(os.getenv("WEAVER_ASSETS",ROOT/"assets")).expanduser().absolute()
    defaults={"policy":SITE_POLICY if host else assets/"openvla",
              "policy_libero_spatial_traj1":SITE_LIBERO_SPATIAL_TRAJ1_POLICY if host else assets/"openvla_libero_spatial_traj1",
              "policy_libero_10":SITE_LIBERO10_POLICY if host else assets/"openvla_libero_10",
              "policy_libero_10_trajall":SITE_LIBERO10_TRAJALL_POLICY if host else assets/"openvla_libero_10_trajall",
              "distilled":SITE_POLICY.parent/"20251225_113851_distill_checkpoint_latest.pt" if host else assets/"policy_distilled.pt",
              "bundle":SITE_ASSETS if host else assets/"native3200",
              "image":SITE_ENCODERS/"image" if host else assets/"image_encoder",
              "task":SITE_ENCODERS/"task" if host else assets/"task_encoder",
              "native":NATIVE_DIR/"bin/python" if socket.gethostname()==REFERENCE_SERVER else ROOT/".venv-native/bin/python"}
    variables={"policy":"WEAVER_POLICY","policy_libero_spatial_traj1":"WEAVER_LIBERO_SPATIAL_TRAJ1_POLICY","policy_libero_10":"WEAVER_LIBERO10_POLICY","policy_libero_10_trajall":"WEAVER_LIBERO10_TRAJALL_POLICY","distilled":"WEAVER_DISTILLED","bundle":"WEAVER_BUNDLE",
               "image":"WEAVER_IMAGE_ENCODER","task":"WEAVER_TASK_ENCODER","native":"WEAVER_NATIVE_PYTHON"}
    # Keep the venv interpreter entry rather than resolving its symlink to the base Python.
    return {k:str(Path(os.getenv(variables[k],v)).expanduser().absolute()) for k,v in defaults.items()}


def gpu_inventory():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader,nounits"],text=True,timeout=15)
    return dict(line.strip().split(", ",1) for line in out.splitlines() if line.strip())


def allocated(check):
    inherited=os.getenv("CUDA_VISIBLE_DEVICES")
    ids=os.getenv("WEAVER_GPU_IDS") or inherited
    if not ids and check:
        ids="4,5,6,7" if socket.gethostname()==REFERENCE_SERVER else "0,1,2,3"
    require(ids,"Set CUDA_VISIBLE_DEVICES or WEAVER_GPU_IDS to the four allocated physical cards.")
    inventory=gpu_inventory()
    by_uuid={val:key for key,val in inventory.items()}
    chosen=[by_uuid.get(v.strip(),v.strip()) for v in ids.split(",")]
    require(len(chosen)==len(set(chosen))==4 and all(v in inventory for v in chosen),"Need four distinct available physical GPUs")
    if inherited is not None and not check:
        allowed={by_uuid.get(v.strip(),v.strip()) for v in inherited.split(",")}
        require(set(chosen)<=allowed,"Selected GPUs exceed CUDA_VISIBLE_DEVICES allocation")
    return chosen, [inventory[i] for i in chosen]


def mps_preflight(pipe, cards):
    require(pipe and Path(pipe).is_dir() and Path(pipe).is_absolute(),"Set CUDA_MPS_PIPE_DIRECTORY for your existing MPS service.")
    def control(cmd):
        return subprocess.check_output(["nvidia-cuda-mps-control"],input=cmd+"\n",text=True,timeout=12).strip()
    servers=control("get_server_list").split()
    require(len(servers)==1 and servers[0].isdigit(),"Expected one existing MPS server on this pipe")
    server=servers[0]
    require(Path("/proc",server).stat().st_uid==os.getuid(),"MPS server has a different owner")
    require(not control("get_client_list "+server),"MPS service already has clients")
    for cmd in ("get_default_active_thread_percentage","get_active_thread_percentage "+server):
        require(float(control(cmd))==100.0,"This profile requires a 100% MPS cap")
    out=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],text=True,timeout=15)
    for line in out.splitlines():
        gpu,pid=(v.strip() for v in line.split(","))
        require(gpu not in cards or pid==server,"An allocated GPU is already being used")
    usage=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"],text=True,timeout=15)
    for line in usage.splitlines():
        gpu,used,utilization=(v.strip() for v in line.split(","))
        if gpu in cards:
            require(int(used)<=1024 and int(utilization)==0,"Allocated GPU is busy: "+gpu)
    mask=next((x.partition(b"=")[2].decode() for x in (Path("/proc")/server/"environ").read_bytes().split(b"\0")
               if x.startswith(b"CUDA_VISIBLE_DEVICES=")),None)
    if mask is not None:
        inventory=gpu_inventory()
        allowed={inventory.get(i.strip(),i.strip()) for i in mask.split(",")}
        require(set(cards)<=allowed,"MPS server's GPU mask differs from the allocation")


def expand(data, values):
    if isinstance(data,dict):
        return {k:expand(v,values) for k,v in data.items()}
    if isinstance(data,list):
        return [expand(v,values) for v in data]
    if isinstance(data,str) and data.startswith("@"):
        if data.startswith("@inactive_"):
            return str(ROOT/"assets"/"unused_ctrl_backend"/data[1:])
        return values[data[1:]]
    return data


def mode_options(model_free=False, num_eval_workers=None):
    count = (0 if model_free else 3) if num_eval_workers is None else num_eval_workers
    require(type(count) is int and 0 <= count <= 4, 'Online Eval workers must be 0..4')
    return dict(model_free=bool(model_free), num_eval_workers=count)


def batch_autotune_options(model_free=False, num_eval_workers=None, batch_autotune=False):
    require(type(batch_autotune) is bool, 'batch autotune must be bool')
    count = mode_options(model_free, num_eval_workers)['num_eval_workers']
    require(not batch_autotune or (model_free and count == 0),
            'batch autotune requires --model-free and --num-eval-workers 0')
    return batch_autotune


FIXED_VALIDATION_DEFAULTS = dict(interval_env_steps=100000, patience=3,
                                 min_env_steps=300000, min_delta_successes=1)


def add_fixed_validation_arguments(parser):
    for key in FIXED_VALIDATION_DEFAULTS:
        parser.add_argument('--fixed-validation-'+key.replace('_','-'), type=int)


def fixed_validation_overrides(args):
    return {key: value for key in FIXED_VALIDATION_DEFAULTS
            if (value := getattr(args,'fixed_validation_'+key,None)) is not None}


def fixed_validation_options(model_free=False, num_eval_workers=None, overrides=None, *, real_sampling='chunks', all_spatial_tasks=False):
    overrides = dict(overrides or {})
    require(not set(overrides)-set(FIXED_VALIDATION_DEFAULTS), 'Unknown fixed validation options')
    require(model_free or not overrides, 'Fixed validation options require --model-free')
    if not model_free:
        return None
    count=mode_options(model_free,num_eval_workers)['num_eval_workers']
    selected=dict(FIXED_VALIDATION_DEFAULTS,interval_env_steps=0 if count or all_spatial_tasks or real_sampling != 'chunks' else 100000)
    selected.update(overrides)
    require(not all_spatial_tasks or (count == 0 and selected['interval_env_steps'] == 0),
            'All-Spatial training uses the ten-task frozen final evaluation; online and periodic evaluation must be disabled')
    require(real_sampling == 'chunks' or selected['interval_env_steps'] == 0,
            'Trajectory JIT episode sampling requires fixed validation interval 0')
    require(all(type(value) is int and value >= (1 if key in ('patience','min_delta_successes') else 0)
                for key,value in selected.items()), 'Invalid fixed validation option')
    require(selected['min_delta_successes'] <= 50, 'Fixed validation success improvement exceeds 50 cases')
    require(count == 0 or selected['interval_env_steps'] == 0,
            'Fixed validation requires --num-eval-workers 0')
    return selected


def fixed_validation_arguments(config):
    return [part for key,value in (config or {}).items()
            for part in ('--fixed-validation-'+key.replace('_','-'),str(value))]


def training_arguments(values, *, model_free=False, num_eval_workers=None, template=None, fixed_validation=None, batch_autotune=False, real_sampling='chunks', real_workers=4, all_spatial_tasks=False, benchmark=DEFAULT_BENCHMARK, real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None):
    options = mode_options(model_free, num_eval_workers)
    batch_autotune_options(model_free, num_eval_workers, batch_autotune)
    validation = fixed_validation_options(model_free,num_eval_workers,fixed_validation,all_spatial_tasks=all_spatial_tasks,real_sampling=real_sampling)
    spec = benchmark_spec(benchmark)
    recipe = policy_recipe(benchmark, pretrained_policy)
    argv = expand(read(RECIPE/'argv.json') if template is None else template, values)
    changes = {}
    if model_free or num_eval_workers is not None:
        count = options['num_eval_workers']
        replicas='1,2,3' if not model_free and count==3 else ','.join(map(str,range(count)))
        changes.update({'--num-eval-workers':str(count), '--eval-inference-replicas':replicas})
    if model_free:
        exp_name = (f'OpenVLA_ModelFree_Real{real_workers}_Imag0_Eval{options["num_eval_workers"]}_Budget1M_Manual_gpu47_fresh'
                    if recipe['uses_legacy_spatial_default'] else
                    (f'OpenVLA_ModelFree_{benchmark}_{pretrained_policy}_Real{real_workers}_Imag0_Eval{options["num_eval_workers"]}_Manual_gpu47_fresh'
                     if benchmark == DEFAULT_BENCHMARK else
                     f'OpenVLA_ModelFree_{benchmark}_Real{real_workers}_Imag0_Eval{options["num_eval_workers"]}_Manual_gpu47_fresh'))
        changes.update({'--num-rollout-workers':str(real_workers), '--num-ctrl-inference-actors':'0',
                        '--num-reward-inference-actors':'0', '--ctrl-eval-interval':'0',
                        '--exp-name':exp_name})
        if not recipe['uses_legacy_spatial_default']:
            changes.update({
                '--benchmark': benchmark,
                '--num-images-in-input': str(recipe['num_images_in_input']),
                '--pretrained-checkpoint': values[recipe['asset_key']],
                '--replay-capacity': str(spec['default_replay_capacity']),
            })
        if policy_train_start_step > 0:
            changes['--policy-train-start-step'] = str(policy_train_start_step)
        if policy_lr is not None:
            changes['--policy-lr'] = str(policy_lr)
        if value_lr is not None:
            changes['--value-lr'] = str(value_lr)
        if kl_coef is not None:
            changes['--kl-coef'] = str(kl_coef)
        if policy_warmup_steps is not None:
            changes['--policy-warmup-steps'] = str(policy_warmup_steps)
        if value_warmup_steps is not None:
            changes['--value-warmup-steps'] = str(value_warmup_steps)
    remove = (set(changes)
              | ({'--world-backend-config'} if model_free else set())
              | ({'--checkpoint2'} if (model_free and not recipe['uses_distilled_checkpoint2']) else set()))
    result=[]
    index=0
    while index < len(argv):
        if argv[index] in remove:
            index += 2
        else:
            result.append(argv[index])
            index += 1
    for key,value in changes.items():
        result += [key,value]
    if model_free:
        result.append('--model-free')
    result += fixed_validation_arguments(validation)
    if batch_autotune:
        result.append('--batch-autotune')
    return result


def trajectory_jit_options(model_free, num_eval_workers, batch_autotune, trajectory_jit):
    require(type(trajectory_jit) is bool, 'trajectory JIT must be bool')
    if trajectory_jit:
        require(batch_autotune and model_free and mode_options(model_free,num_eval_workers)['num_eval_workers']==0,
                'Trajectory JIT requires --model-free --batch-autotune and zero online evaluation workers')
    return trajectory_jit


def add_real_sampling_argument(parser):
    parser.add_argument('--real-sampling', choices=REAL_SAMPLING, default='chunks',
                        help='Real Replay selection for the four-rank trajectory JIT trainer.')


def real_sampling_options(trajectory_jit, real_sampling):
    require(real_sampling in REAL_SAMPLING, 'Unknown real Replay sampling mode')
    require(real_sampling == 'chunks' or trajectory_jit,
            '--real-sampling requires --model-free --batch-autotune --trajectory-jit')
    return real_sampling


def real_sampling_arguments(real_sampling):
    return [] if real_sampling == 'chunks' else ['--real-sampling', real_sampling]


def add_rollout_arguments(parser):
    parser.add_argument('--all-spatial-tasks', '--all-tasks', dest='all_spatial_tasks', action='store_true',
                        help='Train one model-free Policy on all ten tasks of the selected LIBERO suite.')
    parser.add_argument('--benchmark', choices=SUPPORTED_BENCHMARKS, default=DEFAULT_BENCHMARK,
                        help='LIBERO benchmark suite for model-free training (default: libero_spatial).')
    parser.add_argument('--pretrained-policy', choices=SUPPORTED_PRETRAINED_POLICIES, default='default',
                        help='Base SFT policy variant for the selected LIBERO benchmark (traj1 requires libero_spatial; trajall requires libero_10).')
    parser.add_argument('--policy-train-start-step', type=int, default=0,
                        help='Warm up value/critic heads before updating the actor for N optimizer steps.')
    parser.add_argument('--policy-lr', type=float, default=None,
                        help='Override peak policy learning rate for model-free training.')
    parser.add_argument('--value-lr', type=float, default=None,
                        help='Override peak value/critic learning rate for model-free training.')
    parser.add_argument('--kl-coef', type=float, default=None,
                        help='Override KL penalty coefficient for model-free training.')
    parser.add_argument('--policy-warmup-steps', type=int, default=None,
                        help='Override policy LR linear warmup steps for model-free training.')
    parser.add_argument('--value-warmup-steps', type=int, default=None,
                        help='Override value LR linear warmup steps for model-free training.')
    parser.add_argument('--max-policy-updates', type=int, default=None,
                        help='Stop model-free training cleanly after completing N synchronized policy updates.')
    parser.add_argument('--initial-weights', type=str, default=None,
                        help='Warm-start trajectory JIT from an explicit weights-only snapshot path.')
    parser.add_argument('--train-task-id', type=int, choices=range(10),
                        help='Collect training episodes only from this LIBERO-10 task; keep the full frozen evaluation.')
    parser.add_argument('--real-env-step-budget', type=int, default=None,
                        help='Override the real simulator environment step budget for model-free training.')
    parser.add_argument('--trainer-mps-percent', type=int, default=100,
                        help='Active-thread cap for each model-free policy trainer MPS client (1–100).')
    parser.add_argument('--trainer-compile', choices=('auto','on','off'), default='auto',
                        help='Override policy trainer Inductor compilation for model-free trajectory JIT.')
    parser.add_argument('--real-workers', type=int, choices=(4, 8, 12), default=4)
    parser.add_argument('--no-micro-cache-trim', action='store_true')
    parser.add_argument('--real-episodes-per-minute', type=float, default=0.0,
                        help='Global rate for new real episode leases; zero disables pacing.')
    parser.add_argument('--compile-action-inference', action='store_true',
                        help='Compile real action inference and cache rollout task text in model-free trajectory JIT.')
    parser.add_argument('--fp8-base-linear', action='store_true',
                        help='Quantize frozen VLA base Linear layers to FP8 via torch._scaled_mm on trainer and inference.')
    parser.add_argument('--fp8-bf16-forward', action='store_true',
                        help='With --fp8-base-linear, keep rollout and trainer forward in exact BF16 and run FP8 only for backward dX.')
    parser.add_argument('--jit-train-micro', type=int, choices=(16, 24, 36, 48), default=None,
                        help='Override fixed per-GPU micro-batch size for model-free trajectory JIT (16, 24, 36, or 48; global_batch=576).')
    parser.add_argument('--distributed-deferred-forward-vote', action='store_true',
                        help='With --trajectory-jit --no-micro-cache-trim, collapse per-microstep forward finite/error votes into one boundary vote before the final microstep.')
    parser.add_argument('--policy-backend', choices=('zero2', 'ddp'), default='zero2',
                        help='Distributed training backend for model-free trajectory JIT Policy (zero2 or ddp with no_sync + fused AdamW).')
    parser.add_argument('--flat-ipc-weights', action='store_true',
                        help='With --trajectory-jit --no-micro-cache-trim, publish Policy weights through one persistent contiguous CUDA IPC buffer with periodic SHA-256 audits.')
    yield_options = parser.add_mutually_exclusive_group()
    yield_options.add_argument('--trainer-yield-gate', action='store_true',
                        help='With --model-free --trajectory-jit, briefly yield across all ranks in lockstep at interior microstep boundaries when Replay inventory enters starvation risk (backend-agnostic bidirectional scheduling for ZeRO-2 and DDP).')
    yield_options.add_argument('--trainer-yield-fixed', dest='trainer_yield_control', action='store_const',
                               const='fixed', help='With m24 and rollout inventory gating, yield 87.5 ms at each of the five interior boundaries.')
    yield_options.add_argument('--trainer-yield-threshold', dest='trainer_yield_control', action='store_const',
                               const='threshold', help='Same as --trainer-yield-fixed only when eligible_next < 480.')
    for mode in ('forecast', 'forecast-shadow'):
        yield_options.add_argument('--trainer-yield-' + mode, dest='trainer_yield_control', action='store_const',
                                   const=mode, help='T5/T7/T8 supply forecast, one bounded yield or shadow only.')
    parser.add_argument('--policy-lr-decay-steps', type=int, default=None,
                        help='Override cosine decay horizon (in optimizer updates) for policy_lr in model-free training.')
    parser.add_argument('--policy-lr-min-ratio', type=float, default=None,
                        help='Minimum LR floor ratio in [0, 1] at the end of policy_lr cosine decay (requires --policy-lr-decay-steps).')
    parser.add_argument('--freeze-vit', action='store_true',
                        help='Freeze all vision_backbone parameters (train only LLM LoRA + projector + lm_head + critic).')
    parser.add_argument('--lm-head-adam-eps', type=float, default=None,
                        help='Optional AdamW eps override for the 256-bin lm_head parameter group (e.g. 1e-5 to suppress tail drift).')
    parser.add_argument('--rollout-inventory-gate', action='store_true',
                        help='Limit new real rollouts by eligible replay inventory during eight-worker trajectory JIT.')
    parser.add_argument('--early-refill', choices=('off', 'shadow', 'limited', 'first-two'), default='off',
                        help='Gated ten-task Spatial. Shadow only logs. Limited permits two grants per version. '
                             'First-two also restricts each closure to its first eligible version and the next.')


def reference_default_eval_workers(benchmark, all_spatial_tasks, pretrained_policy):
    if benchmark == 'libero_10' and all_spatial_tasks and pretrained_policy == 'trajall':
        return 8
    return 1


def rollout_options(model_free, real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False,
                    *, trainer_yield_control=None, early_refill='off', trajectory_jit=False, real_sampling='chunks', compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark=DEFAULT_BENCHMARK, real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, train_task_id=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None):
    require(benchmark in SUPPORTED_BENCHMARKS, f'Unsupported LIBERO benchmark: {benchmark!r}')
    require(benchmark == DEFAULT_BENCHMARK or model_free, '--benchmark other than libero_spatial requires --model-free')
    require(pretrained_policy in SUPPORTED_PRETRAINED_POLICIES, f'Unsupported pretrained policy: {pretrained_policy!r}')
    if pretrained_policy == 'traj1':
        require(model_free and benchmark == 'libero_spatial',
                '--pretrained-policy traj1 requires --model-free and --benchmark libero_spatial')
    elif pretrained_policy == 'trajall':
        require(model_free and benchmark == 'libero_10',
                '--pretrained-policy trajall requires --model-free and --benchmark libero_10')
    require(type(policy_train_start_step) is int and policy_train_start_step >= 0
            and (policy_train_start_step == 0 or model_free),
            '--policy-train-start-step requires a nonnegative integer and --model-free')
    require(policy_lr is None
            or (type(policy_lr) in (float, int) and math.isfinite(policy_lr) and policy_lr > 0 and model_free),
            '--policy-lr must be a positive finite float and requires --model-free')
    require(value_lr is None
            or (type(value_lr) in (float, int) and math.isfinite(value_lr) and value_lr > 0 and model_free),
            '--value-lr must be a positive finite float and requires --model-free')
    require(kl_coef is None
            or (type(kl_coef) in (float, int) and math.isfinite(kl_coef) and kl_coef >= 0 and model_free),
            '--kl-coef must be a nonnegative finite float and requires --model-free')
    require(policy_warmup_steps is None
            or (type(policy_warmup_steps) is int and policy_warmup_steps >= 0 and model_free),
            '--policy-warmup-steps must be a nonnegative integer and requires --model-free')
    require(value_warmup_steps is None
            or (type(value_warmup_steps) is int and value_warmup_steps >= 0 and model_free),
            '--value-warmup-steps must be a nonnegative integer and requires --model-free')
    require(max_policy_updates is None
            or (type(max_policy_updates) is int and max_policy_updates > 0 and model_free),
            '--max-policy-updates must be a positive integer and requires --model-free')
    require(initial_weights is None
            or (type(initial_weights) is str and bool(initial_weights)
                and Path(initial_weights).is_absolute() and model_free and trajectory_jit),
            '--initial-weights must be an absolute path and requires --model-free and --trajectory-jit')
    require(real_env_step_budget is None or (type(real_env_step_budget) is int and real_env_step_budget > 0 and model_free),
            '--real-env-step-budget must be a positive integer and requires --model-free')
    require(type(all_spatial_tasks) is bool and (not all_spatial_tasks or model_free),
            '--all-spatial-tasks requires --model-free')
    require(train_task_id is None or (type(train_task_id) is int and 0 <= train_task_id < 10
            and model_free and all_spatial_tasks and benchmark == 'libero_10'),
            '--train-task-id requires --model-free --all-spatial-tasks --benchmark libero_10 and an ID in 0..9')
    require(type(fp8_base_linear) is bool, 'fp8_base_linear must be bool')
    require(not fp8_base_linear or (model_free and trajectory_jit),
            '--fp8-base-linear requires --model-free and --trajectory-jit')
    require(type(fp8_bf16_forward) is bool, 'fp8_bf16_forward must be bool')
    require(not fp8_bf16_forward or fp8_base_linear,
            '--fp8-bf16-forward requires --fp8-base-linear')
    require(jit_train_micro is None
            or (type(jit_train_micro) is int and jit_train_micro in (16, 24, 36, 48)
                and model_free and trajectory_jit),
            '--jit-train-micro must be 16, 24, 36, or 48 and requires --model-free and --trajectory-jit')
    require(type(distributed_deferred_forward_vote) is bool, 'distributed_deferred_forward_vote must be bool')
    require(not distributed_deferred_forward_vote
            or (model_free and trajectory_jit and no_micro_cache_trim),
            '--distributed-deferred-forward-vote requires --model-free, --trajectory-jit, and --no-micro-cache-trim')
    require(policy_backend in ('zero2', 'ddp'), f'Unsupported policy backend: {policy_backend!r}')
    require(policy_backend == 'zero2' or (model_free and trajectory_jit),
            '--policy-backend ddp requires --model-free and --trajectory-jit')
    require(type(flat_ipc_weights) is bool, 'flat_ipc_weights must be bool')
    require(not flat_ipc_weights or (model_free and trajectory_jit and no_micro_cache_trim),
            '--flat-ipc-weights requires --model-free, --trajectory-jit, and --no-micro-cache-trim')
    require(type(trainer_yield_gate) is bool, 'trainer_yield_gate must be bool')
    require(not trainer_yield_gate or (model_free and trajectory_jit),
            '--trainer-yield-gate requires --model-free and --trajectory-jit')
    require(trainer_yield_control in (None, 'fixed', 'threshold', 'forecast', 'forecast-shadow'),
            'Invalid trainer yield control')
    require(trainer_yield_control not in ('forecast', 'forecast-shadow') or
            (benchmark == 'libero_spatial' and all_spatial_tasks and real_workers == 12
             and real_sampling == 'uniform_blocks' and trajectory_jit),
            'Forecast requires the 12-worker Spatial uniform-block recipe')
    require(trainer_yield_control is None or (
        not trainer_yield_gate and rollout_inventory_gate and jit_train_micro == 24),
        'Trainer yield controls require --rollout-inventory-gate --jit-train-micro 24 without --trainer-yield-gate')
    require(policy_lr_decay_steps is None
            or (type(policy_lr_decay_steps) is int and policy_lr_decay_steps > policy_train_start_step and model_free),
            '--policy-lr-decay-steps must be an integer greater than policy_train_start_step and requires --model-free')
    require(policy_lr_min_ratio is None
            or (type(policy_lr_min_ratio) in (float, int) and math.isfinite(policy_lr_min_ratio)
                and 0.0 <= float(policy_lr_min_ratio) <= 1.0 and model_free and policy_lr_decay_steps is not None),
            '--policy-lr-min-ratio must be in [0, 1] and requires --model-free and --policy-lr-decay-steps')
    require(type(freeze_vit) is bool, 'freeze_vit must be bool')
    require(not freeze_vit or (model_free and trajectory_jit),
            '--freeze-vit requires --model-free and --trajectory-jit')
    require(lm_head_adam_eps is None
            or (type(lm_head_adam_eps) in (float, int) and math.isfinite(lm_head_adam_eps)
                and float(lm_head_adam_eps) > 0 and model_free),
            '--lm-head-adam-eps must be a positive finite float and requires --model-free')
    require(type(trainer_mps_percent) is int and 1 <= trainer_mps_percent <= 100,
            'Trainer MPS percentage must be an integer from 1 to 100')
    require(model_free or trainer_mps_percent == 100,
            '--trainer-mps-percent below 100 requires --model-free')
    require(type(real_episodes_per_minute) in (float, int) and math.isfinite(real_episodes_per_minute)
            and real_episodes_per_minute >= 0, 'Invalid real episode rate')
    require(not real_episodes_per_minute or (model_free and real_workers in (8, 12) and trajectory_jit
            and real_sampling in REAL_BLOCK_SAMPLING and not rollout_inventory_gate),
            'Fixed rate requires eight- or twelve-worker block sampling JIT with inventory gate disabled')
    require(type(compile_action_inference) is bool, 'compile_action_inference must be bool')
    require(not compile_action_inference or (model_free and trajectory_jit),
            '--compile-action-inference requires --model-free and --trajectory-jit')
    require(type(rollout_inventory_gate) is bool, 'rollout inventory gate must be bool')
    require(not rollout_inventory_gate or (model_free and real_workers in (8, 12) and trajectory_jit and
                                          real_sampling in REAL_BLOCK_SAMPLING),
            'Rollout inventory gate requires eight- or twelve-worker model-free JIT with uniform_blocks or first_use_blocks')
    require(early_refill in ('off', 'shadow', 'limited', 'first-two'), 'Unknown early refill mode')
    require(early_refill == 'off' or (rollout_inventory_gate and all_spatial_tasks and
            benchmark == 'libero_spatial' and not trainer_yield_gate and trainer_yield_control is None),
            '--early-refill requires gated ten-task LIBERO-Spatial training without trainer yields')
    require(type(real_workers) is int and real_workers in (4, 8, 12), 'Model-free rollout count must be 4, 8, or 12')
    require(type(no_micro_cache_trim) is bool, 'no_micro_cache_trim must be bool')
    require(model_free or (real_workers == 4 and not no_micro_cache_trim),
            'Rollout concurrency and micro cache overrides require --model-free')
    require(trainer_compile in ('auto','on','off')
            and (trainer_compile == 'auto' or (model_free and trajectory_jit)),
            '--trainer-compile requires model-free trajectory JIT with a valid mode')
    explicit = {} if trainer_compile == 'auto' else {'trainer_compile': trainer_compile}
    if all_spatial_tasks:
        explicit['all_spatial_tasks'] = True
    if benchmark != DEFAULT_BENCHMARK:
        explicit['benchmark'] = benchmark
    if pretrained_policy != 'default':
        explicit['pretrained_policy'] = pretrained_policy
    if policy_train_start_step > 0:
        explicit['policy_train_start_step'] = policy_train_start_step
    if policy_lr is not None:
        explicit['policy_lr'] = float(policy_lr)
    if value_lr is not None:
        explicit['value_lr'] = float(value_lr)
    if kl_coef is not None:
        explicit['kl_coef'] = float(kl_coef)
    if policy_warmup_steps is not None:
        explicit['policy_warmup_steps'] = policy_warmup_steps
    if value_warmup_steps is not None:
        explicit['value_warmup_steps'] = value_warmup_steps
    if max_policy_updates is not None:
        explicit['max_policy_updates'] = max_policy_updates
    if initial_weights is not None:
        explicit['initial_weights'] = initial_weights
    if train_task_id is not None:
        explicit['train_task_id'] = train_task_id
    if real_env_step_budget is not None:
        explicit['real_env_step_budget'] = real_env_step_budget
    if fp8_base_linear:
        explicit['fp8_base_linear'] = True
    if fp8_bf16_forward:
        explicit['fp8_bf16_forward'] = True
    if jit_train_micro is not None:
        explicit['jit_train_micro'] = jit_train_micro
    if distributed_deferred_forward_vote:
        explicit['distributed_deferred_forward_vote'] = True
    if policy_backend != 'zero2':
        explicit['policy_backend'] = policy_backend
    if flat_ipc_weights:
        explicit['flat_ipc_weights'] = True
    if trainer_yield_gate:
        explicit['trainer_yield_gate'] = True
    if trainer_yield_control is not None:
        explicit['trainer_yield_control'] = trainer_yield_control
    if early_refill != 'off':
        explicit['early_refill'] = early_refill
    if policy_lr_decay_steps is not None:
        explicit['policy_lr_decay_steps'] = policy_lr_decay_steps
    if policy_lr_min_ratio is not None:
        explicit['policy_lr_min_ratio'] = float(policy_lr_min_ratio)
    if freeze_vit:
        explicit['freeze_vit'] = True
    if lm_head_adam_eps is not None:
        explicit['lm_head_adam_eps'] = float(lm_head_adam_eps)
    return dict(**explicit, real_workers=real_workers, no_micro_cache_trim=no_micro_cache_trim,
                rollout_inventory_gate=rollout_inventory_gate, real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, compile_action_inference=compile_action_inference)


def rollout_arguments(real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark=DEFAULT_BENCHMARK, real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, train_task_id=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    args = [] if real_workers == 4 else ['--real-workers', str(real_workers)]
    if all_spatial_tasks:
        args.append('--all-spatial-tasks')
    if benchmark != DEFAULT_BENCHMARK:
        args.extend(['--benchmark', benchmark])
    if pretrained_policy != 'default':
        args.extend(['--pretrained-policy', pretrained_policy])
    if policy_train_start_step > 0:
        args.extend(['--policy-train-start-step', str(policy_train_start_step)])
    if policy_lr is not None:
        args.extend(['--policy-lr', str(policy_lr)])
    if value_lr is not None:
        args.extend(['--value-lr', str(value_lr)])
    if kl_coef is not None:
        args.extend(['--kl-coef', str(kl_coef)])
    if policy_warmup_steps is not None:
        args.extend(['--policy-warmup-steps', str(policy_warmup_steps)])
    if value_warmup_steps is not None:
        args.extend(['--value-warmup-steps', str(value_warmup_steps)])
    if max_policy_updates is not None:
        args.extend(['--max-policy-updates', str(max_policy_updates)])
    if initial_weights is not None:
        args.extend(['--initial-weights', initial_weights])
    if train_task_id is not None:
        args.extend(['--train-task-id', str(train_task_id)])
    if real_env_step_budget is not None:
        args.extend(['--real-env-step-budget', str(real_env_step_budget)])
    if trainer_compile != 'auto':
        args.extend(['--trainer-compile', trainer_compile])
    if trainer_mps_percent != 100:
        args.extend(['--trainer-mps-percent', str(trainer_mps_percent)])
    if no_micro_cache_trim:
        args.append('--no-micro-cache-trim')
    if real_episodes_per_minute:
        args.extend(['--real-episodes-per-minute', str(real_episodes_per_minute)])
    if compile_action_inference:
        args.append('--compile-action-inference')
    if fp8_base_linear:
        args.append('--fp8-base-linear')
    if fp8_bf16_forward:
        args.append('--fp8-bf16-forward')
    if jit_train_micro is not None:
        args.extend(['--jit-train-micro', str(jit_train_micro)])
    if distributed_deferred_forward_vote:
        args.append('--distributed-deferred-forward-vote')
    if policy_backend != 'zero2':
        args.extend(['--policy-backend', policy_backend])
    if flat_ipc_weights:
        args.append('--flat-ipc-weights')
    if trainer_yield_gate:
        args.append('--trainer-yield-gate')
    if trainer_yield_control is not None:
        args.append('--trainer-yield-' + trainer_yield_control)
    if early_refill != 'off':
        args.extend(['--early-refill', early_refill])
    if policy_lr_decay_steps is not None:
        args.extend(['--policy-lr-decay-steps', str(policy_lr_decay_steps)])
    if policy_lr_min_ratio is not None:
        args.extend(['--policy-lr-min-ratio', str(policy_lr_min_ratio)])
    if freeze_vit:
        args.append('--freeze-vit')
    if lm_head_adam_eps is not None:
        args.extend(['--lm-head-adam-eps', str(lm_head_adam_eps)])
    if rollout_inventory_gate:
        args.append('--rollout-inventory-gate')
    return args


def trainer_cache_environment(trajectory_jit, no_micro_cache_trim, env):
    # The shape comparison benchmarks the production allocator/IPC path.
    bench = env.get('ACCERL_JIT_BENCH_PLAN')
    fast = trajectory_jit and no_micro_cache_trim and (
        not bench or (Path(bench).is_file() and read(Path(bench)).get('comparison') == 'micro_shapes'))
    return {
        'ACCERL_TRIM_MICRO_CACHE': '0' if no_micro_cache_trim else '1',
        'ACCERL_TRIM_IDLE_CACHE': '0' if fast else '1',
        'ACCERL_FAST_JIT_BOUNDARIES': '1' if fast else '0',
    }


def effective_pipeline(model_free=False, real_workers=4, *, all_spatial_tasks=False, benchmark=DEFAULT_BENCHMARK, real_env_step_budget=None, train_task_id=None, spatial_comparison=False, training_seed=None, train_task_ids=None):
    if train_task_ids is not None:
        from engine.libero_benchmark import spatial_training_subset
        require(spatial_comparison and train_task_id is None, 'Task subset requires the multi-task Spatial comparison')
        train_task_ids = list(spatial_training_subset(train_task_ids))
    if training_seed is not None:
        require(spatial_comparison and model_free, 'Training seed requires the model-free Spatial comparison')
        require(type(training_seed) is int and 0 <= training_seed < 2**31, 'Training seed must be a 31-bit integer')
    if not model_free:
        return read(RECIPE/'pipeline_config.json')
    sys.path.insert(0,str(ENGINE))
    from types import SimpleNamespace
    from model_free_mode import pipeline_configuration
    values = pipeline_configuration(SimpleNamespace(model_free=True,pipeline_config=RECIPE/'pipeline_config.json', benchmark=benchmark),
                                  real_workers=real_workers, all_spatial_tasks=all_spatial_tasks,
                                  benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget).to_dict()
    if spatial_comparison:
        require(model_free and all_spatial_tasks and benchmark == DEFAULT_BENCHMARK,
                "Comparison training requires all ten LIBERO-Spatial tasks")
        horizon = benchmark_spec(benchmark)['benchmark_action_horizon']
        values.update(real_training_action_horizon=horizon, real_training_action_horizons_by_task=[horizon] * 10)
        if train_task_ids is not None:
            values['train_task_ids'] = train_task_ids
        if training_seed is not None:
            values["initial_state_seed"] = training_seed
    return values


def exec_managed_driver(overrides=()):
    """Start the real trainer after the site supervisor has set its run identity and paths."""
    options=argparse.ArgumentParser(add_help=False)
    options.add_argument('--model-free',action='store_true')
    options.add_argument('--num-eval-workers',type=int)
    options.add_argument('--batch-autotune',action='store_true')
    options.add_argument('--trajectory-jit',action='store_true')
    add_rollout_arguments(options)
    add_real_sampling_argument(options)
    add_fixed_validation_arguments(options)
    selected,other=options.parse_known_args(overrides)
    rollout_options(selected.model_free, selected.real_workers, selected.no_micro_cache_trim,
                    selected.rollout_inventory_gate, real_episodes_per_minute=selected.real_episodes_per_minute, trainer_mps_percent=selected.trainer_mps_percent, all_spatial_tasks=selected.all_spatial_tasks, trainer_compile=selected.trainer_compile, compile_action_inference=selected.compile_action_inference, fp8_base_linear=selected.fp8_base_linear, fp8_bf16_forward=selected.fp8_bf16_forward,
                    jit_train_micro=selected.jit_train_micro, distributed_deferred_forward_vote=selected.distributed_deferred_forward_vote,
                    policy_backend=selected.policy_backend, flat_ipc_weights=selected.flat_ipc_weights,
                    trainer_yield_gate=selected.trainer_yield_gate, trainer_yield_control=selected.trainer_yield_control, early_refill=selected.early_refill,
                    policy_lr_decay_steps=selected.policy_lr_decay_steps, policy_lr_min_ratio=selected.policy_lr_min_ratio,
                    benchmark=selected.benchmark, train_task_id=selected.train_task_id, real_env_step_budget=selected.real_env_step_budget,
                    pretrained_policy=selected.pretrained_policy, policy_train_start_step=selected.policy_train_start_step,
                    policy_lr=selected.policy_lr, value_lr=selected.value_lr, kl_coef=selected.kl_coef,
                    policy_warmup_steps=selected.policy_warmup_steps, value_warmup_steps=selected.value_warmup_steps,
                    max_policy_updates=selected.max_policy_updates, initial_weights=selected.initial_weights,
                    trajectory_jit=selected.trajectory_jit,
                    real_sampling=selected.real_sampling)
    workers = selected.real_workers
    no_micro_cache_trim = selected.no_micro_cache_trim
    if selected.model_free and os.environ.get('ACCERL_JIT_BENCH_PLAN'):
        from model_free_mode import real_worker_count
        workers = real_worker_count()
        if os.environ.get('WEAVER_BENCH_NORMAL_ONLY') == '1':
            no_micro_cache_trim = os.environ.get('WEAVER_BENCH_NO_MICRO_CACHE_TRIM') == '1'
    values=dict(settings(), ids="4,5,6,7", world=os.environ.get("ACCERL_WORLD_BACKEND_CONFIG",''),
                pipeline=os.environ["ACCERL_PIPELINE_CONFIG"], checkpoints=os.environ["ACCERL_FINAL_CHECKPOINT"],
                agent=str(ROOT/"envs/config/agent.yaml"),trainer=str(ROOT/"envs/config/trainer.yaml"))
    argv=training_arguments(values,model_free=selected.model_free,num_eval_workers=selected.num_eval_workers,
                            fixed_validation=fixed_validation_overrides(selected),batch_autotune=selected.batch_autotune,real_sampling=selected.real_sampling,real_workers=workers,all_spatial_tasks=selected.all_spatial_tasks,benchmark=selected.benchmark,real_env_step_budget=selected.real_env_step_budget,
                            pretrained_policy=selected.pretrained_policy,policy_train_start_step=selected.policy_train_start_step,
                            policy_lr=selected.policy_lr,value_lr=selected.value_lr,kl_coef=selected.kl_coef,
                            policy_warmup_steps=selected.policy_warmup_steps,value_warmup_steps=selected.value_warmup_steps) + other
    env=dict(os.environ)
    env.update(read(RECIPE/"env.json"))
    env.update(ACCERL_BATCH_AUTOTUNE=str(int(selected.batch_autotune)),ACCERL_MODEL_FREE=str(int(selected.model_free)),
               ACCERL_NUM_EVAL_WORKERS=str(mode_options(selected.model_free,selected.num_eval_workers)['num_eval_workers']))
    env['ACCERL_TRAJECTORY_JIT']=str(int(trajectory_jit_options(selected.model_free, selected.num_eval_workers, selected.batch_autotune, selected.trajectory_jit)))
    env['ACCERL_ALL_SPATIAL_TASKS'] = str(int(selected.all_spatial_tasks))
    if selected.benchmark != DEFAULT_BENCHMARK:
        env['ACCERL_BENCHMARK'] = selected.benchmark
    if selected.pretrained_policy != 'default':
        env['ACCERL_PRETRAINED_POLICY'] = selected.pretrained_policy
    else:
        env.pop('ACCERL_PRETRAINED_POLICY', None)
    if selected.policy_train_start_step > 0:
        env['ACCERL_POLICY_TRAIN_START_STEP'] = str(selected.policy_train_start_step)
    else:
        env.pop('ACCERL_POLICY_TRAIN_START_STEP', None)
    for env_key, attr in (
        ('ACCERL_POLICY_LR', selected.policy_lr),
        ('ACCERL_VALUE_LR', selected.value_lr),
        ('ACCERL_KL_COEF', selected.kl_coef),
        ('ACCERL_POLICY_WARMUP_STEPS', selected.policy_warmup_steps),
        ('ACCERL_VALUE_WARMUP_STEPS', selected.value_warmup_steps),
    ):
        if attr is not None:
            env[env_key] = str(attr)
        else:
            env.pop(env_key, None)
    if selected.max_policy_updates is not None:
        env['ACCERL_MAX_POLICY_UPDATES'] = str(selected.max_policy_updates)
    else:
        env.pop('ACCERL_MAX_POLICY_UPDATES', None)
    if selected.initial_weights is not None:
        env['ACCERL_INITIAL_WEIGHTS'] = selected.initial_weights
    else:
        env.pop('ACCERL_INITIAL_WEIGHTS', None)
    if selected.train_task_id is not None:
        env['ACCERL_TRAIN_TASK_ID'] = str(selected.train_task_id)
    else:
        env.pop('ACCERL_TRAIN_TASK_ID', None)
    if selected.real_env_step_budget is not None:
        env['ACCERL_REAL_ENV_STEP_BUDGET'] = str(selected.real_env_step_budget)
    env['ACCERL_REAL_SAMPLING'] = real_sampling_options(selected.trajectory_jit, selected.real_sampling)
    if selected.trainer_compile != 'auto':
        env['ACCERL_COMPILE_TRAINER'] = str(int(selected.trainer_compile == 'on'))
    env['ACCERL_TRAINER_MPS_PERCENT'] = str(selected.trainer_mps_percent)
    env['ACCERL_REAL_EPISODES_PER_MINUTE'] = str(selected.real_episodes_per_minute)
    env['ACCERL_COMPILE_ACTION_INFERENCE'] = str(int(selected.compile_action_inference))
    env['ACCERL_FP8_BASE_LINEAR'] = str(int(selected.fp8_base_linear))
    env['ACCERL_FP8_BF16_FORWARD'] = str(int(selected.fp8_bf16_forward))
    if selected.jit_train_micro is not None:
        env['ACCERL_JIT_TRAIN_MICRO'] = str(selected.jit_train_micro)
    else:
        env.pop('ACCERL_JIT_TRAIN_MICRO', None)
    if selected.distributed_deferred_forward_vote:
        env['ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE'] = '1'
    else:
        env.pop('ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE', None)
    if selected.policy_backend != 'zero2':
        env['ACCERL_POLICY_BACKEND'] = selected.policy_backend
    else:
        env.pop('ACCERL_POLICY_BACKEND', None)
    if selected.flat_ipc_weights:
        env['ACCERL_FLAT_IPC_WEIGHTS'] = '1'
    else:
        env.pop('ACCERL_FLAT_IPC_WEIGHTS', None)
    if selected.trainer_yield_control is not None:
        env['ACCERL_TRAINER_YIELD_CONTROL'] = selected.trainer_yield_control
    else:
        env.pop('ACCERL_TRAINER_YIELD_CONTROL', None)
    # The driver's parsed argv takes precedence over inherited settings.
    if selected.early_refill == 'off':
        env.pop('ACCERL_EARLY_REFILL', None)
    else:
        env['ACCERL_EARLY_REFILL'] = selected.early_refill
    if selected.policy_lr_decay_steps is not None:
        env['ACCERL_POLICY_LR_DECAY_STEPS'] = str(selected.policy_lr_decay_steps)
    else:
        env.pop('ACCERL_POLICY_LR_DECAY_STEPS', None)
    if selected.policy_lr_min_ratio is not None:
        env['ACCERL_POLICY_LR_MIN_RATIO'] = str(selected.policy_lr_min_ratio)
    else:
        env.pop('ACCERL_POLICY_LR_MIN_RATIO', None)
    env['ACCERL_ROLLOUT_INVENTORY_GATE'] = str(int(selected.rollout_inventory_gate))
    if selected.model_free:
        env['ACCERL_MODEL_FREE_REAL_WORKERS'] = str(workers)
        env.update(trainer_cache_environment(selected.trajectory_jit, no_micro_cache_trim, env))
        env.pop('ACCERL_WORLD_BACKEND_CONFIG',None)
        env.pop('ACCERL_COST_SCHEDULER_CONFIG',None)
    from engine.policy_source import training_pythonpath
    env['PYTHONPATH'] = training_pythonpath(env.get('PYTHONPATH', ''))
    env['ACCERL_REPO_ROOT'] = str(ROOT)
    # Ray also propagates the driver's working directory to its workers.
    env['ACCERL_TENSORBOARD_RUNS'] = str(SITE_ENTRY.parent.parent/'AcceRL-scheduler/runs')
    os.chdir(ROOT)
    os.execve(sys.executable,[sys.executable,str(ENGINE/"train.py"),*argv],env)


def prepare(work, ids, run_id, *, model_free=False, num_eval_workers=None, fixed_validation=None, batch_autotune=False, trajectory_jit=False, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark=DEFAULT_BENCHMARK, real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, train_task_id=None, spatial_comparison=False, training_seed=None, train_task_ids=None, policy_action_budget=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    rollout_options(model_free, real_workers, no_micro_cache_trim, rollout_inventory_gate,
                    trajectory_jit=trajectory_jit, real_sampling=real_sampling, real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, all_spatial_tasks=all_spatial_tasks, trainer_compile=trainer_compile, compile_action_inference=compile_action_inference, fp8_base_linear=fp8_base_linear, fp8_bf16_forward=fp8_bf16_forward, jit_train_micro=jit_train_micro, distributed_deferred_forward_vote=distributed_deferred_forward_vote, policy_backend=policy_backend, flat_ipc_weights=flat_ipc_weights, trainer_yield_gate=trainer_yield_gate, trainer_yield_control=trainer_yield_control, early_refill=early_refill, policy_lr_decay_steps=policy_lr_decay_steps, policy_lr_min_ratio=policy_lr_min_ratio, freeze_vit=freeze_vit, lm_head_adam_eps=lm_head_adam_eps, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, pretrained_policy=pretrained_policy, policy_train_start_step=policy_train_start_step, max_policy_updates=max_policy_updates, initial_weights=initial_weights, policy_lr=policy_lr, value_lr=value_lr, kl_coef=kl_coef, policy_warmup_steps=policy_warmup_steps, value_warmup_steps=value_warmup_steps)
    batch_autotune_options(model_free,num_eval_workers,batch_autotune)
    require(early_refill == 'off' or (spatial_comparison and train_task_ids is None),
            '--early-refill requires the complete ten-task Spatial comparison')
    put(work/'visualization_config.json',read(RECIPE/'visualization.json'))
    host=settings()
    recipe = policy_recipe(benchmark, pretrained_policy)
    optional_policy_keys = ('policy_libero_spatial_traj1', 'policy_libero_10', 'policy_libero_10_trajall')
    required=(
        (recipe['asset_key'],) if (model_free and not recipe['uses_legacy_spatial_default'])
        else (('policy','distilled') if model_free
              else tuple(k for k in host.keys() if k not in optional_policy_keys))
    )
    missing=[k+"="+host[k] for k in required if not Path(host[k]).exists()]
    require(not missing,"Missing local resources: "+", ".join(missing)+". See .weaver.env.example.")
    if not model_free:
        require(Path(host["native"]).is_file() and os.access(host["native"],os.X_OK),"Invalid native Python")
    values=dict(host,ids=",".join(ids),weaver=str(HERE/"vendor/weaver"),world=str(work/"world.json"),
                pipeline=str(RECIPE/"pipeline_config.json"),checkpoints=str(work/"checkpoints"),
                agent=str(ROOT/"envs/config/agent.yaml"),trainer=str(ROOT/"envs/config/trainer.yaml"))
    if model_free:
        values['pipeline']=str(work/'pipeline_config.json')
        put(Path(values['pipeline']),effective_pipeline(True, real_workers=real_workers, all_spatial_tasks=all_spatial_tasks, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, spatial_comparison=spatial_comparison, training_seed=training_seed, train_task_ids=train_task_ids))
    else:
        put(work/"world.json", expand(read(RECIPE/"world_backend_config.json"),values))
    argv=training_arguments(values,model_free=model_free,num_eval_workers=num_eval_workers,fixed_validation=fixed_validation,batch_autotune=batch_autotune,real_sampling=real_sampling,real_workers=real_workers,all_spatial_tasks=all_spatial_tasks,benchmark=benchmark,real_env_step_budget=real_env_step_budget,pretrained_policy=pretrained_policy,policy_train_start_step=policy_train_start_step,policy_lr=policy_lr,value_lr=value_lr,kl_coef=kl_coef,policy_warmup_steps=policy_warmup_steps,value_warmup_steps=value_warmup_steps)
    env={k:v for k,v in os.environ.items() if not k.startswith(("ACCERL_","ACCE_CAPTURE_","NSYS_","CUDA_INJECTION","NVTX_INJECTION","EXPERIMENT_QUEUE_"))}
    for key in ("RAY_ADDRESS","SOFT_STOP_AT","MEASURE_STOP_AFTER_EPOCHS","SHORT_TEST_DEADLINE",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE","CUDA_MPS_PINNED_DEVICE_MEM_LIMIT","CUDA_MPS_CLIENT_PRIORITY"):
        env.pop(key,None)
    env.update(read(RECIPE/"env.json"))
    pythonpath=[str(ENGINE),str(ROOT),str(ROOT/"rl/ctrl_world"),str(HERE/"vendor/ctrl")]
    if os.getenv("WEAVER_LIBERO_ROOT"):
        libero=Path(os.environ["WEAVER_LIBERO_ROOT"]).resolve()
        pythonpath.append(str(libero))
        if not env.get("LIBERO_CONFIG_PATH"):
            package=libero/"libero/libero"
            require((package/"bddl_files").is_dir() and (package/"init_files").is_dir(),"Incomplete LIBERO task assets")
            location=work/"libero-config"
            location.mkdir()
            # JSON is valid YAML, including paths containing spaces.
            put(location/"config.yaml",dict(benchmark_root=str(package),bddl_files=str(package/"bddl_files"),
                init_states=str(package/"init_files"),datasets=str(libero/"libero/datasets"),assets=str(package/"assets")))
            env["LIBERO_CONFIG_PATH"]=str(location)
    if not env.get("LIBERO_CONFIG_PATH") and not (Path.home()/".libero/config.yaml").is_file():
        raise ValueError("Set WEAVER_LIBERO_ROOT to your complete LIBERO checkout, or LIBERO_CONFIG_PATH to your existing config directory")
    if spatial_comparison:
        from spatial_action_comparison import ACTION_BUDGET, engine_overlay
        pythonpath.insert(0, str(engine_overlay(work)))
        env['ACCERL_POLICY_ACTION_BUDGET'] = str(ACTION_BUDGET if policy_action_budget is None else policy_action_budget)
        if training_seed is not None:
            env['ACCERL_SPATIAL_TRAINING_SEED'] = str(training_seed)
    env.update(PYTHONPATH=os.pathsep.join(pythonpath),PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",
               ACCERL_RUN_ID=run_id,ACCERL_ALLOCATED_GPU_IDS=values["ids"],ACCERL_RUN_STARTED_NS=str(time.time_ns()),
               ACCERL_EXPERIMENT_ROOT=str(work),ACCERL_DATA_DIR=str(work),ACCERL_FINAL_CHECKPOINT=values["checkpoints"],
               ACCERL_REPO_ROOT=str(ROOT),ACCERL_STOP_FILE=str(work/"stop.flag"),ACCERL_TELEMETRY_DB=str(work/"collection.sqlite"),
               ACCERL_PIPELINE_CONFIG=values["pipeline"],ACCERL_WORLD_BACKEND_CONFIG=values["world"],
               ACCERL_COST_SCHEDULER_CONFIG=str(RECIPE/"cost_scheduler_config.json"),
               ACCERL_RAY_TMP=f"/dev/shm/wr_{os.getuid()}_{uuid.uuid4().hex[:10]}",ACCERL_RAY_SPILL=str(work/"ray_spill"))
    env['ACCERL_TRAJECTORY_JIT']=str(int(trajectory_jit_options(model_free,num_eval_workers,batch_autotune,trajectory_jit)))
    env['ACCERL_ALL_SPATIAL_TASKS'] = str(int(all_spatial_tasks))
    if benchmark != DEFAULT_BENCHMARK:
        env['ACCERL_BENCHMARK'] = benchmark
    if pretrained_policy != 'default':
        env['ACCERL_PRETRAINED_POLICY'] = pretrained_policy
    if policy_train_start_step > 0:
        env['ACCERL_POLICY_TRAIN_START_STEP'] = str(policy_train_start_step)
    if policy_lr is not None:
        env['ACCERL_POLICY_LR'] = str(policy_lr)
    if value_lr is not None:
        env['ACCERL_VALUE_LR'] = str(value_lr)
    if kl_coef is not None:
        env['ACCERL_KL_COEF'] = str(kl_coef)
    if policy_warmup_steps is not None:
        env['ACCERL_POLICY_WARMUP_STEPS'] = str(policy_warmup_steps)
    if value_warmup_steps is not None:
        env['ACCERL_VALUE_WARMUP_STEPS'] = str(value_warmup_steps)
    if max_policy_updates is not None:
        env['ACCERL_MAX_POLICY_UPDATES'] = str(max_policy_updates)
    if initial_weights is not None:
        env['ACCERL_INITIAL_WEIGHTS'] = initial_weights
    if train_task_id is not None:
        env['ACCERL_TRAIN_TASK_ID'] = str(train_task_id)
    else:
        env.pop('ACCERL_TRAIN_TASK_ID', None)
    if real_env_step_budget is not None:
        env['ACCERL_REAL_ENV_STEP_BUDGET'] = str(real_env_step_budget)
    env['ACCERL_REAL_SAMPLING'] = real_sampling_options(trajectory_jit, real_sampling)
    if trainer_compile != 'auto':
        env['ACCERL_COMPILE_TRAINER'] = str(int(trainer_compile == 'on'))
    env['ACCERL_TRAINER_MPS_PERCENT'] = str(trainer_mps_percent)
    env['ACCERL_REAL_EPISODES_PER_MINUTE'] = str(real_episodes_per_minute)
    env['ACCERL_COMPILE_ACTION_INFERENCE'] = str(int(compile_action_inference))
    env['ACCERL_FP8_BASE_LINEAR'] = str(int(fp8_base_linear))
    env['ACCERL_FP8_BF16_FORWARD'] = str(int(fp8_bf16_forward))
    if jit_train_micro is not None:
        env['ACCERL_JIT_TRAIN_MICRO'] = str(jit_train_micro)
    if distributed_deferred_forward_vote:
        env['ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE'] = '1'
    if policy_backend != 'zero2':
        env['ACCERL_POLICY_BACKEND'] = policy_backend
    if flat_ipc_weights:
        env['ACCERL_FLAT_IPC_WEIGHTS'] = '1'
    if trainer_yield_gate:
        env['ACCERL_TRAINER_YIELD_GATE'] = '1'
    if trainer_yield_control is not None:
        env['ACCERL_TRAINER_YIELD_CONTROL'] = trainer_yield_control
    if early_refill != 'off':
        env['ACCERL_EARLY_REFILL'] = early_refill
    if policy_lr_decay_steps is not None:
        env['ACCERL_POLICY_LR_DECAY_STEPS'] = str(policy_lr_decay_steps)
    if policy_lr_min_ratio is not None:
        env['ACCERL_POLICY_LR_MIN_RATIO'] = str(policy_lr_min_ratio)
    if freeze_vit:
        env['ACCERL_FREEZE_VIT'] = '1'
    if lm_head_adam_eps is not None:
        env['ACCERL_LM_HEAD_ADAM_EPS'] = str(lm_head_adam_eps)
    env['ACCERL_ROLLOUT_INVENTORY_GATE'] = str(int(rollout_inventory_gate))
    env.update(ACCERL_BATCH_AUTOTUNE=str(int(batch_autotune)),ACCERL_MODEL_FREE=str(int(model_free)),ACCERL_NUM_EVAL_WORKERS=str(mode_options(model_free,num_eval_workers)['num_eval_workers']))
    if model_free:
        env['ACCERL_MODEL_FREE_REAL_WORKERS'] = str(real_workers)
        env.update(trainer_cache_environment(trajectory_jit, no_micro_cache_trim, env))
        env.pop('ACCERL_WORLD_BACKEND_CONFIG',None)
        env.pop('ACCERL_COST_SCHEDULER_CONFIG',None)
    return [sys.executable,str(ENGINE/"train.py"),*argv],env,host


def check(work, cmd, env, host):
    # CPU admission creates a simulator, but must not open a hardware GL context.
    safe=dict(env,CUDA_VISIBLE_DEVICES="",ACCERL_ENV_RENDER_BACKEND="osmesa",
              MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa")
    safe.pop("MUJOCO_EGL_DEVICE_ID",None)
    safe.pop("ACCERL_RENDER_BINDING",None)
    model_free='--model-free' in cmd
    benchmark = safe.get("ACCERL_BENCHMARK", DEFAULT_BENCHMARK)
    for name,h in ({} if model_free else read(RECIPE/"bundle-checksums.json")).items():
        require(checksum(Path(host["bundle"])/name)==h,"native3200 bundle mismatch: "+name)
    pretrained_policy = safe.get("ACCERL_PRETRAINED_POLICY", "default")
    recipe = policy_recipe(benchmark, pretrained_policy)
    if recipe['uses_legacy_spatial_default']:
        for name,h in read(RECIPE/"policy-checksums.json").items():
            p=Path(host["distilled"]) if name=="@distilled" else Path(host["policy"])/name
            require(checksum(p)==h,"Initial policy asset mismatch: "+name)
    else:
        policy_root = Path(host[recipe['asset_key']])
        checksums_path = RECIPE / recipe['checksum_file']
        if checksums_path.is_file():
            for name, h in read(checksums_path).items():
                require(checksum(policy_root / name) == h, f"Initial {benchmark} policy asset mismatch: " + name)
        else:
            for name in ("config.json", "dataset_statistics.json", "model.safetensors.index.json", "tokenizer.model"):
                require((policy_root / name).is_file(), f"Missing initial {benchmark} policy file: " + name)
    if not model_free:
        result=subprocess.run([sys.executable,str(ENGINE/"inspect_world_backend.py"),"--config",str(work/"world.json"),"--check-local"],
                          cwd=work,env=safe,text=True,capture_output=True,timeout=150)
        require(result.returncode==0,"Native WEAVER admission failed: "+(result.stdout+result.stderr)[-2000:])
    reset_timeout = 600 if safe.get('ACCERL_ALL_SPATIAL_TASKS') == '1' else 180
    subprocess.run([sys.executable,str(HERE/"check_runtime.py"),*cmd[2:]],cwd=work,env=safe,check=True,timeout=reset_timeout)
    if not model_free:
        subprocess.run([host["native"],"-c","import sys;sys.path.insert(0,sys.argv[1]);from weaver.wm import model,encoders;import torch;assert not torch.cuda.is_initialized()",
                    str(HERE/"vendor/weaver")],cwd=work,env=safe,check=True,timeout=90)


def alive(pid,ticks):
    try:
        p=Path("/proc")/str(pid)
        fields=(p/"stat").read_text().rsplit(")",1)[1].split()
        return p.stat().st_uid==os.getuid() and fields[0] not in ("Z","X") and int(fields[19])==ticks
    except (FileNotFoundError,ProcessLookupError):
        return False


def status(work):
    s=read(work/"status.json")
    if s["state"]=="running" and (s["boot"]!=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                                  or not alive(s["pid"],s["birth_ticks"])):
        s=dict(s,state="exited_without_final_receipt")
    return s


def stop(work):
    s=status(work)
    require(s["state"]=="running" and s["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip(),"No live matching run")
    put(work/"stop.flag",dict(reason="user_requested_stop",run_id=s["run_id"],uid=os.getuid(),requested_ns=time.time_ns()))
    return dict(run_id=s["run_id"],stop_requested=True)


def final_snapshot(directory, run_id, *, model_free=False):
    manifest=read(directory/"manifest.json")
    policy_weights=directory/"latest_weights.pt"
    require(manifest["reason"] in ("final","final_before_first_update")
            and manifest["metadata"]["run_id"]==run_id
            and policy_weights.stat().st_size==manifest["weights_bytes"]>0,
            "Final Policy snapshot identity or files failed validation")
    if model_free:
        metadata = manifest['metadata']
        require(metadata.get('model_free') is True
                and set(manifest['steps'])=={'policy'}
                and 'online_world' not in metadata, 'Final model-free snapshot mode differs')
        receipt = dict(policy_step=manifest['steps']['policy'], model_free=True)
        # 旧权重清单没有真实回合判停记录。
        if 'model_free_success' in metadata or 'stop_reason' in metadata:
            from engine.model_free_success import validate_model_free_success
            stats = validate_model_free_success(metadata.get('model_free_success'))
            reason = metadata.get('stop_reason')
            require(type(metadata.get('global_step')) is int and metadata['global_step'] == receipt['policy_step'],
                    'Rollout statistics and final Policy step differ')
            require(isinstance(reason, str) and reason
                    and (reason != 'rollout_success_target_reached' or '99' in stats['crossings']),
                    'Missing model-free completion evidence')
            receipt.update(stop_reason=reason, model_free_success=stats)
        return receipt
    world=manifest["metadata"]["online_world"]
    world_weights=Path(world["weights_file"]).resolve()
    require(world["reason"]==manifest["reason"] and world["run_id"]==run_id
            and world["policy_step"]==manifest["steps"]["policy"]
            and world["successful_updates"]==world["policy_step"]//5,
            "Final snapshot boundary mismatch")
    require(world_weights.is_relative_to(directory/"checkpoints_world")
            and world_weights.stat().st_size==world["weights_bytes"]
            and checksum(world_weights)==world["weights_sha256"], "Final World snapshot files failed validation")
    return dict(policy_step=world['policy_step'],world_updates=world['successful_updates'])


def supervise(work, cmd, env, log, run_id):
    child=subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    s=dict(state="running",run_id=run_id,pid=child.pid,started_ns=time.time_ns(),
           boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
           birth_ticks=int(Path(f"/proc/{child.pid}/stat").read_text().rsplit(")",1)[1].split()[19]))
    put(work/"status.json",s)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: stop(work) if child.poll() is None else None)
    code=child.wait()
    result=dict(s,state="failed",exit_code=code,finished_ns=time.time_ns())
    if code==0:
        try:
            result.update(state="finished", **final_snapshot(work/"checkpoints", run_id,
                model_free='--model-free' in cmd))
        except (OSError,KeyError,ValueError) as error:
            result["save_error"]=str(error)
    put(work/"status.json",result)
    ok=result["state"]=="finished"
    return 0 if ok else (code or 1)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='legacy-baseline':
        sys.path.insert(0,str(ROOT))
        from weaver_run.reference_site.legacy_baseline import main as legacy_main
        legacy_main(sys.argv[2:])
        return
    if (len(sys.argv)>1 and sys.argv[1] in ('bench-admission-pulse','bench-micro-shapes','bench-micro-shapes-status')
            and socket.gethostname() == REFERENCE_SERVER):
        # 短测的参数在原站队列入口统一解析。
        cli = HERE/'reference_site/cli.py'
        os.execv(sys.executable, [sys.executable, '-I', '-B', str(cli), *sys.argv[1:]])
    parser=argparse.ArgumentParser(prog="./run.sh")
    parser.add_argument("action",choices=["original","restore","start","check","status","stop","diagnose","diagnose-status","diagnose-rm","diagnose-rm-status","diagnose-fp8-kl","diagnose-fp8-kl-status","bench-jit","bench-jit-status","bench-episode-sampling","bench-episode-sampling-status","bench-trajectory-layout","bench-trajectory-layout-status","bench-admission-pulse","bench-admission-pulse-status","bench-critical-jit","bench-critical-jit-status","bench-micro-shapes","bench-micro-shapes-status","view"],default="original",nargs="?")
    parser.add_argument("--id",help="Run label. Use the same label to check or stop the run.")
    parser.add_argument("--root",type=Path,help="Existing output directory (view only)")
    parser.add_argument("--port",type=int,default=8765,help="Loopback viewer port (view only)")
    parser.add_argument("--model-free",action="store_true")
    parser.add_argument("--num-eval-workers",type=int)
    parser.add_argument("--batch-autotune",action="store_true")
    parser.add_argument("--trajectory-jit",action="store_true")
    add_rollout_arguments(parser)
    add_real_sampling_argument(parser)
    add_fixed_validation_arguments(parser)
    parser.add_argument('--evaluation-modes', choices=('greedy', 'greedy,stochastic'), default='greedy,stochastic')
    parser.add_argument('--eval-workers-per-gpu', type=int, choices=(1, 2, 4, 8),
                        help='Independent frozen evaluation processes per GPU on the reference site')
    args=parser.parse_args()
    selected=mode_options(args.model_free,args.num_eval_workers)
    rollout = rollout_options(args.model_free, args.real_workers, args.no_micro_cache_trim,
                              args.rollout_inventory_gate, real_episodes_per_minute=args.real_episodes_per_minute, trainer_mps_percent=args.trainer_mps_percent, all_spatial_tasks=args.all_spatial_tasks, trainer_compile=args.trainer_compile, compile_action_inference=args.compile_action_inference, fp8_base_linear=args.fp8_base_linear, fp8_bf16_forward=args.fp8_bf16_forward,
                              jit_train_micro=args.jit_train_micro, distributed_deferred_forward_vote=args.distributed_deferred_forward_vote,
                              policy_backend=args.policy_backend, flat_ipc_weights=args.flat_ipc_weights,
                              trainer_yield_gate=args.trainer_yield_gate, trainer_yield_control=args.trainer_yield_control, early_refill=args.early_refill,
                              policy_lr_decay_steps=args.policy_lr_decay_steps, policy_lr_min_ratio=args.policy_lr_min_ratio,
                              benchmark=args.benchmark, train_task_id=args.train_task_id, real_env_step_budget=args.real_env_step_budget,
                              pretrained_policy=args.pretrained_policy, policy_train_start_step=args.policy_train_start_step,
                              policy_lr=args.policy_lr, value_lr=args.value_lr, kl_coef=args.kl_coef,
                              policy_warmup_steps=args.policy_warmup_steps, value_warmup_steps=args.value_warmup_steps,
                              max_policy_updates=args.max_policy_updates, initial_weights=args.initial_weights,
                              trajectory_jit=args.trajectory_jit,
                              real_sampling=args.real_sampling)
    selected.update(rollout)
    selected['batch_autotune']=batch_autotune_options(args.model_free,args.num_eval_workers,args.batch_autotune)
    selected['trajectory_jit']=trajectory_jit_options(args.model_free,args.num_eval_workers,args.batch_autotune,args.trajectory_jit)
    selected['real_sampling'] = real_sampling_options(args.trajectory_jit, args.real_sampling)
    validation=fixed_validation_options(args.model_free,args.num_eval_workers,fixed_validation_overrides(args),all_spatial_tasks=args.all_spatial_tasks,real_sampling=args.real_sampling)
    require(args.action in ("original","restore","start","check") or (not args.model_free and args.num_eval_workers is None and not args.batch_autotune),"Training mode options are only for start/check")
    host=socket.gethostname()==REFERENCE_SERVER
    if args.eval_workers_per_gpu not in (None, 1):
        require(host and args.action in ('original', 'restore', 'start', 'check'),
                '--eval-workers-per-gpu requires the managed reference-site evaluation')
    if args.action=='view':
        sys.path.insert(0,str(ENGINE))
        from visualization import serve
        if args.root:
            work=args.root
        else:
            outputs=Path('/mnt/data/lcx1/dong/WEAVER/experiments') if host else Path(os.getenv('WEAVER_OUTPUTS',ROOT/'.weaver-runs'))
            label=args.id or read(outputs/('.last.json' if host else 'last.json'))
            require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',label),'Invalid run label')
            work=outputs/label
        serve(work,args.port)
        return 0
    require(args.root is None and args.port==8765,'--root/--port are only for view')
    if host and (args.action != 'check' or args.eval_workers_per_gpu is not None or
                 reference_default_eval_workers(args.benchmark, args.all_spatial_tasks, args.pretrained_policy) > 1):
        op="original" if args.action in ("original","restore","start") else args.action
        cli=HERE/"reference_site/cli.py"
        eval_mode_args = ['--evaluation-modes', args.evaluation_modes] if args.evaluation_modes != 'greedy,stochastic' else []
        if args.eval_workers_per_gpu is not None:
            eval_mode_args += ['--eval-workers-per-gpu', str(args.eval_workers_per_gpu)]
        os.execv(sys.executable,[sys.executable,"-I","-B",str(cli),op,*(["--id",args.id] if args.id else []),*(["--model-free"] if args.model_free else []),*(["--num-eval-workers",str(args.num_eval_workers)] if args.num_eval_workers is not None else []),*fixed_validation_arguments(validation),*(['--batch-autotune'] if args.batch_autotune else []),*(['--trajectory-jit'] if args.trajectory_jit else []),*real_sampling_arguments(args.real_sampling),*rollout_arguments(**rollout),*eval_mode_args])
    require(not args.action.startswith(('diagnose','bench-')),'This saved-checkpoint diagnostic uses the reference site queue and assets')
    if args.action=="check":
        with tempfile.TemporaryDirectory(prefix="weaver-check-") as d:
            ids,_=allocated(True)
            cmd,env,paths=prepare(Path(d),ids,"weaverintegrated_cpu_check",model_free=args.model_free,num_eval_workers=args.num_eval_workers,fixed_validation=validation,batch_autotune=args.batch_autotune,trajectory_jit=args.trajectory_jit,real_sampling=args.real_sampling,**rollout)
            check(Path(d),cmd,env,paths)
        print("CHECK PASSED: Policy assets, actual parsed training arguments and CPU environment."
              if args.model_free else "CHECK PASSED: clone imports, actual parsed training arguments, native bundle and CPU environment.")
        return 0
    outputs=Path(os.getenv("WEAVER_OUTPUTS",ROOT/".weaver-runs")).expanduser().resolve()
    outputs.mkdir(exist_ok=True,parents=True)
    label=args.id
    if not label:
        if args.action in ("status","stop"):
            require((outputs/"last.json").exists(),"No run has started in WEAVER_OUTPUTS.")
        label=(read(outputs/"last.json") if args.action in ("status","stop") else
               datetime.datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",label),"Invalid run label")
    work=outputs/label
    require(work.resolve()==work,"Output path must be canonical")
    if args.action in ("status","stop"):
        print(json.dumps(status(work) if args.action=="status" else stop(work),indent=2))
        return 0
    git_commit=published(ROOT)
    ids,cards=allocated(False)
    work.mkdir(mode=0o700)
    run_id="weaverintegrated_"+label
    put(work/"status.json",dict(state="checking",run_id=run_id))
    try:
        cmd,env,paths=prepare(work,ids,run_id,model_free=args.model_free,num_eval_workers=args.num_eval_workers,fixed_validation=validation,batch_autotune=args.batch_autotune,trajectory_jit=args.trajectory_jit,real_sampling=args.real_sampling,**rollout)
        check(work,cmd,env,paths)
        mps_preflight(env.get("CUDA_MPS_PIPE_DIRECTORY"),cards)
        # Advisory locks only for this user's explicitly allocated GPUs. Keep through exit.
        from contextlib import ExitStack
        with ExitStack() as locks:
            for gpu in sorted(cards):
                file=locks.enter_context(open(f"/dev/shm/weaver-{os.getuid()}-{gpu}.lock","a"))
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            mps_preflight(env.get("CUDA_MPS_PIPE_DIRECTORY"),cards)
            env["CUDA_VISIBLE_DEVICES"]=",".join(cards)
            require(published(ROOT)==git_commit,"Revision changed during admission")
            put(work/"command.json",dict(git_branch=BRANCH,git_commit=git_commit,argv=cmd,gpus=cards,run_id=run_id,recipe="model_free" if args.model_free else "original95",weights_only=True,**selected, pipeline=effective_pipeline(args.model_free, real_workers=args.real_workers, all_spatial_tasks=args.all_spatial_tasks, benchmark=args.benchmark, train_task_id=args.train_task_id, real_env_step_budget=args.real_env_step_budget),fixed_validation_config=validation))
            put(outputs/"last.json",label)
            print(f"Starting {run_id}; log: {work/'train.log'}",flush=True)
            with (work/"train.log").open("xb") as log:
                return supervise(work,cmd,env,log,run_id)
    except Exception as error:
        previous=read(work/"status.json")
        if previous["state"]=="checking":
            put(work/"status.json",dict(previous,state="failed",error=str(error)))
        raise


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        sys.exit(f"run.sh: {e}")
