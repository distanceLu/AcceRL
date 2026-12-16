"""Backend for the server's single run.sh. All GPU work goes through its existing queue."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
HOME = Path("/mnt/data/lcx1/dong/WEAVER")
EXPERIMENTS = HOME / "experiments"
DATA = HOME.parent / "need_data"
QUEUE = DATA / "experiment_queue_gpu47_20261023"
AGENT = QUEUE / "source_v4_postreboot/agent.py"
PYTHON = "/mnt/data/lcx3/envs/merged-env/bin/python"
PARENT = DATA / "weaver_cycle_restore_gpu47_20261105_v1"
PROFILES = json.loads((HERE / "profiles.json").read_bytes())
CHECKOUT = HERE.parents[1]
RUNTIME = HOME / ".git-runtime"
LEGACY_CLI = HOME / ".launcher/8daa6667c03361e298fc81233978f2fd9b76ee9ed3803726e8af7d218a1aef14/cli.py"
sys.path.insert(0, str(CHECKOUT / "weaver_run"))
from git_version import BRANCH, published, revision, pin_worktree, source_revision
LABEL = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_write(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write((json.dumps(value, indent=2) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def cpu(argv, *, cwd=None, stdin=None, timeout=180, env=None):
    clean = {k:v for k,v in os.environ.items() if not k.startswith(("ACCERL_", "ACCE_", "WEAVER_", "NSYS_", "CUDA_","PYTHON")) and k != "LD_PRELOAD"}
    clean.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                 MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    clean.update(env or {})
    result = subprocess.run(argv, input=stdin, cwd=cwd, env=clean, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError((result.stderr + "\n" + result.stdout)[-4000:])
    return result.stdout


def queue_rows(sql, params=()):
    with sqlite3.connect((QUEUE/"queue.sqlite").as_uri()+"?mode=ro", uri=True, timeout=3) as c:
        c.row_factory=sqlite3.Row
        return [dict(r) for r in c.execute(sql,params)]


def lookup(sid):
    rows=queue_rows("select * from jobs where submission_id=?", (sid,))
    return rows[0] if rows else None


def active_jobs():
    return queue_rows("select id,state,submission_id from jobs where state in ('queued','running','blocked')")


def ready(*, allow_waiting=False):
    state=json.loads((QUEUE/"state.json").read_bytes())
    require(not state.get("error") and 0 <= time.time_ns()-state["observed_ns"] < 90_000_000_000,
            "队列遥测已过期或有错误，请稍后再试")
    if allow_waiting:
        return
    require(not active_jobs() and not state["external_process_count"] and not state["mps"]["clients"],
            "GPU4–7 或队列正被占用，本次没有提交")


def runtime_for(commit, spatial_comparison):
    if not spatial_comparison:
        return RUNTIME
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid Spatial runtime revision")
    return HOME / "library" / "weaver-spatial-code" / commit


def prepare_runtime(commit, spatial_comparison):
    runtime = runtime_for(commit, spatial_comparison)
    if spatial_comparison:
        runtime.parent.mkdir(parents=True, exist_ok=True)
        if runtime.exists():
            revision(runtime, commit)
            return runtime
    pin_worktree(CHECKOUT, runtime, commit)
    return runtime


def handoff_verified():
    receipt=json.loads((PARENT/"queue_receipt.json").read_bytes())
    require(receipt.get("run_id")=="weaverintegrated_1105_140654_70115c34" and
            receipt.get("job_id")=="283c22feb6d547b5a44dcd8cd2918640" and
            receipt.get("training_acceptance",{}).get("passed") is True and
            receipt.get("all_owned_exited") is True and receipt.get("evaluation",{}).get("skipped") is True,
            "前一轮训练的保存、退出或跳过最终评估记录不匹配")
    for job in (receipt["job_id"],"4e1c37dba14d44108d0efc37493c2fee"):
        require(queue_rows("select state from jobs where id=?",(job,))==[{"state":"succeeded"}],
                "前序训练或 P0 回放队列记录不匹配")


def make_spec(profile, label, root, stage, checkout=RUNTIME, *, model_free=False, num_eval_workers=None, fixed_validation=None,batch_autotune=False,trajectory_jit=False, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark='libero_spatial', real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, evaluation_modes='greedy,stochastic', eval_workers_per_gpu=None, train_task_id=None, spatial_comparison=False, spatial_short_run=False, model_free_opt=None, spatial_startup_probe=False, training_seed=None, train_task_ids=None, policy_action_budget=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    from launch import reference_default_eval_workers
    require(profile=="restore", "This branch manages the original training profile")
    if eval_workers_per_gpu is None:
        eval_workers_per_gpu = reference_default_eval_workers(benchmark, all_spatial_tasks, pretrained_policy)
    require(type(eval_workers_per_gpu) is int and eval_workers_per_gpu in (1, 2, 4, 6, 8),
            "Unsupported evaluation worker count")
    if eval_workers_per_gpu == 6:
        require(spatial_comparison and not spatial_short_run and not spatial_startup_probe
                and benchmark == 'libero_spatial' and tuple(train_task_ids or ()) == (5, 7, 8)
                and evaluation_modes == 'greedy,stochastic',
                "Six workers require full T5/T7/T8 Spatial training and paired frozen panels")
    if model_free_opt is not None:
        require(model_free and trajectory_jit and model_free_opt in ('throughput', 'memory'),
                "ModelFree optimization requires trajectory JIT and a supported optimization mode")
    require(not spatial_short_run or spatial_comparison, "--spatial-short-run requires --spatial-comparison")
    if trainer_yield_control in ('forecast', 'forecast-shadow'):
        require(spatial_comparison and not spatial_startup_probe and list(train_task_ids or ()) == [5, 7, 8]
                and real_workers == 12 and real_sampling == 'uniform_blocks',
                'Forecast control requires the T5/T7/T8 Spatial comparison with 12 uniform-block workers')
    require(early_refill == 'off' or (spatial_comparison and train_task_ids is None and not spatial_startup_probe),
            '--early-refill requires a full-task Spatial comparison outside the fixed startup probe')
    from engine.spatial_action_comparison import ACTION_BUDGET, action_milestones
    budget = ACTION_BUDGET if policy_action_budget is None else policy_action_budget
    require(train_task_ids is None or (spatial_comparison and not spatial_startup_probe),
            "A task subset requires a Spatial comparison and cannot be used in the startup probe")
    require(policy_action_budget is None or (spatial_comparison and not spatial_short_run),
            "An explicit policy action budget requires a full Spatial comparison")
    if spatial_comparison:
        milestones = action_milestones(budget)
        require(model_free and all_spatial_tasks and trajectory_jit and num_eval_workers == 0
                and benchmark == 'libero_spatial' and pretrained_policy == 'traj1' and initial_weights is None
                and train_task_id is None and real_env_step_budget == 11 * budget
                and (fp8_bf16_forward or (spatial_short_run and not fp8_base_linear))
                and max_policy_updates is None and (fixed_validation or {}).get("interval_env_steps", 0) == 0,
                "Spatial comparison requires public traj1, the admitted precision, the multitask namespace and a physical-step cap of 11 times the action target")
    commit=revision(checkout)
    source=checkout/"weaver_run/engine"
    wrapper=checkout/"weaver_run/reference_site/queue_wrapper/queue_entry.py"
    from engine.libero_benchmark import DEFAULT_BENCHMARK, benchmark_spec, policy_recipe
    from launch import rollout_options, rollout_arguments, real_sampling_options, real_sampling_arguments, expand, settings, mode_options, effective_pipeline, fixed_validation_options, fixed_validation_arguments, batch_autotune_options, trajectory_jit_options
    spec = benchmark_spec(benchmark)
    selected=mode_options(model_free,num_eval_workers)
    rollout = rollout_options(model_free, real_workers, no_micro_cache_trim, rollout_inventory_gate,
                              real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, all_spatial_tasks=all_spatial_tasks, trainer_compile=trainer_compile, compile_action_inference=compile_action_inference, fp8_base_linear=fp8_base_linear, fp8_bf16_forward=fp8_bf16_forward, jit_train_micro=jit_train_micro, distributed_deferred_forward_vote=distributed_deferred_forward_vote, policy_backend=policy_backend, flat_ipc_weights=flat_ipc_weights, trainer_yield_gate=trainer_yield_gate, trainer_yield_control=trainer_yield_control, early_refill=early_refill, policy_lr_decay_steps=policy_lr_decay_steps, policy_lr_min_ratio=policy_lr_min_ratio, freeze_vit=freeze_vit, lm_head_adam_eps=lm_head_adam_eps, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, pretrained_policy=pretrained_policy, policy_train_start_step=policy_train_start_step, max_policy_updates=max_policy_updates, initial_weights=initial_weights, trajectory_jit=trajectory_jit, real_sampling=real_sampling, policy_lr=policy_lr, value_lr=value_lr, kl_coef=kl_coef, policy_warmup_steps=policy_warmup_steps, value_warmup_steps=value_warmup_steps)
    if model_free:
        selected.update(rollout)
    selected['batch_autotune']=batch_autotune_options(model_free,num_eval_workers,batch_autotune)
    selected['trajectory_jit']=trajectory_jit_options(model_free,num_eval_workers,batch_autotune,trajectory_jit)
    selected['real_sampling'] = real_sampling_options(trajectory_jit, real_sampling)
    validation=fixed_validation_options(model_free,num_eval_workers,fixed_validation,all_spatial_tasks=all_spatial_tasks,real_sampling=real_sampling)
    if not model_free:
        template=json.loads((checkout/"weaver_run/recipe/world_backend_config.json").read_bytes())
        config=expand(template,dict(settings(),weaver=str(checkout/"weaver_run/vendor/weaver")))
        json_write(stage/"git-world.json",config)
    pipeline=effective_pipeline(model_free,real_workers=real_workers,all_spatial_tasks=all_spatial_tasks,benchmark=benchmark,train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, spatial_comparison=spatial_comparison, training_seed=training_seed, train_task_ids=train_task_ids)
    json_write(stage/'git-pipeline.json',pipeline)
    json_write(stage/'visualization_config.json',json.loads((checkout/'weaver_run/recipe/visualization.json').read_bytes()))
    mps=(PARENT/"mps.json").read_bytes()
    require(digest(mps)==PROFILES[profile]["mps_receipt"], "MPS receipt differs")
    (stage/"mps.json").write_bytes(mps)
    argv=["/usr/bin/env","PYTHONNOUSERSITE=1","PYTHONDONTWRITEBYTECODE=1",PYTHON,str(wrapper),
          "--source",str(source),"--root",str(root),"--git-commit",commit,
          *(["--model-free"] if model_free else ["--native-gpu-preflight"]),
          *(["--num-eval-workers",str(selected["num_eval_workers"])] if model_free or num_eval_workers is not None else []),
          *fixed_validation_arguments(validation),*(['--batch-autotune'] if batch_autotune else []),*(['--trajectory-jit'] if trajectory_jit else []),*real_sampling_arguments(real_sampling),
          *rollout_arguments(**rollout),
          *(["--evaluation-modes", evaluation_modes] if evaluation_modes != 'greedy,stochastic' else [])]
    if training_seed is not None:
        argv += ['--training-seed', str(training_seed)]
    if spatial_comparison:
        argv.append('--spatial-comparison')
        if train_task_ids is not None:
            argv += ['--train-task-ids', ','.join(map(str, pipeline['train_task_ids']))]
        if policy_action_budget is not None:
            argv += ['--policy-action-budget', str(budget)]
    if eval_workers_per_gpu != 1:
        argv += ['--eval-workers-per-gpu', str(eval_workers_per_gpu)]
    from engine.spatial_short_run import steady_seconds, WARMUP_UPDATES
    from engine.spatial_startup_probe import comparison_limit as wall_limit, validate_recipe
    if model_free_opt is not None:
        argv += ['--model-free-opt', model_free_opt]
    if spatial_short_run:
        argv.append('--spatial-short-run')
    if spatial_startup_probe:
        argv.append('--spatial-startup-probe')
    comparison_limit = wall_limit(spatial_short_run, spatial_startup_probe, early_refill)
    job=dict(name="WEAVER "+profile+" "+label,submission_id="weaver-run-"+label,
             cwd=str(source),argv=argv,manual=not spatial_comparison,timeout_seconds=comparison_limit if spatial_comparison else 0)
    record=dict(schema=2,profile=profile,label=label,root=str(root),source=str(source),
                recipe_baseline="1793355532",**selected,pipeline=pipeline,fixed_validation_config=validation,
                cost_scheduler_enabled=not model_free, real_collection_action_limit=None,
                real_training_action_horizon=spec['single_task_training_horizon'],
                task_action_horizon=spec['single_task_training_horizon'],
                base_task_action_horizon=spec['benchmark_action_horizon'],
                final_evaluation_action_horizon=spec['benchmark_action_horizon'],
                training_horizon_failure_reward_target=0.0,
                training_horizon_failure_labels_valid=True,
                training_horizon_failure_is_terminal=True,
                training_horizon_failure_bootstrap=False,
                stop_policy="explicit_user_stop_or_existing_budget_or_fault_guard",
                git_branch=BRANCH,git_commit=commit,job=job)
    if training_seed is not None:
        record['training_seed'] = training_seed
    if spatial_comparison:
        record.update(spatial_comparison=True, policy_action_budget=budget,
                      action_milestones=list(milestones), wall_limit_seconds=86400)
        if train_task_ids is not None:
            record['train_task_ids'] = pipeline['train_task_ids']
    if spatial_short_run:
        record.update(spatial_short_run=True, action_milestones=[], wall_limit_seconds=comparison_limit,
                      warmup_updates=WARMUP_UPDATES, steady_seconds=steady_seconds(early_refill),
                      training_precision='bf16_forward_fp8_backward' if fp8_bf16_forward else 'bf16')
    if model_free_opt is not None:
        record['model_free_opt'] = model_free_opt
    if eval_workers_per_gpu != 1:
        record['eval_workers_per_gpu'] = eval_workers_per_gpu
    if eval_workers_per_gpu == 6:
        record['milestone_eval'] = dict(profile='no_cudnn_sdp', trace_first_action=True,
                                        modes=['greedy','stochastic'], workers_per_gpu=6)
    if evaluation_modes != 'greedy,stochastic':
        record['evaluation_modes'] = evaluation_modes
    if all_spatial_tasks:
        record.update(task_action_horizon=None, real_training_action_horizon=None,
                      real_training_action_horizons_by_task=pipeline['real_training_action_horizons_by_task'])
    if model_free:
        from engine.model_free_success import TARGET_SUCCESSES, WINDOW_SIZE
        record.update(stop_policy="real_rollout_success_or_budget_or_explicit_stop_or_fault",
                      model_free_success_target=dict(window_size=WINDOW_SIZE, window_successes=TARGET_SUCCESSES))
    if trajectory_jit:
        recipe = policy_recipe(benchmark, pretrained_policy)
        if initial_weights is not None:
            from engine.trajectory_jit_initial import describe_initial_weights
            record['initial_policy'] = describe_initial_weights(
                initial_weights,
                benchmark=benchmark,
                pretrained_checkpoint=settings()[recipe['asset_key']],
            )
        elif recipe['uses_spatial_reference_initial_policy']:
            from engine.trajectory_jit_initial import reference_policy
            record['initial_policy'] = reference_policy(EXPERIMENTS)
    if spatial_comparison:
        record['stop_policy'] = 'executed_policy_action_budget_or_24h_limit_or_explicit_stop_or_fault'
    if spatial_short_run:
        record['stop_policy'] = 'steady_window_or_short_run_save_deadline'
    if spatial_startup_probe:
        validate_recipe(record)
        record.update(spatial_startup_probe=True, stop_policy="P2_ACK_or_startup_probe_save_deadline")
        del record["warmup_updates"], record["steady_seconds"]
    json_write(stage/"experiment.json",record)
    return record


def check_record(record):
    timeout = 720 if record.get('all_spatial_tasks') else 180
    out=cpu([*record["job"]["argv"],"--validate-only"],cwd=record["source"],timeout=timeout)
    result=json.loads(out.strip().splitlines()[-1])
    validation=result["validation"]
    require(result.get("valid") and validation["gpu_access_performed"] is False
            and validation["git_commit"]==record["git_commit"], "Queue CPU admission failed")
    require(validation.get('eval_workers_per_gpu', 1) == record.get('eval_workers_per_gpu', 1),
            'Validated evaluation worker count differs from the job')
    if record.get("spatial_comparison"):
        require(validation.get('train_task_ids') == record.get('train_task_ids'), 'Validated task subset differs')
        if record.get('train_task_ids') or record.get('policy_action_budget') != 1_000_000:
            require(validation.get('policy_action_budget') == record['policy_action_budget'], 'Validated action budget differs')
        require(validation.get('training_seed') == record.get('training_seed'),
                'Validated training seed differs from the experiment')
        require(validation.get('real_training_action_horizons_by_task') == [220] * 10,
                "Comparison requires all ten verified training horizons at 220 actions")
    if record.get("model_free"):
        require(validation.get('all_spatial_tasks', False) == record.get('all_spatial_tasks', False),
                'Validated LIBERO task scope differs from the job')
        require(validation.get('benchmark', 'libero_spatial') == record.get('benchmark', 'libero_spatial'),
                'Validated LIBERO benchmark differs from the job')
        require(validation.get('pretrained_policy', 'default') == record.get('pretrained_policy', 'default'),
                'Validated pretrained policy differs from the job')
        require(validation.get('policy_train_start_step', 0) == record.get('policy_train_start_step', 0),
                'Validated policy train start step differs from the job')
        for key in ('policy_lr', 'value_lr', 'kl_coef', 'policy_warmup_steps', 'value_warmup_steps', 'policy_lr_decay_steps', 'policy_lr_min_ratio', 'lm_head_adam_eps'):
            require(validation.get(key) == record.get(key), f'Validated {key} differs from the job')
        require(validation.get('max_policy_updates') == record.get('max_policy_updates'),
                'Validated max policy updates differs from the job')
        require(validation.get('initial_weights') == record.get('initial_weights'),
                'Validated initial weights differs from the job')
        require(validation.get('real_env_step_budget') == record.get('real_env_step_budget'),
                'Validated environment step budget differs from the job')
        require(validation.get('train_task_id') == record.get('train_task_id'),
                'Validated training task differs from the job')
        require(validation.get('trainer_compile','auto') == record.get('trainer_compile','auto'),
                'Validated trainer compile mode differs from the job')
        require(validation.get('trainer_mps_percent', 100) == record.get('trainer_mps_percent', 100),
                'Validated trainer MPS percentage differs from the job')
        require(validation.get('real_episodes_per_minute', 0.0) == record.get('real_episodes_per_minute', 0.0),
                'Validated fixed episode rate differs from the job')
        require(validation.get('compile_action_inference', False) == record.get('compile_action_inference', False),
                'Validated action inference compile mode differs from the job')
        require(validation.get('fp8_base_linear', False) == record.get('fp8_base_linear', False),
                'Validated FP8 base linear mode differs from the job')
        require(validation.get('fp8_bf16_forward', False) == record.get('fp8_bf16_forward', False),
                'Validated FP8 BF16-forward mode differs from the job')
        require(validation.get('jit_train_micro') == record.get('jit_train_micro'),
                'Validated JIT train micro differs from the job')
        require(validation.get('distributed_deferred_forward_vote', False) == record.get('distributed_deferred_forward_vote', False),
                'Validated distributed deferred forward vote mode differs from the job')
        require(validation.get('policy_backend', 'zero2') == record.get('policy_backend', 'zero2'),
                'Validated policy backend differs from the job')
        require(validation.get('flat_ipc_weights', False) == record.get('flat_ipc_weights', False),
                'Validated flat IPC weights mode differs from the job')
        require(validation.get('trainer_yield_gate', False) == record.get('trainer_yield_gate', False),
                'Validated trainer yield gate mode differs from the job')
        require(validation.get('trainer_yield_control') == record.get('trainer_yield_control'),
                'Validated trainer yield control differs from the job')
        require(validation.get('early_refill', 'off') == record.get('early_refill', 'off'),
                'Validated early refill mode differs from the job')
        require(validation.get('freeze_vit', False) == record.get('freeze_vit', False),
                'Validated freeze ViT mode differs from the job')
        require(validation.get("rollout_inventory_gate", False) == record.get("rollout_inventory_gate", False),
                "Validated rollout inventory gate differs from the job")
        require((validation["real_workers"],validation["no_micro_cache_trim"]) ==
                (record.get("real_workers",4),record.get("no_micro_cache_trim",False)),
                "Validated rollout count or cache policy differs from the job")


def create(job, queue):
    payload=json.dumps({"op":"create","job":job})
    reply=json.loads(cpu([PYTHON,str(AGENT),"api","--root",str(queue)],stdin=payload,timeout=40))
    require(reply.get("ok"),"队列拒绝了请求")
    item=reply["job"]
    require(all(item[k]==v for k,v in job.items()),"队列回执与请求不一致")
    return item


def recorded(label):
    require(LABEL.fullmatch(label), "实验名只允许 1–40 个小写字母、数字、下划线或连字符")
    root=EXPERIMENTS/label
    require(root.resolve()==root,"输出目录经过重定向")
    r=json.loads((root/"experiment.json").read_bytes())
    require(r["label"]==label and r["root"]==str(root) and r["job"]["submission_id"]=="weaver-run-"+label,
            "实验标识不匹配")
    return r


def latest():
    p=EXPERIMENTS/".last.json"
    return json.loads(p.read_bytes()) if p.is_file() else None


def summary(record, job):
    result=dict(id=record["label"],profile=record["profile"],output=record["root"],
                job=job["id"] if job else None,state=job["state"] if job else "prepared")
    if record.get("git_commit"):
        result["git_commit"]=record["git_commit"]
    if record.get('eval_workers_per_gpu', 1) != 1:
        result['eval_workers_per_gpu'] = record['eval_workers_per_gpu']
    result['real_sampling'] = record.get('real_sampling', 'chunks')
    result.update(trajectory_jit=record.get('trajectory_jit',False),batch_autotune=record.get("batch_autotune",False),model_free=record.get("model_free",False),num_eval_workers=record.get("num_eval_workers",3))
    if record.get('model_free'):
        result['all_spatial_tasks'] = record.get('all_spatial_tasks',False)
        if record.get('benchmark', 'libero_spatial') != 'libero_spatial':
            result['benchmark'] = record['benchmark']
        if record.get('pretrained_policy', 'default') != 'default':
            result['pretrained_policy'] = record['pretrained_policy']
        if record.get('policy_train_start_step', 0) > 0:
            result['policy_train_start_step'] = record['policy_train_start_step']
        for key in ('policy_lr', 'value_lr', 'kl_coef', 'policy_warmup_steps', 'value_warmup_steps', 'policy_lr_decay_steps', 'policy_lr_min_ratio', 'lm_head_adam_eps'):
            if record.get(key) is not None:
                result[key] = record[key]
        if record.get('max_policy_updates') is not None:
            result['max_policy_updates'] = record['max_policy_updates']
        if record.get('initial_weights') is not None:
            result['initial_weights'] = record['initial_weights']
        if record.get('evaluation_modes', 'greedy,stochastic') != 'greedy,stochastic':
            result['evaluation_modes'] = record['evaluation_modes']
        if record.get('train_task_id') is not None:
            result['train_task_id'] = record['train_task_id']
        if record.get('real_env_step_budget') is not None:
            result['real_env_step_budget'] = record['real_env_step_budget']
        if 'trainer_compile' in record:
            result['trainer_compile'] = record['trainer_compile']
        result['trainer_mps_percent'] = record.get('trainer_mps_percent', 100)
        if record.get('jit_train_micro') is not None:
            result['jit_train_micro'] = record['jit_train_micro']
        if record.get('distributed_deferred_forward_vote'):
            result['distributed_deferred_forward_vote'] = True
        if record.get('policy_backend', 'zero2') != 'zero2':
            result['policy_backend'] = record['policy_backend']
        if record.get('flat_ipc_weights'):
            result['flat_ipc_weights'] = True
        if record.get('trainer_yield_gate'):
            result['trainer_yield_gate'] = True
        if record.get('trainer_yield_control') is not None:
            result['trainer_yield_control'] = record['trainer_yield_control']
        if record.get('early_refill', 'off') != 'off':
            result['early_refill'] = record['early_refill']
        if record.get('freeze_vit'):
            result['freeze_vit'] = True
        result.update(real_workers=record.get('real_workers',4), no_micro_cache_trim=record.get('no_micro_cache_trim',False),
                      rollout_inventory_gate=record.get('rollout_inventory_gate',False),
                      real_episodes_per_minute=record.get('real_episodes_per_minute', 0.0),
                      compile_action_inference=record.get('compile_action_inference', False),
                      fp8_base_linear=record.get('fp8_base_linear', False),
                      fp8_bf16_forward=record.get('fp8_bf16_forward', False))
    p=Path(record["root"])/"formal_v3/runnerstatus.json"
    if p.is_file():
        state=json.loads(p.read_bytes())
        result.update(run=state.get("run_id"),training=state.get("state"))
    return result


def save_submission(root, item):
    receipt={k:item[k] for k in ("id","submission_id","created_ns","manual","timeout_seconds")}
    receipt["manual"]=bool(receipt["manual"])
    path=root/"submission.json"
    if path.exists():
        require(json.loads(path.read_bytes())==receipt,"已保存的提交回执不一致")
    else:
        json_write(path,receipt)


def start(profile,label, *, source_commit=None, model_free=False, num_eval_workers=None, fixed_validation=None,batch_autotune=False,trajectory_jit=False, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark='libero_spatial', real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, evaluation_modes='greedy,stochastic', eval_workers_per_gpu=None, train_task_id=None, spatial_comparison=False, spatial_short_run=False, model_free_opt=None, spatial_startup_probe=False, training_seed=None, train_task_ids=None, policy_action_budget=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    from launch import rollout_options, real_sampling_options, mode_options, fixed_validation_options, batch_autotune_options, trajectory_jit_options
    selected=mode_options(model_free,num_eval_workers)
    rollout = rollout_options(model_free, real_workers, no_micro_cache_trim, rollout_inventory_gate,
                              real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, all_spatial_tasks=all_spatial_tasks, trainer_compile=trainer_compile, compile_action_inference=compile_action_inference, fp8_base_linear=fp8_base_linear, fp8_bf16_forward=fp8_bf16_forward, jit_train_micro=jit_train_micro, distributed_deferred_forward_vote=distributed_deferred_forward_vote, policy_backend=policy_backend, flat_ipc_weights=flat_ipc_weights, trainer_yield_gate=trainer_yield_gate, trainer_yield_control=trainer_yield_control, early_refill=early_refill, policy_lr_decay_steps=policy_lr_decay_steps, policy_lr_min_ratio=policy_lr_min_ratio, freeze_vit=freeze_vit, lm_head_adam_eps=lm_head_adam_eps, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, pretrained_policy=pretrained_policy, policy_train_start_step=policy_train_start_step, max_policy_updates=max_policy_updates, initial_weights=initial_weights, trajectory_jit=trajectory_jit, real_sampling=real_sampling, policy_lr=policy_lr, value_lr=value_lr, kl_coef=kl_coef, policy_warmup_steps=policy_warmup_steps, value_warmup_steps=value_warmup_steps)
    if model_free:
        selected.update(rollout)
    selected['batch_autotune']=batch_autotune_options(model_free,num_eval_workers,batch_autotune)
    selected['trajectory_jit']=trajectory_jit_options(model_free,num_eval_workers,batch_autotune,trajectory_jit)
    selected['real_sampling'] = real_sampling_options(trajectory_jit, real_sampling)
    selected['fixed_validation_config']=fixed_validation_options(model_free,num_eval_workers,fixed_validation,all_spatial_tasks=all_spatial_tasks,real_sampling=real_sampling)
    # 旧实验记录没有采样开关，沿用原来的 chunk 抽样。
    defaults = dict(model_free=False, batch_autotune=False, trajectory_jit=False, trainer_mps_percent=100,
                    num_eval_workers=3, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, real_episodes_per_minute=0.0, benchmark='libero_spatial', real_env_step_budget=None, train_task_id=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None)
    def same_mode(record):
        if record.get('train_task_ids') != (None if train_task_ids is None else list(train_task_ids)):
            return False
        if spatial_comparison and record.get('policy_action_budget') != (1_000_000 if policy_action_budget is None else policy_action_budget):
            return False
        if record.get('training_seed') != training_seed:
            return False
        if record.get('spatial_startup_probe',False) != spatial_startup_probe:
            return False
        if record.get('model_free_opt') != model_free_opt:
            return False
        if record.get('spatial_short_run', False) != spatial_short_run:
            return False
        if spatial_short_run and early_refill != 'off':
            from engine.spatial_short_run import steady_seconds
            from engine.spatial_startup_probe import comparison_limit
            if (record.get('steady_seconds') != steady_seconds(early_refill)
                    or record.get('wall_limit_seconds') != comparison_limit(True, False, early_refill)):
                return False
        if record.get('spatial_comparison', False) != spatial_comparison:
            return False
        if source_commit is not None and record.get("git_commit") != source_commit:
            return False
        if record.get('all_spatial_tasks', False) != all_spatial_tasks:
            return False
        if record.get('benchmark', 'libero_spatial') != benchmark:
            return False
        if record.get('pretrained_policy', 'default') != pretrained_policy:
            return False
        if record.get('policy_train_start_step', 0) != policy_train_start_step:
            return False
        if (record.get('policy_lr') != policy_lr or record.get('value_lr') != value_lr
                or record.get('kl_coef') != kl_coef or record.get('policy_warmup_steps') != policy_warmup_steps
                or record.get('value_warmup_steps') != value_warmup_steps
                or record.get('policy_lr_decay_steps') != policy_lr_decay_steps
                or record.get('policy_lr_min_ratio') != policy_lr_min_ratio
                or record.get('lm_head_adam_eps') != lm_head_adam_eps):
            return False
        if record.get('max_policy_updates') != max_policy_updates:
            return False
        if record.get('initial_weights') != initial_weights:
            return False
        if eval_workers_per_gpu is not None and record.get('eval_workers_per_gpu', 1) != eval_workers_per_gpu:
            return False
        if record.get('evaluation_modes', 'greedy,stochastic') != evaluation_modes:
            return False
        if record.get('train_task_id') != train_task_id:
            return False
        if record.get('real_env_step_budget') != real_env_step_budget:
            return False
        if record.get('fp8_base_linear', False) != fp8_base_linear:
            return False
        if record.get('fp8_bf16_forward', False) != fp8_bf16_forward:
            return False
        if record.get('jit_train_micro') != jit_train_micro:
            return False
        if record.get('distributed_deferred_forward_vote', False) != distributed_deferred_forward_vote:
            return False
        if record.get('policy_backend', 'zero2') != policy_backend:
            return False
        if record.get('flat_ipc_weights', False) != flat_ipc_weights:
            return False
        if record.get('trainer_yield_gate', False) != trainer_yield_gate:
            return False
        if record.get('trainer_yield_control') != trainer_yield_control:
            return False
        if record.get('early_refill', 'off') != early_refill:
            return False
        if record.get('freeze_vit', False) != freeze_vit:
            return False
        return record.get('trainer_compile','auto') == trainer_compile and record["profile"] == profile and all(record.get(k, defaults.get(k)) == v
                                                     for k, v in selected.items())
    latest_label=latest()
    if not label and latest_label:
        last=recorded(latest_label)
        prior=lookup(last["job"]["submission_id"])
        if same_mode(last) and (prior is None or prior["state"] in ("queued","running")):
            label=latest_label
    label=label or profile+"-"+dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:6]
    require(LABEL.fullmatch(label),"无效的实验名")
    root=EXPERIMENTS/label
    if os.path.lexists(root):
        r=recorded(label)
        require(same_mode(r),"实验名已绑定另一配置")
        eval_workers_per_gpu = r.get('eval_workers_per_gpu', 1)
        prior=lookup(r["job"]["submission_id"])
        if prior:
            require(json.loads(prior["argv_json"])==r["job"]["argv"] and all(prior[k]==r["job"][k]
                    for k in ("cwd","name","manual","timeout_seconds")),
                    "已有队列作业参数不匹配")
            save_submission(root,prior)
            return summary(r,prior)
    else:
        if source_commit is not None and eval_workers_per_gpu is None:
            eval_workers_per_gpu = 1
        require(lookup("weaver-run-"+label) is None,"该提交编号已有其他记录")
        ready(allow_waiting=spatial_comparison)
        require(CHECKOUT==(HOME/"code").resolve(), "Start new runs from the maintained WEAVER/code checkout.")
        branch_head = published(CHECKOUT) if source_commit else revision(CHECKOUT)
        runtime = prepare_runtime(source_revision(CHECKOUT, branch_head, source_commit), spatial_comparison)
        if early_refill != 'off' and source_commit is not None:
            wrapper = runtime / 'weaver_run/reference_site/queue_wrapper/queue_entry.py'
            help_text = cpu([PYTHON, str(wrapper), '--help'], cwd=runtime)
            require(re.search(r'^\s*--early-refill(?:\s|$)', help_text, re.MULTILINE),
                    'Selected Git revision does not support --early-refill')
        if train_task_id is not None:
            wrapper = runtime / 'weaver_run/reference_site/queue_wrapper/queue_entry.py'
            help_text = cpu([PYTHON, str(wrapper), '--help'], cwd=runtime)
            require(re.search(r'^\s*--train-task-id(?:\s|$)', help_text, re.MULTILINE),
                    'Selected Git revision does not support --train-task-id')
        with tempfile.TemporaryDirectory(dir=EXPERIMENTS,prefix=".staging-") as staging:
            staged=Path(staging)/"output"
            staged.mkdir(mode=0o700)
            r=make_spec(profile,label,root,staged,checkout=runtime,model_free=model_free,num_eval_workers=num_eval_workers,fixed_validation=fixed_validation,batch_autotune=batch_autotune,trajectory_jit=trajectory_jit,real_sampling=real_sampling,evaluation_modes=evaluation_modes,eval_workers_per_gpu=eval_workers_per_gpu,spatial_comparison=spatial_comparison,spatial_short_run=spatial_short_run,spatial_startup_probe=spatial_startup_probe, model_free_opt=model_free_opt,training_seed=training_seed,train_task_ids=train_task_ids,policy_action_budget=policy_action_budget,**rollout)
            staged.rename(root)
    if not r.get("git_commit"):
        raise ValueError("Use a new label for a Git-backed experiment")
    ready(allow_waiting=spatial_comparison)
    runtime = runtime_for(r["git_commit"], spatial_comparison)
    require(source_revision(CHECKOUT, revision(CHECKOUT), source_commit)==revision(runtime,r["git_commit"]),
            "Prepared experiment belongs to another commit; use a fresh label")
    with tempfile.TemporaryDirectory(dir=EXPERIMENTS,prefix=".verify-") as temp:
        expected=make_spec(profile,label,root,Path(temp),checkout=runtime,model_free=model_free,num_eval_workers=num_eval_workers,fixed_validation=fixed_validation,batch_autotune=batch_autotune,trajectory_jit=trajectory_jit,real_sampling=real_sampling,evaluation_modes=evaluation_modes,eval_workers_per_gpu=eval_workers_per_gpu,spatial_comparison=spatial_comparison,spatial_short_run=spatial_short_run,spatial_startup_probe=spatial_startup_probe, model_free_opt=model_free_opt,training_seed=training_seed,train_task_ids=train_task_ids,policy_action_budget=policy_action_budget,**rollout)
        if model_free:
            # 旧的已准备实验未记录此开关，默认关闭。
            r.setdefault('rollout_inventory_gate', False)
            r.setdefault('trainer_mps_percent', 100)
            r.setdefault('compile_action_inference', False)
            r.setdefault('real_episodes_per_minute', 0.0)
        require(r==expected and (model_free or (root/"git-world.json").read_bytes()==(Path(temp)/"git-world.json").read_bytes())
                and (root/"git-pipeline.json").read_bytes()==(Path(temp)/"git-pipeline.json").read_bytes()
                and digest((root/"mps.json").read_bytes())==PROFILES[profile]["mps_receipt"],
                "准备记录与冻结配置不一致")
    ready(allow_waiting=spatial_comparison)
    handoff_verified()
    print(f"正在校验 {profile}，实验名 {label}，输出 {root}",file=sys.stderr,flush=True)
    check_record(r)
    ready(allow_waiting=spatial_comparison)
    require(source_revision(CHECKOUT, published(CHECKOUT, push=True), source_commit)==r["git_commit"], "Published branch moved during admission")
    revision(runtime,r["git_commit"])
    ready(allow_waiting=spatial_comparison)
    json_write(EXPERIMENTS/".last.json",label)
    item=create(r["job"],QUEUE)
    save_submission(root,item)
    return summary(r,item)


def offline_check(profile, *, model_free=False,num_eval_workers=None,fixed_validation=None,batch_autotune=False,trajectory_jit=False, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark='libero_spatial', real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, evaluation_modes='greedy,stochastic', eval_workers_per_gpu=None, train_task_id=None, spatial_comparison=False, spatial_short_run=False, model_free_opt=None, spatial_startup_probe=False, training_seed=None, train_task_ids=None, policy_action_budget=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    with tempfile.TemporaryDirectory(prefix=".cpu-check-",dir=EXPERIMENTS) as d:
        temp=Path(d)
        root=temp/"output"
        root.mkdir()
        r=make_spec(profile,"validation-"+profile,root,root,checkout=CHECKOUT,model_free=model_free,num_eval_workers=num_eval_workers,fixed_validation=fixed_validation,batch_autotune=batch_autotune,trajectory_jit=trajectory_jit,real_sampling=real_sampling,
                    real_workers=real_workers,no_micro_cache_trim=no_micro_cache_trim,rollout_inventory_gate=rollout_inventory_gate, real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, all_spatial_tasks=all_spatial_tasks, trainer_compile=trainer_compile, compile_action_inference=compile_action_inference, fp8_base_linear=fp8_base_linear, fp8_bf16_forward=fp8_bf16_forward, jit_train_micro=jit_train_micro, distributed_deferred_forward_vote=distributed_deferred_forward_vote, policy_backend=policy_backend, flat_ipc_weights=flat_ipc_weights, trainer_yield_gate=trainer_yield_gate, trainer_yield_control=trainer_yield_control, early_refill=early_refill, policy_lr_decay_steps=policy_lr_decay_steps, policy_lr_min_ratio=policy_lr_min_ratio, freeze_vit=freeze_vit, lm_head_adam_eps=lm_head_adam_eps, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, pretrained_policy=pretrained_policy, policy_train_start_step=policy_train_start_step, max_policy_updates=max_policy_updates, initial_weights=initial_weights, evaluation_modes=evaluation_modes, eval_workers_per_gpu=eval_workers_per_gpu, spatial_comparison=spatial_comparison, spatial_short_run=spatial_short_run, spatial_startup_probe=spatial_startup_probe, model_free_opt=model_free_opt, training_seed=training_seed, train_task_ids=train_task_ids, policy_action_budget=policy_action_budget, policy_lr=policy_lr, value_lr=value_lr, kl_coef=kl_coef, policy_warmup_steps=policy_warmup_steps, value_warmup_steps=value_warmup_steps)
        check_record(r)
        # Production agent.py is pinned to its live root. Exercise the same
        # QueueStore.create used by the create API in a private workerless DB.
        private=temp/"queue"
        private.mkdir()
        sys.path.insert(0,str(AGENT.parent))
        from store import QueueStore
        store=QueueStore(private)
        a=store.create(**r["job"])
        b=store.create(**r["job"])
        require(a["id"]==b["id"] and a["state"]=="queued" and all(a[k]==v for k,v in r["job"].items()),
                "隔离队列提交或去重测试失败")
        return dict(profile=profile,cpu_admission="passed",isolated_queue="passed",production_submission=False,
                    **({'training_seed': r['training_seed']} if training_seed is not None else {}),
                    eval_workers_per_gpu=r.get('eval_workers_per_gpu', 1))


def stop(record,job):
    require(job and record["profile"]!="p0" and job["state"]=="running","只接受本入口正在运行的手动训练")
    require(json.loads(job["argv_json"])==record["job"]["argv"] and job["cwd"]==record["job"]["cwd"],"作业参数不符")
    root=Path(record["root"])
    receipt=json.loads((root/"queue_receipt.json").read_bytes())
    state=json.loads((root/"formal_v3/runnerstatus.json").read_bytes())
    require(receipt["job_id"]==job["id"] and receipt["run_id"]==state["run_id"],"训练身份不符")
    for ident in (json.loads(job["identity_json"]),receipt["supervisor"],state["supervisor"]):
        proc=Path("/proc")/str(ident["pid"])
        stat=(proc/"stat").read_text().rsplit(")",1)[1].split()
        require(proc.stat().st_uid==ident["uid"]==1004 and int(stat[19])==ident["birth_ticks"] and stat[0] not in ("X","Z"),"PID/UID/启动标识不符")
    require(all(receipt["supervisor"][k]==state["supervisor"][k] for k in ("pid","uid","birth_ticks")),"主管身份不符")
    runtime=runtime_for(record["git_commit"], record.get("spatial_comparison", False))
    source=runtime/"weaver_run/engine"
    require(str(source)==record["source"] and revision(runtime,record["git_commit"])==state["git_commit"],
            "Running Git revision differs from the stop request")
    return json.loads(cpu([PYTHON,str(source/"request_stop.py"),"--data",str(root/"formal_v3"),"--run-id",state["run_id"]],
                          cwd=source,env={"ACCERL_EXPERIMENT_ROOT":str(root)}))


def main():
    if sys.argv[1:2] == ["green-probe"]:
        parser = argparse.ArgumentParser(prog="./run.sh green-probe", allow_abbrev=False)
        parser.add_argument("--id", dest="label", required=True)
        parser.add_argument("--contrast", action="store_true", help="Run the separate contrast protocol")
        parser.add_argument("--check-only", action="store_true", help="CPU admission and isolated queue check")
        args = parser.parse_args(sys.argv[2:])
        require((os.getuid(), socket.gethostname()) == (1004, "h20-xyff52ab-0001") and
                HOME.resolve() == HOME and (HOME / ".owner").read_text() == "WEAVER server catalog v1\n",
                "Unexpected probe server")
        require(CHECKOUT == (HOME / "code").resolve(strict=True), "Use the maintained WEAVER/code checkout")
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.green_probe_queue import submit
        with (EXPERIMENTS / ".launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(json.dumps(submit(sys.modules[__name__], args.label, check_only=args.check_only,
                                    contrast=args.contrast), indent=2))
        return
    if sys.argv[1:2] == ["replay-probe"]:
        require((os.getuid(), socket.gethostname()) == (1004, 'h20-xyff52ab-0001') and
                (HOME / '.owner').read_text() == 'WEAVER server catalog v1\n', 'Unexpected evaluation server')
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.replay_probe import submit_probe
        with (EXPERIMENTS / '.launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(json.dumps(submit_probe(sys.modules[__name__], sys.argv[2:]), indent=2))
        return
    if sys.argv[1:2] == ["unified-eval"]:
        p = argparse.ArgumentParser(prog='./run.sh unified-eval', description='Unified 4-GPU frozen evaluation across AcceRL & RLinf checkpoints')
        p.add_argument('--id', dest='label', required=True)
        p.add_argument('--arms', help='Comma-separated arms to evaluate (default: P0 + all 8 480k endpoints)')
        p.add_argument('--trace-first-action', action='store_true', help='Fingerprint model and first action per episode')
        p.add_argument('--eval-profile', choices=('native', 'no_cudnn_sdp'),
                       help='Isolated frozen evaluation only. Record attention settings in every shard.')
        p.add_argument('--eval-workers-per-gpu', type=int, choices=(1, 2, 4, 6),
                       help='Traced no_cudnn_sdp AcceRL evaluations default to 6 workers on this site. '
                            'Use 1 for the single-process reference.')
        p.add_argument('--check-only', action='store_true', help='CPU admission and P0 base parity check only')
        opts = p.parse_args(sys.argv[2:])
        require((os.getuid(), socket.gethostname()) == (1004, 'h20-xyff52ab-0001') and
                (HOME / '.owner').read_text() == 'WEAVER server catalog v1\n', 'Unexpected evaluation server')
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.unified_spatial_eval import submit as submit_unified
        with (EXPERIMENTS / '.launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(json.dumps(submit_unified(sys.modules[__name__], opts.label, arms_arg=opts.arms,
                                            trace_first_action=opts.trace_first_action,
                                            eval_profile=opts.eval_profile,
                                            eval_workers_per_gpu=opts.eval_workers_per_gpu,
                                            check_only_mode=opts.check_only), indent=2))
        return
    if sys.argv[1:2] == ["task0-distill"]:
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.task0_distill_queue import main as distill
        return distill(sys.modules[__name__], sys.argv[2:])
    if len(sys.argv)>1 and sys.argv[1] in ('bench-jit','bench-jit-status','bench-episode-sampling','bench-episode-sampling-status',
                                           'bench-trajectory-layout','bench-trajectory-layout-status',
                                           'bench-critical-jit','bench-critical-jit-status',
                                           'bench-micro-shapes','bench-micro-shapes-status',
                                           'bench-admission-pulse','bench-admission-pulse-status'):
        parser=argparse.ArgumentParser(prog='./run.sh '+sys.argv[1])
        parser.add_argument('--id',dest='label',required=True)
        parser.set_defaults(real_workers=None, normal_only=False, no_micro_cache_trim=False, check_only=False)
        if sys.argv[1]=='bench-micro-shapes':
            parser.add_argument('--check-only',action='store_true',help='CPU 准入及隔离队列校验')
        if sys.argv[1]=='bench-admission-pulse':
            parser.add_argument('--real-workers', type=int, choices=(4,8), default=4,
                                help='真实环境总数，8 个时每个推理副本接两个环境')
            parser.add_argument('--normal-only', action='store_true',
                                help='只测正常共置，连续三组各三次更新')
            parser.add_argument('--no-micro-cache-trim', action='store_true',
                                help='正常共置时，保留相邻训练微批之间的显存缓存')
        opts=parser.parse_args(sys.argv[2:])
        require((os.getuid(),socket.gethostname())==(1004,'h20-xyff52ab-0001') and
                (HOME/'.owner').read_text()=='WEAVER server catalog v1\n','Unexpected benchmark server')
        sys.path.insert(0,str(CHECKOUT))
        from weaver_run.reference_site.jit_bench_queue import submit
        with (EXPERIMENTS/'.launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            print(json.dumps(submit(sys.modules[__name__],opts.label,status=sys.argv[1].endswith('-status'),
                                    sampling=sys.argv[1].startswith('bench-episode-sampling'),
                                    layout=sys.argv[1].startswith('bench-trajectory-layout'),
                                    critical=sys.argv[1].startswith('bench-critical-jit'),
                                    shapes=sys.argv[1].startswith('bench-micro-shapes'),check_only=opts.check_only,
                                    pulse=sys.argv[1].startswith('bench-admission-pulse'),
                                    real_workers=opts.real_workers, normal_only=opts.normal_only,
                                    no_micro_cache_trim=opts.no_micro_cache_trim),indent=2))
        return
    if sys.argv[1:2] == ['rlinf-task0']:
        parser = argparse.ArgumentParser(prog='./run.sh rlinf-task0')
        parser.add_argument('--id', dest='label', required=True)
        parser.add_argument('--check-only', action='store_true')
        opts = parser.parse_args(sys.argv[2:])
        require((os.getuid(), socket.gethostname()) == (1004, 'h20-xyff52ab-0001') and
                (HOME / '.owner').read_text() == 'WEAVER server catalog v1\n', 'Unexpected RLinf training server')
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.rlinf_task0_queue import submit
        from weaver_run.reference_site.rlinf_task0_run import RLINF_COMMIT
        with (EXPERIMENTS / '.launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = submit(sys.modules[__name__], opts.label, rlinf_commit=RLINF_COMMIT,
                            check_only=opts.check_only)
        print(json.dumps(result, indent=2))
        return
    if sys.argv[1:2] == ['rlinf-spatial10']:
        sys.path.insert(0, str(CHECKOUT))
        from weaver_run.reference_site.rlinf_spatial10_queue import TIMEOUT_BY_MODE, submit
        parser = argparse.ArgumentParser(prog='./run.sh rlinf-spatial10')
        parser.add_argument('--source', dest='official_source', help='Upstream Spatial checkpoint source, or public-sft for fresh GRPO')
        parser.add_argument('--step', dest='official_step', type=int, help='Absolute GRPO checkpoint or target outer step')
        parser.add_argument('--source-commit', help='Full experiment commit on the published maintenance branch')
        parser.add_argument('--task-ids', help='Three comma-separated LIBERO-Spatial IDs for training and frozen evaluation')
        from weaver_run.reference_site.rlinf_system_arms import SYSTEM_ARMS
        parser.add_argument('--system-arm', choices=SYSTEM_ARMS)
        parser.add_argument('--id', dest='label', required=True)
        parser.add_argument('--mode', choices=tuple(TIMEOUT_BY_MODE), required=True)
        parser.add_argument('--check-only', action='store_true')
        parser.add_argument('--speed-sweep-dir', type=Path)
        parser.add_argument('--lr', type=float)
        parser.add_argument('--value-lr', type=float)
        parser.add_argument('--critic-warmup-steps', type=int, default=10)
        parser.add_argument('--staleness-threshold', type=int)
        parser.add_argument('--target-env-steps', type=int, default=1_000_000)
        parser.add_argument('--save-interval', type=int)
        parser.add_argument('--native-recipe', choices=('reference', 'tuned'), default='reference')
        parser.add_argument('--training-seed', type=int)
        parser.add_argument('--match-generated-actions', action='store_true',
                            help='Save weights at each quarter of the generated-action target')
        parser.add_argument('--grpo-p0', action='store_true', help='Freeze-evaluate the unmodified GRPO actor before this pilot')
        parser.add_argument('--grpo-wallclock-g16', action='store_true',
                            help='Collect 16 groups per round and save policies at 30/60/90/120 wall-clock minutes')
        parser.add_argument('--final-eval-only', action='store_true',
                            help='Keep intermediate weights and evaluate only the final checkpoint')
        parser.add_argument('--evaluate-from', metavar='EXPERIMENT',
                            help='Evaluate the saved final checkpoint of a completed training run')
        parser.add_argument('--temperature-train', type=float,
                            help='Override rollout.sampling_params.temperature_train')
        parser.add_argument('--update-epoch', type=int,
                            help='Override algorithm.update_epoch')
        parser.add_argument('--fix-carry-chunk-reward', action='store_true',
                            help='Mask post-done sub-step rewards and align terminal reward with auto_reset done[:, -1]')
        parser.add_argument('--total-num-envs', type=int,
                            help='Override env.train.total_num_envs and scale actor.global_batch_size proportionally')
        parser.add_argument('--clip-grad', type=float,
                            help='Override actor.optim.clip_grad')
        parser.add_argument('--clip-ratio-high', type=float,
                            help='Override algorithm.clip_ratio_high')
        parser.add_argument('--use-fp32-master-params', action='store_true',
                            help='Enable FP32MasterAdamW (actor.optim.use_fp32_master_params=true)')
        parser.add_argument('--lr-scheduler', choices=('constant', 'cosine', 'openpi_cosine'),
                            help='Override actor.optim.lr_scheduler')
        parser.add_argument('--lr-warmup-steps', type=int,
                            help='Override actor.optim.lr_warmup_steps (defaults lr_scheduler to constant)')
        parser.add_argument('--recompute-logprobs', action='store_true',
                            help='Enable algorithm.recompute_logprobs=true in sync224full to log rollout/actor logprob gap')
        parser.add_argument('--weight-syncer', choices=('patch', 'bucket'),
                            help='Override weight_syncer transport (patch or bucket)')
        parser.add_argument('--eval-batch-size', type=int, default=1,
                            help='Batched parallel env count per GPU during frozen RLinf evaluation')
        opts = parser.parse_args(sys.argv[2:])
        require((os.getuid(), socket.gethostname()) == (1004, 'h20-xyff52ab-0001') and
                (HOME / '.owner').read_text() == 'WEAVER server catalog v1\n', 'Unexpected RLinf training server')
        from weaver_run.reference_site.rlinf_spatial10_run import RLINF_COMMIT
        with (EXPERIMENTS / '.launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = submit(
                sys.modules[__name__],
                opts.label,
                mode=opts.mode,
                rlinf_commit=RLINF_COMMIT,
                check_only=opts.check_only,
                speed_sweep_dir=opts.speed_sweep_dir,
                official_source=opts.official_source, official_step=opts.official_step,
                lr=opts.lr,
                value_lr=opts.value_lr,
                critic_warmup_steps=opts.critic_warmup_steps,
                staleness_threshold=opts.staleness_threshold,
                target_env_steps=opts.target_env_steps,
                save_interval=opts.save_interval, native_recipe=opts.native_recipe,
                training_seed=opts.training_seed, match_generated_actions=opts.match_generated_actions,
                temperature_train=opts.temperature_train, update_epoch=opts.update_epoch,
                fix_carry_chunk_reward=opts.fix_carry_chunk_reward,
                total_num_envs=opts.total_num_envs, clip_grad=opts.clip_grad,
                clip_ratio_high=opts.clip_ratio_high,
                use_fp32_master_params=opts.use_fp32_master_params,
                lr_scheduler=opts.lr_scheduler, lr_warmup_steps=opts.lr_warmup_steps,
                recompute_logprobs=opts.recompute_logprobs, weight_syncer=opts.weight_syncer,
                final_eval_only=opts.final_eval_only, evaluate_from=opts.evaluate_from, grpo_p0=opts.grpo_p0,
                grpo_wallclock_g16=opts.grpo_wallclock_g16,
                eval_batch_size=opts.eval_batch_size,
                source_commit=opts.source_commit,
                task_ids=opts.task_ids, system_arm=opts.system_arm,
            )
        print(json.dumps(result, indent=2))
        return
    if len(sys.argv)>1 and sys.argv[1]=='legacy-baseline':
        sys.path.insert(0,str(CHECKOUT))
        from weaver_run.reference_site.legacy_baseline import main as legacy_main
        legacy_main(sys.argv[2:])
        return
    if len(sys.argv)>1 and sys.argv[1]=='view':
        p=argparse.ArgumentParser(prog='./run.sh view',description='CPU-only read-only three-view dashboard')
        p.add_argument('--id',dest='label')
        p.add_argument('--root',type=Path)
        p.add_argument('--port',type=int,default=8765)
        opts=p.parse_args(sys.argv[2:])
        label=opts.label or (latest() if opts.root is None else None)
        require(opts.root is not None or (label and LABEL.fullmatch(label)),'Choose an existing experiment with --id or --root')
        sys.path.insert(0,str(CHECKOUT/'weaver_run/engine'))
        from visualization import serve
        serve(opts.root or EXPERIMENTS/label,opts.port)
        return
    if len(sys.argv)>1 and sys.argv[1] in ('diagnose','diagnose-status','diagnose-rm','diagnose-rm-status','diagnose-fp8-kl','diagnose-fp8-kl-status'):
        p=argparse.ArgumentParser(prog='./run.sh '+sys.argv[1]);p.add_argument('--id',dest='label')
        if sys.argv[1]=='diagnose-fp8-kl':
            p.add_argument('--reuse-panels',dest='reuse_panels_dir')
            p.add_argument('--reuse-replay',dest='reuse_replay_dir')
            p.add_argument('--model-free-parity', action='store_true',
                           help='Check real same-weight H2D/MLP parity on four frozen EGL inputs')
        opts=p.parse_args(sys.argv[2:])
        require((os.getuid(),socket.gethostname())==(1004,'h20-xyff52ab-0001') and
                (HOME/'.owner').read_text()=='WEAVER server catalog v1\n','Unexpected diagnostic server')
        sys.path.insert(0,str(CHECKOUT))
        if sys.argv[1].startswith('diagnose-fp8-kl'):
            from weaver_run.diagnostics.fp8_kl_queue import submit
            extra_kwargs={
                'reuse_panels_dir': getattr(opts,'reuse_panels_dir',None),
                'reuse_replay_dir': getattr(opts,'reuse_replay_dir',None),
                'model_free_parity': getattr(opts,'model_free_parity',False),
            }
        elif sys.argv[1].startswith('diagnose-rm'):
            from weaver_run.diagnostics.rm_probe import submit
            extra_kwargs={}
        else:
            from weaver_run.diagnostics.queue_panel import submit
            extra_kwargs={}
        with (EXPERIMENTS/'.launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            print(json.dumps(submit(sys.modules[__name__],opts.label,status=sys.argv[1].endswith('-status'),**extra_kwargs),indent=2))
        return
    p=argparse.ArgumentParser(prog="./run.sh",description="WEAVER GPU4–7 | 无参数启动 restore；check 只做 CPU 验收",
        epilog="./run.sh  |  ./run.sh list  |  ./run.sh check restore  |  ./run.sh original --id trial01  |  ./run.sh status  |  ./run.sh stop")
    p.add_argument("args",nargs="*",metavar="动作或配置")
    p.add_argument("--id",dest="label",help="自定义实验名；重试时使用相同名字")
    p.add_argument("--spatial-comparison",action="store_true")
    from reference_site.rlinf_counters.paper_task_subset import parse_task_ids
    p.add_argument("--train-task-ids", type=parse_task_ids, help="Three Spatial task IDs from the original 10-task namespace")
    p.add_argument("--policy-action-budget", type=int, help="Stop at this many executed policy actions")
    p.add_argument("--training-seed", type=int, help="Spatial training RNG root; evaluation and public policy initialization stay fixed")
    p.add_argument("--spatial-short-run",action="store_true",
                   help="普通短测稳态 720 秒，硬上限 1680 秒。十任务 --early-refill shadow/limited/first-two 稳态 1080 秒，硬上限 2040 秒。")
    p.add_argument("--spatial-startup-probe",action="store_true",help="Replay the throughput recipe through its P2 publication")
    p.add_argument("--model-free-opt", choices=("throughput", "memory"),
                   help="Enable ModelFree optimizations; memory also recomputes selected MLP activations")
    p.add_argument("--model-free",action="store_true")
    p.add_argument("--num-eval-workers",type=int)
    p.add_argument("--batch-autotune",action="store_true")
    p.add_argument("--trajectory-jit",action="store_true")
    from launch import add_rollout_arguments, rollout_options, add_real_sampling_argument, real_sampling_options, add_fixed_validation_arguments, fixed_validation_options, fixed_validation_overrides, batch_autotune_options, trajectory_jit_options
    add_rollout_arguments(p)
    add_real_sampling_argument(p)
    p.add_argument("--source-commit", help="Replay a published ancestor of the maintained branch (start only)")
    p.add_argument("--evaluation-modes", choices=("greedy", "greedy,stochastic"), default="greedy,stochastic")
    p.add_argument('--eval-workers-per-gpu', type=int, choices=(1, 2, 4, 6, 8),
                   help='每卡评测进程数。6 仅用于 T5/T7/T8 完整训练各档双模式 no_cudnn_sdp 评测。')
    add_fixed_validation_arguments(p)
    opts=p.parse_args()
    if opts.spatial_startup_probe:
        opts.spatial_short_run = True
    rollout = rollout_options(opts.model_free, opts.real_workers, opts.no_micro_cache_trim,
                              opts.rollout_inventory_gate, real_episodes_per_minute=opts.real_episodes_per_minute, trainer_mps_percent=opts.trainer_mps_percent, all_spatial_tasks=opts.all_spatial_tasks, trainer_compile=opts.trainer_compile, compile_action_inference=opts.compile_action_inference, fp8_base_linear=opts.fp8_base_linear, fp8_bf16_forward=opts.fp8_bf16_forward,
                              jit_train_micro=opts.jit_train_micro, distributed_deferred_forward_vote=opts.distributed_deferred_forward_vote,
                              policy_backend=opts.policy_backend, flat_ipc_weights=opts.flat_ipc_weights,
                              trainer_yield_gate=opts.trainer_yield_gate,
                              trainer_yield_control=opts.trainer_yield_control, early_refill=opts.early_refill,
                              policy_lr_decay_steps=opts.policy_lr_decay_steps, policy_lr_min_ratio=opts.policy_lr_min_ratio,
                              freeze_vit=opts.freeze_vit, lm_head_adam_eps=opts.lm_head_adam_eps,
                              benchmark=opts.benchmark, train_task_id=opts.train_task_id, real_env_step_budget=opts.real_env_step_budget,
                              pretrained_policy=opts.pretrained_policy, policy_train_start_step=opts.policy_train_start_step,
                              policy_lr=opts.policy_lr, value_lr=opts.value_lr, kl_coef=opts.kl_coef,
                              policy_warmup_steps=opts.policy_warmup_steps, value_warmup_steps=opts.value_warmup_steps,
                              max_policy_updates=opts.max_policy_updates, initial_weights=opts.initial_weights,
                              trajectory_jit=opts.trajectory_jit,
                              real_sampling=opts.real_sampling)
    batch_autotune_options(opts.model_free,opts.num_eval_workers,opts.batch_autotune)
    trajectory_jit_options(opts.model_free,opts.num_eval_workers,opts.batch_autotune,opts.trajectory_jit)
    real_sampling_options(opts.trajectory_jit, opts.real_sampling)
    validation=fixed_validation_options(opts.model_free,opts.num_eval_workers,fixed_validation_overrides(opts),all_spatial_tasks=opts.all_spatial_tasks,real_sampling=opts.real_sampling)
    args=opts.args.copy()
    action=args.pop(0) if args and args[0] in ("list","check","start","status","stop") else "start"
    if opts.eval_workers_per_gpu not in (None, 1) and action not in ('start', 'check'):
        p.error("--eval-workers-per-gpu applies to start/check")
    if opts.source_commit and action != "start":
        p.error("--source-commit applies to start only")
    profile=args.pop(0) if args else "restore"
    profile="restore" if profile=="original" else profile
    if action=="check" and profile not in PROFILES and profile!="all":
        os.execv(PYTHON,[PYTHON,"-I","-B",str(LEGACY_CLI),*sys.argv[1:]])
    if args or (profile not in PROFILES and not (action=="check" and profile=="all")):
        p.error("未知配置或多余参数，使用 ./run.sh list")
    if action in ("list","status","stop") and len(opts.args)>1:
        p.error("使用 --id 选择实验")
    if opts.label and (action in ("list","check") or not LABEL.fullmatch(opts.label)):
        p.error("此处不接受该实验名")
    require(action in ("start","check") or (not opts.model_free and opts.num_eval_workers is None and not opts.batch_autotune),"Training mode options are only for start/check")
    if action=="list":
        for name,s in PROFILES.items():
            print(f"{name:12} {s['description']}")
        return
    require((os.getuid(),socket.gethostname())==(1004,"h20-xyff52ab-0001") and
            HOME.resolve()==HOME and (HOME/".owner").read_text()=="WEAVER server catalog v1\n","服务器工作区身份不符")
    EXPERIMENTS.mkdir(mode=0o700,exist_ok=True)
    require(EXPERIMENTS.resolve()==EXPERIMENTS and EXPERIMENTS.stat().st_uid==1004,"实验目录身份不符")
    if action=="check":
        for name in (PROFILES if profile=="all" else [profile]):
            print(json.dumps(offline_check(name,model_free=opts.model_free,num_eval_workers=opts.num_eval_workers,fixed_validation=validation,batch_autotune=opts.batch_autotune,trajectory_jit=opts.trajectory_jit,real_sampling=opts.real_sampling,evaluation_modes=opts.evaluation_modes,eval_workers_per_gpu=opts.eval_workers_per_gpu,spatial_comparison=opts.spatial_comparison,spatial_short_run=opts.spatial_short_run,spatial_startup_probe=opts.spatial_startup_probe, model_free_opt=opts.model_free_opt,training_seed=opts.training_seed,train_task_ids=opts.train_task_ids,policy_action_budget=opts.policy_action_budget,**rollout),ensure_ascii=False),flush=True)
        return
    if action=="start":
        with (EXPERIMENTS/".launch.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            result=start(profile,opts.label,source_commit=opts.source_commit,model_free=opts.model_free,num_eval_workers=opts.num_eval_workers,fixed_validation=validation,batch_autotune=opts.batch_autotune,trajectory_jit=opts.trajectory_jit,real_sampling=opts.real_sampling,evaluation_modes=opts.evaluation_modes,eval_workers_per_gpu=opts.eval_workers_per_gpu,spatial_comparison=opts.spatial_comparison,spatial_short_run=opts.spatial_short_run,spatial_startup_probe=opts.spatial_startup_probe, model_free_opt=opts.model_free_opt,training_seed=opts.training_seed,train_task_ids=opts.train_task_ids,policy_action_budget=opts.policy_action_budget,**rollout)
    else:
        label=opts.label or latest()
        if not label and action=="status":
            result={"state":"该入口尚无提交记录"}
        else:
            require(bool(label),"没有可停止的训练")
            r=recorded(label)
            if not r.get("git_commit"):
                os.execv(PYTHON,[PYTHON,"-I","-B",str(LEGACY_CLI),action,"--id",label])
            runtime=runtime_for(r["git_commit"], r.get("spatial_comparison", False))
            if action=="stop" and CHECKOUT!=runtime:
                pinned=runtime/"weaver_run/reference_site/cli.py"
                revision(runtime,r["git_commit"])
                os.execv(PYTHON,[PYTHON,"-I","-B",str(pinned),action,"--id",label])
            j=lookup(r["job"]["submission_id"])
            result=stop(r,j) if action=="stop" else summary(r,j)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        sys.exit(f"run.sh: {error}")
