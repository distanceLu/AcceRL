"""Run the real parser, host-specific checks and a CPU reset for each requested task."""
import hashlib
import json
import os
from pathlib import Path
import sys

from launch import (ENGINE, RECIPE, ROOT, expand, settings,
                    fixed_validation_options, fixed_validation_overrides, batch_autotune_options)

import train
import torch
from libero.libero import benchmark
from rl import actor_critic_model_discrete
from rl.libero_env import LiberoEnvWrapper
from initial_state_env import reset_with_initial_state, set_real_training_action_horizon
from policy_joint_batch_mode import verify_installed_sources
from cost_scheduler_runtime import load_settings
from evaluation_threshold import resolve_online_evaluation


def main():
    assert Path(train.__file__).resolve()==ENGINE/"train.py"
    assert Path(actor_critic_model_discrete.__file__).resolve()==ROOT/"rl/actor_critic_model_discrete.py"
    assert hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest()==json.loads((RECIPE/"reference.json").read_bytes())["libero_benchmark_sha256"], "LIBERO differs. Run ./run.sh setup or use the pinned LIBERO checkout and patch."
    if os.environ.get('ACCERL_POLICY_BACKEND', 'zero2') != 'ddp':
        verify_installed_sources()
    before=os.environ["CUDA_VISIBLE_DEVICES"]
    args=train.parse_args()
    if not args.model_free:
        import ctrl_world.config
        assert Path(ctrl_world.config.__file__).resolve()==ROOT/"weaver_run/vendor/ctrl/ctrl_world/config.py"
    os.environ["CUDA_VISIBLE_DEVICES"]=before
    work=Path(os.environ["ACCERL_EXPERIMENT_ROOT"])
    from libero_benchmark import DEFAULT_BENCHMARK, benchmark_spec, policy_recipe
    benchmark_name = args.benchmark
    spec = benchmark_spec(benchmark_name)
    pretrained_policy = os.environ.get('ACCERL_PRETRAINED_POLICY', 'default')
    recipe = policy_recipe(benchmark_name, pretrained_policy)
    host = settings()
    expected=expand(json.loads((RECIPE/"parsed-args.json").read_bytes()),
                    dict(host,ids=os.environ["ACCERL_ALLOCATED_GPU_IDS"],checkpoints=str(work/"checkpoints"),
                         world=str(work/"world.json"),pipeline=os.environ["ACCERL_PIPELINE_CONFIG"],
                         agent=str(ROOT/"envs/config/agent.yaml"),trainer=str(ROOT/"envs/config/trainer.yaml")))
    expected['model_free']=args.model_free
    if args.model_free:
        workers=int(os.environ.get('ACCERL_MODEL_FREE_REAL_WORKERS', 4))
        expected.update(num_rollout_workers=workers,num_ctrl_inference_actors=0,num_reward_inference_actors=0,
                        ctrl_eval_interval=0,world_backend_config=None)
    count=int(os.environ.get('ACCERL_NUM_EVAL_WORKERS',0 if args.model_free else 3))
    tuning=os.environ.get('ACCERL_BATCH_AUTOTUNE','0')
    if tuning not in ('0','1'):
        raise ValueError('ACCERL_BATCH_AUTOTUNE must be 0 or 1')
    expected['batch_autotune']=batch_autotune_options(args.model_free,count,tuning=='1')
    compile_actions = os.environ.get('ACCERL_COMPILE_ACTION_INFERENCE', '0')
    if compile_actions not in ('0', '1'):
        raise ValueError('ACCERL_COMPILE_ACTION_INFERENCE must be 0 or 1')
    if compile_actions == '1' and not (args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'
                                       and callable(getattr(torch.cuda, 'CUDAGraph', None))):
        raise ValueError('Compiled action inference requires model-free trajectory JIT and torch.cuda.CUDAGraph')
    fp8_base = os.environ.get('ACCERL_FP8_BASE_LINEAR', '0')
    if fp8_base not in ('0', '1'):
        raise ValueError('ACCERL_FP8_BASE_LINEAR must be 0 or 1')
    if fp8_base == '1' and not (args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'
                                and callable(getattr(torch, '_scaled_mm', None))
                                and hasattr(torch, 'float8_e4m3fn')):
        raise ValueError('Frozen-base FP8 requires model-free trajectory JIT, torch._scaled_mm, and torch.float8_e4m3fn')
    fp8_bf16_fwd = os.environ.get('ACCERL_FP8_BF16_FORWARD', '0')
    if fp8_bf16_fwd not in ('0', '1'):
        raise ValueError('ACCERL_FP8_BF16_FORWARD must be 0 or 1')
    if fp8_bf16_fwd == '1' and fp8_base != '1':
        raise ValueError('ACCERL_FP8_BF16_FORWARD=1 requires ACCERL_FP8_BASE_LINEAR=1')
    jit_micro = os.environ.get('ACCERL_JIT_TRAIN_MICRO')
    if jit_micro not in (None, ''):
        if not (args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'):
            raise ValueError('ACCERL_JIT_TRAIN_MICRO requires model-free trajectory JIT')
        if jit_micro not in ('16', '24', '36', '48'):
            raise ValueError('ACCERL_JIT_TRAIN_MICRO must be 16, 24, 36, or 48')
    dist_deferred = os.environ.get('ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE', '0')
    if dist_deferred not in ('0', '1'):
        raise ValueError('ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE must be 0 or 1')
    if dist_deferred == '1' and not (
            args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'
            and os.environ.get('ACCERL_FAST_JIT_BOUNDARIES') == '1'):
        raise ValueError('ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE=1 requires model-free trajectory JIT with fast JIT boundaries')
    policy_backend = os.environ.get('ACCERL_POLICY_BACKEND', 'zero2')
    if policy_backend not in ('zero2', 'ddp'):
        raise ValueError('ACCERL_POLICY_BACKEND must be zero2 or ddp')
    if policy_backend == 'ddp' and not (args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'):
        raise ValueError('ACCERL_POLICY_BACKEND=ddp requires model-free trajectory JIT')
    flat_ipc = os.environ.get('ACCERL_FLAT_IPC_WEIGHTS', '0')
    if flat_ipc not in ('0', '1'):
        raise ValueError('ACCERL_FLAT_IPC_WEIGHTS must be 0 or 1')
    if flat_ipc == '1' and not (
            args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'
            and os.environ.get('ACCERL_FAST_JIT_BOUNDARIES') == '1'):
        raise ValueError('ACCERL_FLAT_IPC_WEIGHTS=1 requires model-free trajectory JIT with fast JIT boundaries')
    flat_audit = os.environ.get('ACCERL_FLAT_IPC_AUDIT_EVERY')
    if flat_audit not in (None, '') and int(flat_audit) < 0:
        raise ValueError('ACCERL_FLAT_IPC_AUDIT_EVERY must be a nonnegative integer')
    trainer_yield = os.environ.get('ACCERL_TRAINER_YIELD_GATE', '0')
    if trainer_yield not in ('0', '1'):
        raise ValueError('ACCERL_TRAINER_YIELD_GATE must be 0 or 1')
    if trainer_yield == '1' and not (
            args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'):
        raise ValueError('ACCERL_TRAINER_YIELD_GATE=1 requires model-free trajectory JIT')
    control = os.environ.get('ACCERL_TRAINER_YIELD_CONTROL')
    if control is not None and not (
            control in ('fixed', 'threshold', 'forecast', 'forecast-shadow') and trainer_yield == '0' and jit_micro == '24'
            and os.environ.get('ACCERL_ROLLOUT_INVENTORY_GATE') == '1'):
        raise ValueError('Trainer yield controls require m24 with only the rollout inventory gate')
    decay_steps = os.environ.get('ACCERL_POLICY_LR_DECAY_STEPS')
    if decay_steps not in (None, ''):
        if not args.model_free or int(decay_steps) <= args.policy_train_start_step:
            raise ValueError('ACCERL_POLICY_LR_DECAY_STEPS requires model-free and must exceed policy_train_start_step')
    min_ratio = os.environ.get('ACCERL_POLICY_LR_MIN_RATIO')
    if min_ratio not in (None, ''):
        ratio = float(min_ratio)
        if not args.model_free or decay_steps in (None, '') or not (0.0 <= ratio <= 1.0):
            raise ValueError('ACCERL_POLICY_LR_MIN_RATIO must be in [0, 1] and requires ACCERL_POLICY_LR_DECAY_STEPS')
    freeze_vit = os.environ.get('ACCERL_FREEZE_VIT', '0')
    if freeze_vit not in ('0', '1'):
        raise ValueError('ACCERL_FREEZE_VIT must be 0 or 1')
    if freeze_vit == '1' and not (args.model_free and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'):
        raise ValueError('ACCERL_FREEZE_VIT=1 requires model-free trajectory JIT')
    lm_head_eps = os.environ.get('ACCERL_LM_HEAD_ADAM_EPS')
    if lm_head_eps not in (None, ''):
        if not args.model_free or float(lm_head_eps) <= 0.0:
            raise ValueError('ACCERL_LM_HEAD_ADAM_EPS must be positive and requires model-free')
    if args.model_free or count!=3:
        expected.update(num_eval_workers=count,eval_inference_replicas=','.join(map(str,range(count))))
    if args.model_free:
        if recipe['uses_legacy_spatial_default']:
            expected['exp_name']=f'OpenVLA_ModelFree_Real{workers}_Imag0_Eval{count}_Budget1M_Manual_gpu47_fresh'
        else:
            exp_name = (
                f'OpenVLA_ModelFree_{benchmark_name}_{pretrained_policy}_Real{workers}_Imag0_Eval{count}_Manual_gpu47_fresh'
                if benchmark_name == DEFAULT_BENCHMARK else
                f'OpenVLA_ModelFree_{benchmark_name}_Real{workers}_Imag0_Eval{count}_Manual_gpu47_fresh'
            )
            expected.update(
                benchmark=benchmark_name,
                num_images_in_input=recipe['num_images_in_input'],
                pretrained_checkpoint=host[recipe['asset_key']],
                checkpoint2=None if not recipe['uses_distilled_checkpoint2'] else expected.get('checkpoint2'),
                replay_capacity=spec['default_replay_capacity'],
                exp_name=exp_name,
            )
        if os.environ.get('ACCERL_POLICY_TRAIN_START_STEP'):
            expected['policy_train_start_step'] = int(os.environ['ACCERL_POLICY_TRAIN_START_STEP'])
        if os.environ.get('ACCERL_POLICY_LR'):
            expected['policy_lr'] = float(os.environ['ACCERL_POLICY_LR'])
        if os.environ.get('ACCERL_VALUE_LR'):
            expected['value_lr'] = float(os.environ['ACCERL_VALUE_LR'])
        if os.environ.get('ACCERL_KL_COEF'):
            expected['kl_coef'] = float(os.environ['ACCERL_KL_COEF'])
        if os.environ.get('ACCERL_POLICY_WARMUP_STEPS'):
            expected['policy_warmup_steps'] = int(os.environ['ACCERL_POLICY_WARMUP_STEPS'])
        if os.environ.get('ACCERL_VALUE_WARMUP_STEPS'):
            expected['value_warmup_steps'] = int(os.environ['ACCERL_VALUE_WARMUP_STEPS'])
        validation = fixed_validation_options(True, count, fixed_validation_overrides(args),
                                              all_spatial_tasks=(os.environ.get('ACCERL_ALL_SPATIAL_TASKS','0')=='1'),
                                              real_sampling=os.environ.get('ACCERL_REAL_SAMPLING','chunks'))
        expected.update({'fixed_validation_' + key: value for key, value in validation.items()})
    diff={k:[expected.get(k),vars(args).get(k)] for k in expected.keys()|vars(args).keys() if expected.get(k)!=vars(args).get(k)}
    if diff:
        raise ValueError("Command differs from the observed training run: "+json.dumps(diff))
    online_eval = resolve_online_evaluation(args.num_eval_workers, args.num_inference_actors,
        args.eval_inference_replicas, os.environ.get('ACCERL_EVAL_MIN_EPISODES'))
    if args.model_free:
        assert load_settings()['enabled'] is False
    else:
        assert load_settings()["training_gangs"]==1
    all_spatial_tasks = os.environ.get('ACCERL_ALL_SPATIAL_TASKS','0')
    if all_spatial_tasks not in ('0','1') or (all_spatial_tasks=='1' and not args.model_free):
        raise ValueError('Unexpected LIBERO task scope')
    task_ids = list(range(10)) if all_spatial_tasks=='1' else [0]
    refill = os.environ.get('ACCERL_EARLY_REFILL', 'off')
    if refill != 'off' and not (
            refill in ('shadow', 'limited', 'first-two') and all_spatial_tasks == '1' and benchmark_name == 'libero_spatial'
            and os.environ.get('ACCERL_POLICY_ACTION_BUDGET') and os.environ.get('ACCERL_TRAJECTORY_JIT') == '1'
            and os.environ.get('ACCERL_ROLLOUT_INVENTORY_GATE') == '1' and trainer_yield == '0' and control is None):
        raise ValueError('Early refill requires gated ten-task Spatial training without trainer yields')
    expected_horizon = spec['benchmark_action_horizon']
    if all_spatial_tasks=='1':
        assert benchmark.get_benchmark_dict()[benchmark_name]().n_tasks == len(task_ids)
        pipeline = json.loads(Path(os.environ['ACCERL_PIPELINE_CONFIG']).read_bytes())
        horizons = pipeline['real_training_action_horizons_by_task']
        if pipeline.get('train_task_ids') is not None:
            if refill != 'off':
                raise ValueError('Early refill cannot run on a task subset')
            from libero_benchmark import spatial_training_subset
            assert benchmark_name == 'libero_spatial' and os.environ.get('ACCERL_POLICY_ACTION_BUDGET')
            task_ids = list(spatial_training_subset(pipeline['train_task_ids']))
        if os.environ.get('ACCERL_POLICY_ACTION_BUDGET'):
            from spatial_action_comparison import mapped_engine
            mapped_engine()
            assert benchmark_name == 'libero_spatial' and horizons == [220] * 10
        else:
            assert horizons == list(spec['all_tasks_training_horizons'])
    for task_id in task_ids:
        env=LiberoEnvWrapper(benchmark_name=benchmark_name,task_id=task_id,image_size=224,render_mode="rgb_array")
        try:
            assert len(env.initial_states)==50
            limit = expected_horizon
            if all_spatial_tasks=='1':
                limit = horizons[task_id]
                set_real_training_action_horizon(env, limit)
            obs,info=reset_with_initial_state(env,41,1997714015,limit)
            if all_spatial_tasks=='1':
                assert info['task_action_horizon'] == info['budget_action_limit'] == limit
                assert info['benchmark_action_horizon'] == expected_horizon
            if benchmark_name == 'libero_spatial' and task_id == 0:
                assert info["initial_state_hash"]=="059790d8e9594cc2ca835e58010a4eb0ce4130ae459511df4162e5dcbc52f7f3"
            assert obs["full_image"].shape==obs["wrist_image"].shape==(224,224,3)
        finally:
            env.close()
    assert not torch.cuda.is_initialized()
    print(json.dumps({"parsed_arguments_matched":len(expected),"libero_initial_states":50*len(task_ids),
                      "libero_task_ids":task_ids,
                      "cuda_initialized":False,"online_evaluation":online_eval}))


if __name__=="__main__":
    main()
