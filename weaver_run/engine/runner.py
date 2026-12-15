"""Trainable Policy and native WEAVER/Reward-head bundle until user stop."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'weaver_run'))
from git_version import revision
SOURCE = Path(__file__).resolve().parent
import gpu47_safety as safe
from deadline_guard import guard_decision
from world_backend_audit import validate_world_zero2_receipts
from policy_batch_receipts import validate_policy_batch_modes_from_db
DEADLINE_UNIX = None  # Compatibility metadata only; never a wall-clock stop.
TZ = dt.timezone(dt.timedelta(hours=8))
TERMINAL = {'completed', 'failed', 'stopped_by_user', 'completed_automatically'}


def stamp():
    return dt.datetime.now(TZ).isoformat(timespec='seconds')


def load(data):
    from candidate_paths import validate_candidate_state
    return validate_candidate_state(data, json.loads((data / 'runnerstatus.json').read_text()), root=safe.MASTER)


def measurement_configuration(active_kinds=('policy', 'ctrl', 'reward')):
    return {'nsight_collection': False,
            'nsight_capture': {'nvtx_enabled': False, 'policy_steps': [],
                'state': 'disabled_for_ipc_validation', 'actual_enabled': False},
            'hardware_metrics': {'enabled': False, 'status': 'not_collected_permission_restricted',
                                 'sm_active': None, 'occupancy': None},
            'weight_transports': {kind: 'cpu_ray' if kind == 'reward' else 'cuda_ipc' for kind in active_kinds},
            'ray_object_store_bytes': 328 * 1024**3}



COST_SCHEDULER_PROFILE = '03_adaptive'
COST_SCHEDULER_RELATIVE = '../recipe/cost_scheduler_config.json'


def cost_scheduler_launch_configuration(path=None):
    """Explicit, frozen profile admission; inherited environment is not authority."""
    if path is None:
        return None  # Preserve the legacy caller's disabled scheduler behavior.
    candidate = Path(path)
    expected = (SOURCE / COST_SCHEDULER_RELATIVE).resolve()
    if (not candidate.is_absolute() or candidate != expected or candidate.is_symlink()
            or candidate.resolve() != expected or expected.is_symlink()):
        raise ValueError('Cost scheduler requires the exact frozen adaptive profile path')
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    from cost_scheduler_runtime import load_settings
    settings = load_settings(candidate)
    if any(settings.get(key) is not True for key in ('enabled', 'macro_enabled', 'allow_probe')):
        raise ValueError('Cost scheduler adaptive execution must be enabled')
    return {'profile': COST_SCHEDULER_PROFILE, 'source_path': str(expected),
            'source_sha256': digest, 'settings': settings}


def freeze_cost_scheduler_configuration(data, configuration):
    if configuration is None:
        return None
    if cost_scheduler_launch_configuration(configuration['source_path']) != configuration:
        raise ValueError('Cost scheduler launch configuration changed before freezing')
    path = data / 'cost_scheduler_config.json'
    with path.open('xb') as handle:
        handle.write(Path(configuration['source_path']).read_bytes())
    path.chmod(0o444)
    return dict(configuration, configuration_path=str(path),
                configuration_sha256=configuration['source_sha256'])


def cost_scheduler_environment_configuration(state, data):
    configuration = state.get('cost_scheduler')
    if configuration is None:
        return {}
    expected = data / 'cost_scheduler_config.json'
    if (configuration.get('profile') != COST_SCHEDULER_PROFILE
            or configuration.get('configuration_path') != str(expected)
            or expected.is_symlink() or expected.resolve() != expected):
        raise ValueError('Persisted cost scheduler path/profile identity differs')
    digest = hashlib.sha256(expected.read_bytes()).hexdigest()
    if (digest != configuration.get('source_sha256')
            or digest != configuration.get('configuration_sha256')):
        raise ValueError('Persisted cost scheduler configuration SHA256 differs')
    original = cost_scheduler_launch_configuration(configuration.get('source_path'))
    if (original is None or original['settings'] != configuration.get('settings')
            or original['source_sha256'] != digest):
        raise ValueError('Persisted cost scheduler settings differ from frozen profile')
    return {'ACCERL_COST_SCHEDULER_CONFIG': str(expected)}


def _publication_version_from_sqlite(value):
    """Decode events.model_version TEXT without coercing malformed evidence.

    SQLite's declared TEXT affinity stores the writer's integer version as its
    canonical decimal string. Receipt validators continue to require an int;
    only this database read boundary accepts that exact storage representation.
    """
    if type(value) is int and value >= 0:
        return value
    if type(value) is str:
        import re
        if re.fullmatch(r'(?:0|[1-9][0-9]*)', value):
            return int(value)
    raise ValueError('SQLite publication model_version must be a canonical nonnegative integer')


def collect(data, state):
    from world_backends.runtime import service_plan_from_state
    plan = service_plan_from_state(state)
    result = {'run_id': state['run_id'], 'state': state['state'], 'updated': stamp(),
              'mode': state['mode'], 'training': {}, 'source': str(SOURCE),
              'until_manual_stop': True, 'deadline_unix': None,
              'stop_on_target': False, 'mps_active_thread_caps': state.get('mps_active_thread_caps')}
    result['model_free']=state.get('model_free',False)
    result['num_eval_workers']=state.get('num_eval_workers',3)
    result['fixed_validation_config']=state.get('fixed_validation_config')
    if 'model_free_success_target' in state:
        result['model_free_success_target'] = state['model_free_success_target']
    result['trajectory_jit']=state.get('trajectory_jit',False)
    result['real_sampling'] = state.get('real_sampling', 'chunks')
    if state.get('model_free'):
        result['all_spatial_tasks'] = state.get('all_spatial_tasks', False)
        if state.get('benchmark', 'libero_spatial') != 'libero_spatial':
            result['benchmark'] = state['benchmark']
        if state.get('train_task_id') is not None:
            result['train_task_id'] = state['train_task_id']
        if state.get('real_env_step_budget') is not None:
            result['real_env_step_budget'] = state['real_env_step_budget']
        result['real_workers'] = state.get('real_workers', 4)
        result['no_micro_cache_trim'] = state.get('no_micro_cache_trim', False)
        result['rollout_inventory_gate'] = state.get('rollout_inventory_gate', False)
        if state.get('trainer_yield_control') is not None:
            result['trainer_yield_control'] = state['trainer_yield_control']
        if state.get('early_refill', 'off') != 'off':
            result['early_refill'] = state['early_refill']
        result['real_episodes_per_minute'] = state.get('real_episodes_per_minute', 0.0)
        result['trainer_mps_percent'] = state.get('trainer_mps_percent', 100)
        if 'trainer_compile' in state:
            result['trainer_compile'] = state['trainer_compile']
        result['compile_action_inference'] = state.get('compile_action_inference', False)
        result['fp8_base_linear'] = state.get('fp8_base_linear', False)
        result['fp8_bf16_forward'] = state.get('fp8_bf16_forward', False)
        for key in ('policy_lr', 'value_lr', 'kl_coef', 'policy_warmup_steps', 'value_warmup_steps'):
            if state.get(key) is not None:
                result[key] = state[key]
    result['batch_autotune']=state.get('batch_autotune',False)
    activity=data/'training/fixed_validation_activity.json'
    if activity.exists():
        result['fixed_validation_activity']=json.loads(activity.read_text())
    result['policy_batch_schedule']=state.get('policy_batch_schedule',{'ordinary_micro_GAS':[8,18],'joint_micro_GAS':[4,36],
                                    'joint_interval':5,'global_batch':576,'local_batch':144})
    policy_warmup = state.get('policy_warmup_steps')
    value_warmup = state.get('value_warmup_steps')
    result['warmup_steps']={kind: value for kind, value in {
                                'policy': 100 if policy_warmup is None else policy_warmup,
                                'value': 100 if value_warmup is None else value_warmup,
                                'ctrl': 20, 'reward': 20}.items()
                            if kind == 'value' or kind in plan.active_kinds}
    result['service_plan'] = plan.to_dict()
    result['world_backend_config'] = state.get('world_backend_config', {})
    result['cost_scheduler'] = state.get('cost_scheduler')
    result.update(measurement_configuration(plan.active_kinds))
    result['measurement_injection_verified'] = state.get('measurement_injection_verified', False)
    result['nsight_capture']['actual_enabled'] = result['measurement_injection_verified']
    if state.get('measurement_configuration_error'):
        result['measurement_configuration_error'] = state['measurement_configuration_error']
    db = data / 'training/collection.sqlite'
    if not db.exists():
        return result
    c = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=2)
    c.row_factory = sqlite3.Row
    c.execute('pragma query_only=on')
    if not c.execute("select 1 from sqlite_master where type='table' and name='events'").fetchone():
        c.close()
        return result  # NVML sampler creates its tables before model telemetry.
    c.set_progress_handler(lambda: int(time.monotonic() - begin > 12), 10000)
    begin = time.monotonic()
    try:
        result['training'] = safe.rank_updates(c, state['run_id'])
        for disabled in set(('policy', 'ctrl', 'reward')) - set(plan.active_kinds):
            inactive = result['training'].pop(disabled, {})
            if inactive.get('global_updates', 0) or any(
                    row.get('latest_ns') is not None or row.get('engine_global_steps', 0)
                    or row.get('successful_updates', 0) for row in inactive.get('ranks', {}).values()):
                raise RuntimeError('Disabled '+disabled+' emitted training receipts')
        result['placements'] = safe.placement_evidence(c, state['run_id'], service_plan=plan.to_dict())
        mode_rows = c.execute('SELECT run_id,ts_ns,actor,actor_id,pid,details_json FROM events '
            'WHERE run_id=? AND workload IS NULL AND kind=? ORDER BY ts_ns DESC,id DESC LIMIT 80',
            (state['run_id'], 'policy_batch_mode')).fetchall()
        result['policy_batch_modes_recent'] = [{key:row[key] for key in ('run_id','ts_ns','actor','actor_id','pid')} |
            {'details':json.loads(row['details_json'])} for row in mode_rows]
        result['policy_batch_modes_recent_scope'] = 'latest80 events only; final validation separately streams the complete run'
        for kind in ['fsdp_sharding_verified', 'synchronized_epoch_completed', 'evaluation_threshold',
                     'experiment_completed', 'split_wm_cohort_validated', 'reward_features_only_enabled',
                     'reward_checkpointing_verified', 'world_memory_policy_verified', 'policy_zero2_verified', 'policy_ddp_verified', 'world_zero2_verified',
                     'weaver_frozen_verified', 'weaver_online_trainer_verified', 'weaver_online_publication_released']:
            rows = c.execute('select ts_ns,pid,actor_id,details_json from events where run_id=? and workload is null and kind=? order by ts_ns desc limit ?',
                             (state['run_id'], kind, 8 if kind == 'fsdp_sharding_verified' else 4 if kind in {'reward_features_only_enabled', 'reward_checkpointing_verified', 'world_memory_policy_verified', 'policy_zero2_verified', 'policy_ddp_verified', 'world_zero2_verified', 'weaver_frozen_verified', 'weaver_online_trainer_verified', 'weaver_online_publication_released'} else 1)).fetchall()
            result[kind] = [{'ts_ns': ts, 'pid': pid, 'actor_id': actor_id, 'details': json.loads(j)} for ts, pid, actor_id, j in rows]
        result['world_publication_committed'] = []
        publications = (c.execute('select ts_ns,pid,actor_id,model_version,details_json from events '
            'where run_id=? and workload is null and kind=? order by ts_ns desc,id desc limit 16',
            (state['run_id'], 'weight_publication_committed')).fetchall()
            if plan.backend == 'weaver' and plan.world_trainable
                and state.get('world_backend_config',{}).get('backend_options',{}).get('transport') == 'isolated_online_ddp' else [])
        for ts, pid, actor_id, version, raw in publications:
            details = json.loads(raw)
            if details.get('kind') == 'ctrl':
                result['world_publication_committed'] = [{'ts_ns': ts, 'pid': pid, 'actor_id': actor_id,
                    'model_version': _publication_version_from_sqlite(version), 'details': details}]
                break
        result['replay'] = [tuple(row) for row in c.execute('select replay,count(*),sum(resident),sum(policy_uses),sum(ctrl_uses),sum(reward_uses) from replay_samples where run_id=? group by replay',
                                     (state['run_id'],))]
        intervals = {}
        for kind in ['split_serial_phase_begin', 'split_serial_phase_end']:
            for ts, j in c.execute('select ts_ns,details_json from events where run_id=? and workload is null and kind=? order by ts_ns desc limit 300',
                                   (state['run_id'], kind)):
                v = json.loads(j)
                key = (v['policy_step'], v['model'], v['rank'])
                intervals.setdefault(key, {})[kind.rsplit('_', 1)[1]] = ts
        overlaps = []
        for step in sorted({k[0] for k in intervals if k[0] % 5 == 0}):
            for rank in range(4):
                parts = [intervals.get((step, model, rank), {}) for model in plan.active_kinds]
                if all('begin' in p and 'end' in p for p in parts):
                    overlaps.append({'step': step, 'rank': rank,
                        ('host_phase_triple_overlap_seconds' if len(plan.active_kinds) == 3 else 'host_phase_overlap_seconds'):
                            max(0, min(p['end'] for p in parts) - max(p['begin'] for p in parts)) / 1e9})
        result['concurrent_host_phases'] = overlaps
    finally:
        c.close()
    manifest = data / 'training/checkpoints/manifest.json'
    if manifest.exists():
        m = json.loads(manifest.read_text())
        result['checkpoint'] = {k: m[k] for k in ['reason', 'steps', 'world_size', 'weights_only']}
        if 'online_world' in m.get('metadata', {}):
            result['checkpoint']['online_world'] = m['metadata']['online_world']
        if 'model_free_success' in m.get('metadata', {}):
            result['checkpoint']['model_free_success'] = m['metadata']['model_free_success']
    return result


def report(data, state):
    from candidate_paths import validate_candidate_state
    validate_candidate_state(data, state, root=safe.MASTER)
    result = collect(data, state)
    safe.atomic_json(data/'reportstatus.json', result)
    lines = ['# GPU4–7 在线WEAVER及Policy/Reward长训', '',
             f'状态：{state["state"]}；更新：{stamp()}；run_id：`{state["run_id"]}`。',
             '全新Policy/Reward优化器及空Replay。Policy独立轮8/18、每第五轮4/36；Reward16/16；World冻结。',
             '只在用户明确要求后完整同步边界停止；没有固定时刻、15轮或85%停止。30000仅LR horizon，25完整epoch周期保存启用模型weights。',
             'Policy使用CUDA IPC，Reward保留CPU权重同步；保留两端CPU SHA校验。Ray Object Store容量328GiB。WEAVER固定3200步。',
             '预热：Policy100、Value100、Reward20，各按自身成功更新计数；峰值学习率及衰减尺度不变。World无在线优化器。',
             '记录请求ID/实际服务版本、真实episode及想象/GAE依赖DAG、Replay有序预留和实际micro曝光、成功更新及发布ACK。评估与训练数据分开；预留不等于消费，曝光不等于成功更新。',
             '本轮不采集Nsight或SM Active/Occupancy；阶段请求/批次/样本计数与端到端关联来自CPU遥测，不代表GPU资源份额。',
             '物理GPU4–7，既有MPS默认/server100%，无客户端计算配额。首更新120分钟、后续停滞60分钟、错误120秒；人工stop900秒保存宽限，不叠加窗口。',
             '失败或用户停止仅清退本轮UID/run_id/PID出生匹配进程；不自动重启，不改变MPS或其他GPU任务。', '',
             '```json', json.dumps(result, ensure_ascii=False, indent=2), '```']
    if result['service_plan']['backend'] != 'ctrl':
        plan = result['service_plan']
        external = 'reward' in plan['trainer_kinds']
        lines[0] = '# GPU4–7 World backend 候选运行记录'
        lines[3] = ('World backend='+plan['backend']+'；reward_provider='+plan['reward_provider']+
                    '；更新比例='+plan['logical_update_ratio']+'；GPU模型进程='+str(plan['expected_gpu_model_processes'])+'。')
        lines[4] = '仅在用户明确要求后完整同步边界停止；每25完整epoch保存实际启用模型的weights。'
        lines[5] = ('Policy和在线World/RM联合bundle使用CUDA IPC及四rank SHA/ACK/release；无外部Reward服务。'
            'WEAVER从已评估World微调3200步native权重初始化（该阶段RM冻结）；原生DDP4、micro4/GAS64/global1024，独立环境。')
        lines[6] = 'Policy100、Value100、World20预热。原生RM以真实LIBERO成功标签训练sigmoid/Brier分数，未经校准；想象仅按horizon终止。真实worker1、想象worker4；真实预算1000000步含reset settling。'
    if state.get('model_free'):
        real_workers = state.get('real_workers', 4)
        benchmark_name = state.get('benchmark', 'libero_spatial')
        budget_steps = state.get('pipeline_config', {}).get('real_env_step_budget', 1000000)
        from libero_benchmark import benchmark_spec, policy_recipe
        spec = benchmark_spec(benchmark_name)
        recipe = policy_recipe(benchmark_name, state.get('pretrained_policy', 'default'))
        eval_h = spec['benchmark_action_horizon']
        train_h = spec['single_task_training_horizon']
        img_desc = '单图像' if recipe['num_images_in_input'] == 1 else '双图像'
        lines[0]='# GPU4–7 Model-free Policy 训练记录'
        lines[3:7]=[f'Real{real_workers} / Imag0，Policy 四卡 ZeRO2 micro8/GAS18/global576；没有 World/Reward 模型。',
                    '每25次Policy更新保存weights；Policy100、Value100预热，使用真实环境奖励和当前Value GAE。',
                    '在线Eval workers='+str(state.get('num_eval_workers',0))+'；固定验证配置='+str(state.get('fixed_validation_config'))+'。',
                    f'基准{benchmark_name}，真实预算{budget_steps}步，训练{train_h}动作，评测{eval_h}动作；{img_desc}、无proprio、GIPO，cost scheduler关闭。']
        if state.get('batch_autotune'):
            lines[3]=f'Real{real_workers} / Imag0，Policy 四卡 ZeRO2 global576；前期按六更新窗口校准 refresh batch 与训练 micro/GAS，之后冻结。实际配置见 BatchAutotune 遥测。'
        if state.get('trajectory_jit'):
            jit_micro = state.get('jit_train_micro') or 16
            jit_gas = 144 // jit_micro
            backend_label = 'DDP+FusedAdamW' if state.get('policy_backend') == 'ddp' else 'ZeRO2'
            context = f'预热上下文微批2，稳态合并后缀至每批最多{jit_micro}' if state.get('no_micro_cache_trim') else '上下文微批2'
            lines[3]=f'Real{real_workers} / Imag0，Policy 四卡 {backend_label}，global 576；同轨迹集中，每卡144，训练微批{jit_micro}×{jit_gas}，{context}，优势使用EMA归一化。'
        target = state.get('model_free_success_target')
        if target:
            lines += ['', f"最近 {target['window_size']} 个有效真实训练回合首次达到 {target['window_successes']} 次成功即停止更新并保存。固定评测用于诊断，实际预算耗尽也会停止。"]
        else:
            lines += ['', '本次归档沿用当时的固定验证和预算判停规则。']
    for key in ('error', 'checkpoint_cpu_audit', 'sampled_gpu_peaks', 'cleanup'):
        if key in state:
            lines += ['', key+':', '```json', json.dumps(state[key], ensure_ascii=False, indent=2), '```']
    (data/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


def stop(data, reason):
    directory = data/'training'
    if not directory.is_dir():
        return
    state = load(data)
    flag = directory/'stop.flag'
    if flag.exists():
        prior = json.loads(flag.read_text())
        if prior.get('run_id') != state['run_id'] or prior.get('uid') != 1004:
            raise RuntimeError('Existing stop flag identity differs; no foreign flag overwritten')
        return
    safe.atomic_json(flag, {'reason': reason, 'at': stamp(), 'requested_ns': time.time_ns(),
                            'run_id': state['run_id'], 'uid': 1004})


def guard(data, run_id):
    from candidate_paths import candidate_run_id, candidate_data
    candidate_run_id(run_id)
    candidate_data(data, root=safe.MASTER)
    failure_at = None
    while True:
        state = load(data)
        if state['run_id'] != run_id or state['state'] in TERMINAL:
            return
        observe_stop_request(data, state)
        current = safe.proc_identity(state['supervisor']['pid'])
        decision = guard_decision(state, time.time(), safe.same_process(state['supervisor'], current), failure_at)
        failure_at = decision['failure_at']
        if decision['stop_reason'] and not (data/'training/stop.flag').exists():
            stop(data, decision['stop_reason'])
        if decision['cleanup']:
            safe.cleanup(state, data, grace=15)
            state.update(state='failed', error='Independent guard: '+decision['stop_reason'])
            safe.atomic_json(data/'runnerstatus.json', state)
            return
        time.sleep(5)


def formal_environment(state, data, pre):
    env = safe.cpu_helper_environment()
    state['measurement_injection_verified'] = False
    env.update(ACCERL_RUN_ID=state['run_id'], ACCERL_RUN_STARTED_NS=str(state['started_ns']),
               ACCERL_DATA_DIR=str(data/'training'), ACCERL_SYSTEM_PROFILE='1',
               ACCERL_RUN_UNTIL_MANUAL_STOP='1', ACCERL_RUN_UNTIL_DEADLINE='0', ACCERL_STOP_ON_TARGET_85='0',
               ACCERL_SNAPSHOT_INTERVAL='25', ACCERL_CPU_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', ACCERL_NSIGHT_NVTX='0',
               ACCERL_NSIGHT_STEPS='', PYTHONUNBUFFERED='1', ACCERL_REPO_ROOT=str(ROOT),
               CUDA_VISIBLE_DEVICES=','.join(card['uuid'] for card in pre['cards']),
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_MPS_PIPE_DIRECTORY=pre['mps_pipe'],
               CUDA_MPS_LOG_DIRECTORY=pre['mps_log'])
    if state.get('world_backend_config_path'):
        env['ACCERL_WORLD_BACKEND_CONFIG'] = state['world_backend_config_path']
    if state.get('pipeline_config_path'):
        env['ACCERL_PIPELINE_CONFIG'] = state['pipeline_config_path']
    if state.get('experiment_root'):
        env['ACCERL_EXPERIMENT_ROOT'] = state['experiment_root']
    opt = state.get('model_free_opt')
    if opt is not None:
        if not state.get('model_free') or opt not in ('throughput', 'memory'):
            raise ValueError('Invalid ModelFree optimization mode')
        env.update(ACCERL_MODEL_FREE_OPT='1', ACCERL_MF_H2D_PREFETCH='1',
                   ACCERL_MF_MLP_RECOMPUTE=str(int(opt == 'memory')))
    if state.get('spatial_comparison'):
        from spatial_action_comparison import ACTION_BUDGET, engine_overlay
        overlay = engine_overlay(Path(state['experiment_root']))
        if state.get('training_seed') is not None:
            env['ACCERL_SPATIAL_TRAINING_SEED'] = str(state['training_seed'])
        if state.get('spatial_short_run'):
            env['ACCERL_SPATIAL_SHORT_RUN'] = '1'
        env.update(ACCERL_POLICY_ACTION_BUDGET=str(state.get('policy_action_budget', ACTION_BUDGET)), ACCERL_ENV_RENDER_BACKEND='egl',
                   MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
        env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(overlay), env.get('PYTHONPATH'))))
    env.update(cost_scheduler_environment_configuration(state, data))
    env['ACCERL_BATCH_AUTOTUNE']=str(int(state.get('batch_autotune',False)))
    env['ACCERL_TRAJECTORY_JIT']=str(int(state.get('trajectory_jit',False)))
    env['ACCERL_REAL_SAMPLING'] = state.get('real_sampling', 'chunks')
    if state.get('trainer_compile','auto') != 'auto':
        env['ACCERL_COMPILE_TRAINER'] = str(int(state['trainer_compile'] == 'on'))
    env['ACCERL_ALL_SPATIAL_TASKS'] = str(int(state.get('all_spatial_tasks', False)))
    if state.get('benchmark', 'libero_spatial') != 'libero_spatial':
        env['ACCERL_BENCHMARK'] = state['benchmark']
    if state.get('pretrained_policy', 'default') != 'default':
        env['ACCERL_PRETRAINED_POLICY'] = state['pretrained_policy']
    if state.get('policy_train_start_step', 0) > 0:
        env['ACCERL_POLICY_TRAIN_START_STEP'] = str(state['policy_train_start_step'])
    for env_key, state_key in (
        ('ACCERL_POLICY_LR', 'policy_lr'),
        ('ACCERL_VALUE_LR', 'value_lr'),
        ('ACCERL_KL_COEF', 'kl_coef'),
        ('ACCERL_POLICY_WARMUP_STEPS', 'policy_warmup_steps'),
        ('ACCERL_VALUE_WARMUP_STEPS', 'value_warmup_steps'),
    ):
        if state.get(state_key) is not None:
            env[env_key] = str(state[state_key])
    if state.get('max_policy_updates') is not None:
        env['ACCERL_MAX_POLICY_UPDATES'] = str(state['max_policy_updates'])
    if state.get('train_task_id') is not None:
        env['ACCERL_TRAIN_TASK_ID'] = str(state['train_task_id'])
    else:
        env.pop('ACCERL_TRAIN_TASK_ID', None)
    if state.get('real_env_step_budget') is not None:
        env['ACCERL_REAL_ENV_STEP_BUDGET'] = str(state['real_env_step_budget'])
    env['ACCERL_TRAINER_MPS_PERCENT'] = str(state.get('trainer_mps_percent', 100))
    env['ACCERL_REAL_EPISODES_PER_MINUTE'] = str(state.get('real_episodes_per_minute', 0.0))
    env['ACCERL_COMPILE_ACTION_INFERENCE'] = str(int(state.get('compile_action_inference', False)))
    env['ACCERL_FP8_BASE_LINEAR'] = str(int(state.get('fp8_base_linear', False)))
    env['ACCERL_FP8_BF16_FORWARD'] = str(int(state.get('fp8_bf16_forward', False)))
    if state.get('jit_train_micro') is not None:
        env['ACCERL_JIT_TRAIN_MICRO'] = str(state['jit_train_micro'])
    if state.get('distributed_deferred_forward_vote'):
        env['ACCERL_DISTRIBUTED_DEFERRED_FORWARD_VOTE'] = '1'
    if state.get('policy_backend', 'zero2') != 'zero2':
        env['ACCERL_POLICY_BACKEND'] = state['policy_backend']
    if state.get('flat_ipc_weights'):
        env['ACCERL_FLAT_IPC_WEIGHTS'] = '1'
    if state.get('trainer_yield_gate'):
        env['ACCERL_TRAINER_YIELD_GATE'] = '1'
    if state.get('trainer_yield_control') is not None:
        env['ACCERL_TRAINER_YIELD_CONTROL'] = state['trainer_yield_control']
    if state.get('early_refill', 'off') != 'off':
        env['ACCERL_EARLY_REFILL'] = state['early_refill']
    if state.get('policy_lr_decay_steps') is not None:
        env['ACCERL_POLICY_LR_DECAY_STEPS'] = str(state['policy_lr_decay_steps'])
    if state.get('policy_lr_min_ratio') is not None:
        env['ACCERL_POLICY_LR_MIN_RATIO'] = str(state['policy_lr_min_ratio'])
    if state.get('freeze_vit'):
        env['ACCERL_FREEZE_VIT'] = '1'
    if state.get('lm_head_adam_eps') is not None:
        env['ACCERL_LM_HEAD_ADAM_EPS'] = str(state['lm_head_adam_eps'])
    env['ACCERL_ROLLOUT_INVENTORY_GATE'] = str(int(state.get('rollout_inventory_gate',False)))
    if state.get('trajectory_jit') and state.get('initial_policy'):
        if state['initial_policy'].get('warm_start'):
            env['ACCERL_INITIAL_WEIGHTS'] = state['initial_policy']['checkpoint']
        else:
            env['ACCERL_TRAJECTORY_JIT_INITIAL_CHECKPOINT']=state['initial_policy']['checkpoint']
    elif state.get('trajectory_jit') and state.get('initial_weights'):
        env['ACCERL_INITIAL_WEIGHTS'] = state['initial_weights']
    if state.get('model_free'):
        env['ACCERL_MODEL_FREE']='1'
        env['ACCERL_MODEL_FREE_REAL_WORKERS'] = str(state.get('real_workers', 4))
        env['ACCERL_TRIM_MICRO_CACHE'] = '0' if state.get('no_micro_cache_trim') else '1'
        env.pop('ACCERL_WORLD_BACKEND_CONFIG',None)
        env.pop('ACCERL_COST_SCHEDULER_CONFIG',None)
    if state.get('num_eval_workers') is not None:
        env['ACCERL_NUM_EVAL_WORKERS']=str(state['num_eval_workers'])
    return env




class SaveGraceExpired(RuntimeError):
    """The fixed GPU save allowance is exhausted; do not append error grace."""


def error_wait_budget(state, now=None):
    now = time.time() if now is None else now
    limits = [120]
    if state.get('error_started_ns') is not None:
        limits.append(state['error_started_ns']/1e9+120-now)
    if state.get('stop_requested_ns') is not None:
        limits.append(state['stop_requested_ns']/1e9+900-now)
    return max(0, min(limits))


def enforce_stop_window(data, state, child, now=None):
    now = time.time() if now is None else now
    observe_stop_request(data, state, now)
    stopped = state.get('stop_requested_ns')
    if stopped is not None and now >= stopped/1e9+900 and child.poll() is None:
        raise SaveGraceExpired('Manual-stop GPU save grace of900seconds expired')


def run(data, mode, stop_on_target, world_backend_config=None, pipeline_config=None, cost_scheduler_config=None, model_free=False, num_eval_workers=None, fixed_validation=None, batch_autotune=False, trajectory_jit=False, real_sampling='chunks', real_workers=4, no_micro_cache_trim=False, rollout_inventory_gate=False, compile_action_inference=False, real_episodes_per_minute=0.0, trainer_mps_percent=100, trainer_compile='auto', all_spatial_tasks=False, fp8_base_linear=False, fp8_bf16_forward=False, jit_train_micro=None, distributed_deferred_forward_vote=False, policy_backend='zero2', flat_ipc_weights=False, trainer_yield_gate=False, policy_lr_decay_steps=None, policy_lr_min_ratio=None, freeze_vit=False, lm_head_adam_eps=None, benchmark='libero_spatial', real_env_step_budget=None, pretrained_policy='default', policy_train_start_step=0, max_policy_updates=None, initial_weights=None, train_task_id=None, policy_lr=None, value_lr=None, kl_coef=None, policy_warmup_steps=None, value_warmup_steps=None, trainer_yield_control=None, early_refill='off'):
    if mode != 'manual' or stop_on_target:
        raise RuntimeError('This source only permits a fresh manual-stop formal run')
    if data.resolve() != (safe.MASTER/'formal_v3').resolve():
        raise RuntimeError('Manual data must be this new master/formal_v3 directory')
    from world_backends.runtime import load_backend_config, prepare_runtime
    from types import SimpleNamespace
    from candidate_paths import candidate_data, RUN_ID_PREFIX
    from libero_benchmark import benchmark_spec
    spec = benchmark_spec(benchmark)
    candidate_data(data, root=safe.MASTER)
    config_path = None if model_free else (world_backend_config or os.environ.get('ACCERL_WORLD_BACKEND_CONFIG'))
    config = load_backend_config(SimpleNamespace(world_backend_config=config_path,model_free=model_free))
    plan = prepare_runtime(config, world_size=4)
    if not model_free and (config.backend != 'weaver' or not plan.world_trainable or not plan.integrated_reward):
        raise ValueError('This candidate requires native trainable WEAVER and its integrated uncalibrated Reward head')
    from world_backend_audit import online_world_identity
    if not model_free:
        online_world_identity(config)
    from pipeline_budget import PipelineBudgetConfig
    from model_free_mode import pipeline_configuration
    from launch import mode_options, fixed_validation_options, fixed_validation_arguments, batch_autotune_options, trajectory_jit_options, settings
    from launch import real_sampling_options, real_sampling_arguments, rollout_options, rollout_arguments
    selected=mode_options(model_free,num_eval_workers)
    rollout = rollout_options(model_free, real_workers, no_micro_cache_trim, rollout_inventory_gate,
                              real_episodes_per_minute=real_episodes_per_minute, trainer_mps_percent=trainer_mps_percent, all_spatial_tasks=all_spatial_tasks, trainer_compile=trainer_compile, compile_action_inference=compile_action_inference, fp8_base_linear=fp8_base_linear, fp8_bf16_forward=fp8_bf16_forward, jit_train_micro=jit_train_micro, distributed_deferred_forward_vote=distributed_deferred_forward_vote, policy_backend=policy_backend, flat_ipc_weights=flat_ipc_weights, trainer_yield_gate=trainer_yield_gate, trainer_yield_control=trainer_yield_control, early_refill=early_refill, policy_lr_decay_steps=policy_lr_decay_steps, policy_lr_min_ratio=policy_lr_min_ratio, freeze_vit=freeze_vit, lm_head_adam_eps=lm_head_adam_eps, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget, pretrained_policy=pretrained_policy, policy_train_start_step=policy_train_start_step, max_policy_updates=max_policy_updates, initial_weights=initial_weights, trajectory_jit=trajectory_jit, real_sampling=real_sampling, policy_lr=policy_lr, value_lr=value_lr, kl_coef=kl_coef, policy_warmup_steps=policy_warmup_steps, value_warmup_steps=value_warmup_steps)
    selected.update(rollout)
    selected['batch_autotune']=batch_autotune_options(model_free,num_eval_workers,batch_autotune)
    selected['trajectory_jit']=trajectory_jit_options(model_free,num_eval_workers,batch_autotune,trajectory_jit)
    selected['real_sampling'] = real_sampling_options(trajectory_jit, real_sampling)
    validation=fixed_validation_options(model_free,num_eval_workers,fixed_validation,all_spatial_tasks=all_spatial_tasks,real_sampling=real_sampling)
    budget = pipeline_configuration(SimpleNamespace(model_free=model_free,pipeline_config=pipeline_config or os.environ.get('ACCERL_PIPELINE_CONFIG'), benchmark=benchmark), real_workers=real_workers, all_spatial_tasks=all_spatial_tasks, benchmark=benchmark, train_task_id=train_task_id, real_env_step_budget=real_env_step_budget)
    if os.getuid()!=1004:
        raise RuntimeError('Wrong UID')
    cost_configuration = None if model_free else cost_scheduler_launch_configuration(cost_scheduler_config)
    data.mkdir(parents=True,exist_ok=False)
    pre = safe.preflight()
    rid = RUN_ID_PREFIX+dt.datetime.now(TZ).strftime('%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    state = {'state':'starting','run_id':rid,'mode':'manual','uid':1004,'root':str(ROOT),
             'started_ns':time.time_ns(),'started':stamp(),'supervisor':safe.proc_identity(os.getpid()),
             'heartbeat_ns':time.time_ns(),'owned':[],'preflight':pre,'training_stopped':False,
             'stop_on_target':False,'deadline_unix':None,'until_manual_stop':True,'no_resume':True,
             'automatic_restart':False,'mps_active_thread_caps':None,'physical_gpus':[4,5,6,7],
             'gpu_save_grace_seconds':900,'error_grace_seconds':120,
             'git_commit':revision(ROOT)}
    state.update(candidate='weaver_integrated_v1', experiment_root=str(safe.MASTER), source_path=str(SOURCE))
    state.update(selected)
    record_path = safe.MASTER / 'experiment.json'
    if early_refill != 'off' and not record_path.is_file():
        raise ValueError('Early refill requires a Spatial comparison manifest')
    if record_path.is_file():
        record = json.loads(record_path.read_bytes())
        if (early_refill != record.get('early_refill', 'off') or
                (early_refill != 'off' and (not record.get('spatial_comparison') or
                 record.get('spatial_startup_probe') or record.get('train_task_ids') is not None))):
            raise ValueError('Early refill differs from the admitted ten-task Spatial comparison')
        if record.get('model_free_opt') is not None:
            state['model_free_opt'] = record['model_free_opt']
        if record.get('spatial_comparison'):
            from spatial_action_comparison import ACTION_BUDGET, action_milestones
            state['spatial_comparison'] = True
            policy_actions = record.get('policy_action_budget', ACTION_BUDGET)
            expected_milestones = [] if record.get('spatial_short_run') else list(action_milestones(policy_actions))
            if (budget.real_env_step_budget != 11 * policy_actions
                    or expected_milestones != record.get('action_milestones')):
                raise ValueError('Action milestones or physical limit differ from the admitted Spatial run')
            state['policy_action_budget'] = policy_actions
            if record.get('train_task_ids') != budget.to_dict().get('train_task_ids'):
                raise ValueError('Training task IDs differ from the admitted Spatial run')
            if record.get('train_task_ids') is not None:
                state['train_task_ids'] = record['train_task_ids']
            if record.get('training_seed') is not None:
                if record['training_seed'] != budget.initial_state_seed:
                    raise ValueError('Training seed does not match the frozen initial-state scheduler')
                state['training_seed'] = record['training_seed']
            if record.get('spatial_short_run'):
                state['spatial_short_run'] = True
    if trainer_mps_percent != 100:
        state['mps_active_thread_caps'] = {'policy_trainer':trainer_mps_percent, 'policy_infer':100}
    state['fixed_validation_config']=validation
    state['cost_scheduler'] = freeze_cost_scheduler_configuration(data, cost_configuration)
    state['policy_batch_schedule']={'ordinary_micro_GAS':[8,18],'joint_micro_GAS':[4,36],
                                    'joint_interval':5,'global_batch':576,'local_batch':144}
    if model_free:
        from model_free_completion import rollout_target_config
        state['model_free_success_target'] = rollout_target_config()
        state['policy_batch_schedule'].update(joint_micro_GAS=None,joint_interval=None)
    if batch_autotune:
        state['policy_batch_schedule'].update(autotune=True,candidates_micro_GAS=[[8,18],[16,9],[24,6]],
            critic_refresh_candidates=[2,4,8],window_updates=6)
    if trajectory_jit:
        from libero_benchmark import policy_recipe
        recipe = policy_recipe(benchmark, pretrained_policy)
        if initial_weights is not None:
            from trajectory_jit_initial import verify_initial_weights
            state['initial_policy'] = verify_initial_weights(
                safe.MASTER, benchmark=benchmark, pretrained_checkpoint=settings()[recipe['asset_key']]
            )
        elif recipe['uses_spatial_reference_initial_policy']:
            from trajectory_jit_initial import verify_reference_policy
            state['initial_policy'] = verify_reference_policy(safe.MASTER)
        state['policy_batch_schedule'].update(ordinary_micro_GAS=[16,9], candidates_micro_GAS=[[16,9]],
            critic_refresh_candidates=[], context_micro=2, advantage_normalization='ema_zscore')
    state['warmup_steps']={'policy': 100 if policy_warmup_steps is None else policy_warmup_steps,
                           'value': 100 if value_warmup_steps is None else value_warmup_steps,
                           'ctrl': 20, 'reward': 20}
    state['world_backend_config'] = config.to_dict()
    state['service_plan'] = plan.to_dict()
    frozen_pipeline = data / 'pipeline_config.json'
    safe.atomic_json(frozen_pipeline, budget.to_dict())
    state['pipeline_config'] = budget.to_dict()
    state['pipeline_config_path'] = str(frozen_pipeline.resolve())
    if not model_free and (config_path or config.backend != 'ctrl' or config.reward_provider != 'external_vlm'):
        frozen_config = data / 'world_backend_config.json'
        safe.atomic_json(frozen_config, config.to_dict())
        state['world_backend_config_path'] = str(frozen_config.resolve())
    state['warmup_steps'] = {kind: value for kind, value in state['warmup_steps'].items()
                             if kind == 'value' or kind in plan.active_kinds}
    state.update(measurement_configuration(plan.active_kinds))
    safe.atomic_json(data/'runnerstatus.json',state)
    env = formal_environment(state,data,pre)
    processes=[]
    child=None
    with (data/'runner.log').open('a',buffering=1) as log:
        try:
            launch_args=(['--model-free'] if model_free else []) + (['--num-eval-workers',str(num_eval_workers)] if num_eval_workers is not None else []) + fixed_validation_arguments(validation) + (['--batch-autotune'] if batch_autotune else []) + (['--trajectory-jit'] if trajectory_jit else []) + real_sampling_arguments(real_sampling) + rollout_arguments(**rollout)
            child=subprocess.Popen(['bash',str(SOURCE/'run.sh'),*launch_args],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child']=safe.proc_identity(child.pid)
            state['minimum_child_birth_ticks']=state['child']['birth_ticks']
            state['state']='running'
            safe.atomic_json(data/'runnerstatus.json',state)
            sampler=safe.start_sampler(data,state,log)
            guard_env = safe.cpu_helper_environment()
            guard_env['ACCERL_EXPERIMENT_ROOT'] = str(safe.MASTER)
            guard_process=subprocess.Popen([sys.executable,__file__,'--mode','guard','--data',str(data),'--run-id',rid],
                env=guard_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['guard']=safe.proc_identity(guard_process.pid)
            processes=[sampler,guard_process]
            report_error_since=None
            while True:
                safe.remember_owned(state)
                state['heartbeat_ns']=time.time_ns()
                enforce_stop_window(data,state,child)
                try:
                    result=report(data,state)
                    state.pop('report_error',None)
                    report_error_since=None
                except sqlite3.OperationalError as exc:
                    report_error_since=report_error_since or time.monotonic()
                    state['report_error']=repr(exc)
                    safe.atomic_json(data/'runnerstatus.json',state)
                    if time.monotonic()-report_error_since>120:
                        raise RuntimeError('CPU reporting unavailable for over120seconds') from exc
                    time.sleep(5)
                    continue
                safe.atomic_json(data/'runnerstatus.json',state)
                check_update_watchdogs(result,state)
                rc=child.poll()
                if rc is not None:
                    if rc!=0:
                        raise RuntimeError('Training application exit '+str(rc))
                    result=report(data,state)
                    flag=observe_stop_request(data,state)
                    result['policy_batch_mode_validation']=validate_policy_batch_modes_from_db(
                        data/'training/collection.sqlite', run_id=state['run_id'],
                        steps=result.get('training',{}).get('policy',{}).get('global_updates',0),model_free=model_free,autotune=batch_autotune)
                    state['policy_batch_mode_validation']=result['policy_batch_mode_validation']
                    if plan.world_trainable:
                        if plan.backend == 'weaver' and state.get('world_backend_config',{}).get('backend_options',{}).get('transport') == 'isolated_online_ddp':
                            from world_backend_audit import validate_online_world_receipts
                            validate_online_world_receipts(result.get('weaver_online_trainer_verified', []), state['world_backend_config'])
                        else:
                            validate_world_zero2_receipts(result.get('world_zero2_verified', []))
                    completed=result.get('experiment_completed',[])
                    from model_free_completion import AUTOMATIC_REASONS
                    automatic=bool(model_free and len(completed)==1 and completed[0]['details'].get('stop_reason')
                                   in AUTOMATIC_REASONS)
                    state['automatic_completion' if automatic else 'manual_completion']=validate_manual_completion(
                        result,state,flag or {},automatic=automatic)
                    state.update(return_code=0,state='completed_automatically' if automatic else 'stopped_by_user')
                    break
                time.sleep(8)
        except Exception as exc:
            state.update(state='stopping_error',error=repr(exc),error_started_ns=time.time_ns())
            stop(data,state['error'])
            observe_stop_request(data,state)
            safe.atomic_json(data/'runnerstatus.json',state)
            budget=0 if isinstance(exc,SaveGraceExpired) else error_wait_budget(state)
            if child is not None and budget>0:
                try:child.wait(timeout=budget)
                except Exception:pass
            state['state']='failed'
        finally:
            safe.cleanup(state,data,grace=15)
            if state['state'] in ('stopped_by_user','completed_automatically'):
                try:
                    state['report']=collect(data,state)
                    state['checkpoint_cpu_audit']=safe.audit_final_weights(data,state)
                    if not state['checkpoint_cpu_audit']['valid']:
                        raise RuntimeError(state['checkpoint_cpu_audit'])
                    state['sampled_gpu_peaks']=safe.audit_sampled_gpu_peaks(data,state)
                except Exception as exc:
                    state.update(state='failed',error='Final CPU audit failed: '+repr(exc))
            state['finished']=stamp()
            state['heartbeat_ns']=time.time_ns()
            safe.atomic_json(data/'runnerstatus.json',state)
            for process in processes:
                try:process.wait(timeout=18)
                except subprocess.TimeoutExpired:
                    expected=state.get('sample' if process is processes[0] else 'guard')
                    if expected and safe.same_process(expected,safe.proc_identity(process.pid)):
                        process.terminate()
                        process.wait(timeout=10)
            report(data,state)
            safe.atomic_json(data/'runnerstatus.json',state)


def observe_stop_request(data, state, now=None):
    now = time.time() if now is None else now
    flag = data/'training/stop.flag'
    if not flag.exists():
        return None
    value = json.loads(flag.read_text())
    if value.get('run_id') != state['run_id'] or value.get('uid') != 1004:
        raise RuntimeError('Stop flag UID/run_id identity does not match this manual run')
    requested = value.get('requested_ns')
    if not isinstance(requested, int) or isinstance(requested, bool) or requested <= 0 or requested > now*1e9:
        requested = min(flag.stat().st_mtime_ns, int(now*1e9))
    state.setdefault('stop_requested_ns', requested)
    return value


def check_update_watchdogs(result, state, now_ns=None):
    from world_backends.runtime import service_plan_from_state
    if state.get('stop_requested_ns') is not None:
        return
    now_ns = time.time_ns() if now_ns is None else now_ns
    activity=result.get('fixed_validation_activity') or {}
    if activity.get('active'):
        import math
        start,deadline=activity.get('started_unix_seconds'),activity.get('deadline_unix_seconds')
        if (state.get('model_free') is not True or activity.get('run_id') != state.get('run_id')
                or any(type(value) not in (int,float) or not math.isfinite(value) for value in (start,deadline))
                or not state['started_ns']/1e9 <= start <= now_ns/1e9 <= deadline
                or not 0 < deadline-start <= 5400
                or activity.get('phase') not in ('drain','evaluate')
                or type(activity.get('policy_step')) is not int or activity['policy_step'] < 0):
            raise RuntimeError('Invalid or expired fixed validation watchdog window')
        state['validation_watchdog_floor_ns']=now_ns
        return
    for model in service_plan_from_state(state).active_kinds:
        ranks = result.get('training', {}).get(model, {}).get('ranks', {})
        latest = min((row.get('last_success_ns') or state['started_ns'] for row in ranks.values()), default=state['started_ns'])
        latest=max(latest,state.get('validation_watchdog_floor_ns',0))
        cap = 3600 if len(ranks)==4 and all(row.get('successful_updates', 0)>0 for row in ranks.values()) else 7200
        if (now_ns-latest)/1e9 > cap:
            raise RuntimeError(model+' successful-update watchdog expired')


def validate_manual_completion(result, state, flag, *, automatic=False):
    from world_backends.runtime import service_plan_from_state
    plan = service_plan_from_state(state)
    if not automatic and (flag.get('reason') != 'user_requested_stop' or flag.get('run_id') != state['run_id'] or flag.get('uid') != 1004):
        raise RuntimeError('Exit0 without an explicit matching user stop is not completion')
    steps = {model:result.get('training', {}).get(model, {}).get('global_updates', 0) for model in plan.active_kinds}
    if (any(isinstance(value, bool) or not isinstance(value, int) or value<0 for value in steps.values())
            or steps != plan.expected_optimizer_steps(steps['policy'])):
        raise RuntimeError('Manual final updates do not match synchronized '+plan.logical_update_ratio+' boundaries')
    completed = result.get('experiment_completed', [])
    d = completed[0]['details'] if len(completed)==1 else {}
    if automatic:
        from model_free_completion import validate_automatic_completion
        automatic_receipt = validate_automatic_completion(d,state,flag)
    policy = d.get('stop_policy', {})
    if (not completed or completed[0].get('ts_ns',0)<flag.get('requested_ns',0)
        or (not automatic and d.get('stop_reason') != 'scheduled_stop') or d.get('global_step') != steps['policy']
        or d.get('completed_epochs') != steps['policy'] or d.get('run_started_ns') != state['started_ns']
        or d.get('stop_on_target') is not False or d.get('until_deadline') is not False or d.get('deadline_unix_seconds') is not None
        or policy.get('until_manual_stop') is not True or policy.get('until_deadline') is not False
        or policy.get('stop_on_target') is not False or policy.get('deadline_unix_seconds') is not None):
        raise RuntimeError('Learning completion event does not confirm the manual user-stop contract')
    expected_reason = result.get('checkpoint', {}).get('reason')
    accepted_reasons = {'final'} if steps['policy'] else {'final_before_first_update', 'final'}
    if expected_reason not in accepted_reasons:
        raise RuntimeError('Expected final weights checkpoint is missing: '+str(expected_reason))
    if automatic:
        checkpoint = result.get('checkpoint', {})
        if 'model_free_success' in automatic_receipt:
            if (checkpoint.get('steps') != steps
                    or checkpoint.get('model_free_success') != automatic_receipt['model_free_success']):
                raise RuntimeError('Final checkpoint does not match the synchronized Policy and rollout statistics')
        elif d['stop_reason'] == 'fixed_validation_target_reached' and checkpoint.get('steps') != steps:
            raise RuntimeError('Target validation Policy does not match the final saved checkpoint')
    sharding = result.get('fsdp_sharding_verified', [])
    if 'reward' in plan.active_kinds and (len(sharding)!=4 or {int(x['actor_id']) for x in sharding}!=set(range(4))
        or len({x['pid'] for x in sharding})!=4
        or any(x['details'].get('model')!='reward' or x['details']['local_parameter_elements']>=x['details']['global_parameter_elements']/2 for x in sharding)):
        raise RuntimeError('Actual Reward four-rank FSDP sharding not verified')
    if state.get('policy_backend', 'zero2') == 'ddp':
        policy_rows = result.get('policy_ddp_verified', [])
        if (len(policy_rows)!=4 or {x['details']['rank'] for x in policy_rows}!=set(range(4)) or len({x['pid'] for x in policy_rows})!=4
            or any((x['details']['backend'],x['details']['zero_stage'],x['details']['world_size'],x['details']['micro_batch_size'],
                    x['details']['gradient_accumulation_steps'],x['details']['global_batch_size'])!=('pytorch_ddp_fused_adamw',0,4,8,18,576)
                   or not x['details']['no_dtensor_parameters'] or not x['details']['no_sync_microsteps']
                   or x['details']['all_reduces_per_update'] != 1 for x in policy_rows)):
            raise RuntimeError('Actual Policy8/18 four-rank DDP FusedAdamW not verified')
    else:
        policy_rows = result.get('policy_zero2_verified', [])
        if (len(policy_rows)!=4 or {x['details']['rank'] for x in policy_rows}!=set(range(4)) or len({x['pid'] for x in policy_rows})!=4
            or any((x['details']['backend'],x['details']['zero_stage'],x['details']['world_size'],x['details']['micro_batch_size'],
                    x['details']['gradient_accumulation_steps'],x['details']['global_batch_size'])!=('deepspeed_zero2',2,4,8,18,576)
                   or not x['details']['no_dtensor_parameters'] for x in policy_rows)):
            raise RuntimeError('Actual Policy8/18 four-rank ZeRO2 not verified')
    online_world = (plan.backend == 'weaver' and plan.world_trainable
        and state.get('world_backend_config',{}).get('backend_options',{}).get('transport') == 'isolated_online_ddp')
    if online_world:
        from world_backend_audit import validate_online_world_receipts, validate_online_publication, validate_online_descriptor, validate_joint_release_receipts
        validate_online_world_receipts(result.get('weaver_online_trainer_verified', []), state['world_backend_config'])
        validate_online_publication(result.get('world_publication_committed', []), version=steps['ctrl'])
        validate_online_descriptor(result.get('checkpoint', {}).get('online_world', {}), state['world_backend_config'],
            run_id=state['run_id'], policy_step=steps['policy'], reason=expected_reason)
        validate_joint_release_receipts(result.get('weaver_online_publication_released', []), result['checkpoint']['online_world'])
        if {row['pid'] for row in result['weaver_online_publication_released']} != {row['pid'] for row in result['weaver_online_trainer_verified']}:
            raise RuntimeError('Final integrated native release PID owners differ from the verified trainer children')
        if result.get('weaver_frozen_verified') or result.get('world_zero2_verified'):
            raise RuntimeError('Online WEAVER must not masquerade as frozen World or CTRL ZeRO2')
    elif plan.world_trainable:
        validate_world_zero2_receipts(result.get('world_zero2_verified', []))
    elif plan.backend != 'model_free':
        from world_backend_audit import validate_frozen_world_receipts
        validate_frozen_world_receipts(result.get('weaver_frozen_verified', []), state['world_backend_config'])
        if result.get('world_zero2_verified') or result.get('world_memory_policy_verified'):
            raise RuntimeError('Frozen WEAVER unexpectedly has a World trainer')
    if 'reward' in plan.active_kinds and (len(result.get('reward_features_only_enabled', []))!=4
        or not all(x['details'].get('skip_lm_head') for x in result['reward_features_only_enabled'])
        or len(result.get('reward_checkpointing_verified', []))!=4
        or not all(x['details'].get('vision_block_count',0)>0 for x in result['reward_checkpointing_verified'])):
        raise RuntimeError('Actual four-rank Reward memory configuration not verified')
    if ((plan.world_trainable and not online_world and len(result.get('world_memory_policy_verified', []))!=4)
        or not result.get('placements',{}).get('complete_expected_placement')):
        raise RuntimeError('Actual four-rank model/memory/placement configuration not verified')
    for model,count in steps.items():
        info = result.get('training',{}).get(model,{})
        ranks = info.get('ranks',{})
        if count and (not info.get('rank_counts_match') or {int(rank) for rank in ranks}!=set(range(4))
                      or any(row.get('skipped_steps',0) for row in ranks.values())):
            raise RuntimeError('Final rank counters mismatch or skipped update')
        if online_world and model == 'ctrl' and (not info.get('rank_counts_match')
                or {int(rank) for rank in ranks} != set(range(4))
                or any(row.get('successful_updates') != count or row.get('skipped_steps', 0)
                       for row in ranks.values())):
            raise RuntimeError('Native World final successful counters require all four real ranks and skip0')
    replay = {row[0]:row for row in result.get('replay',[])}
    if (replay.get('policy',[None,0,0,0,0,0])[3] != steps['policy']*576
        or replay.get('wm',[None,0,0,0,0,0])[4] != steps.get('ctrl',0)*1024
        or replay.get('wm',[None,0,0,0,0,0])[5] != steps.get('reward', 0)*1024):
        raise RuntimeError('Final Replay exposure ledger differs from real successful updates')
    if any(steps.get(kind,0) for kind in plan.wm_consumers) and not result.get('split_wm_cohort_validated'):
        raise RuntimeError('Shared World/Reward cohort validation is missing')
    if online_world:
        if d.get('service_plan') != plan.to_dict():
            raise RuntimeError('Completion service plan differs from the native online owners')
        if steps['ctrl']:
            cohort = result['split_wm_cohort_validated'][0].get('details', {})
            if cohort.get('wm_consumers') != ['ctrl'] or cohort.get('expected_wm_consumers') != 4:
                raise RuntimeError('Integrated WEAVER requires exactly four native WM/RM consumers')
        if any(result.get(kind) for kind in ('fsdp_sharding_verified','reward_features_only_enabled','reward_checkpointing_verified')):
            raise RuntimeError('Integrated WEAVER must not create external Reward training services')
    if plan.backend == 'model_free':
        if any(result.get(kind) for kind in ('weaver_frozen_verified','weaver_online_trainer_verified','world_zero2_verified','world_memory_policy_verified','fsdp_sharding_verified','reward_features_only_enabled','reward_checkpointing_verified','split_wm_cohort_validated')):
            raise RuntimeError('Model-free run emitted disabled World/Reward service receipts')
        if any(result.get('training',{}).get(kind,{}).get('global_updates',0) for kind in ('ctrl','reward')):
            raise RuntimeError('Model-free run updated disabled World/Reward models')
    if not plan.world_trainable:
        if d.get('service_plan') != plan.to_dict():
            raise RuntimeError('Completion service plan differs from frozen WEAVER owners')
        if steps.get('reward',0):
            cohort = result['split_wm_cohort_validated'][0].get('details', {})
            if cohort.get('wm_consumers') != ['reward'] or cohort.get('expected_wm_consumers') != 4:
                raise RuntimeError('Frozen WEAVER cohort must confirm four Reward consumers')
    if plan.integrated_reward:
        if result.get('training', {}).get('reward', {}).get('global_updates', 0):
            raise RuntimeError('Disabled external Reward has unexpected optimizer updates')
        if d.get('service_plan') != plan.to_dict():
            raise RuntimeError('Completion service plan differs from enabled backend owners')
        if steps['ctrl']:
            cohort = result['split_wm_cohort_validated'][0].get('details', {})
            if cohort.get('wm_consumers') != ['ctrl'] or cohort.get('expected_wm_consumers') != 4:
                raise RuntimeError('Integrated World cohort must confirm exactly four consumers')
    dynamic=result.get('policy_batch_mode_validation',{})
    if dynamic.get('autotune',False) is not state.get('batch_autotune',False):
        raise RuntimeError('Policy batch autotune receipts differ from the frozen launch mode')
    if (dynamic.get('valid') is not True or dynamic.get('run_id')!=state['run_id']
        or dynamic.get('steps')!=steps['policy'] or dynamic.get('mode_receipts')!=8*steps['policy']
        or dynamic.get('global_exposures')!=576*steps['policy']):
        raise RuntimeError('Complete dynamic Policy mode receipts do not match this manual run')
    receipt={'steps':steps,'checkpoint_reason':expected_reason,'stopped_before_first_update':steps['policy']==0}
    if automatic:
        receipt.update(automatic_receipt)
    return receipt


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--mode', choices=['manual', 'guard', 'report', 'sample'], required=True)
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--run-id')
    a.add_argument('--stop-on-target', action='store_true')
    a.add_argument('--world-backend-config', type=Path)
    a.add_argument('--pipeline-config', type=Path)
    a.add_argument('--cost-scheduler-config', type=Path)
    a.add_argument('--model-free',action='store_true')
    a.add_argument('--num-eval-workers',type=int)
    a.add_argument('--batch-autotune',action='store_true')
    a.add_argument('--trajectory-jit',action='store_true')
    from launch import add_fixed_validation_arguments, add_real_sampling_argument, add_rollout_arguments, fixed_validation_overrides
    add_rollout_arguments(a)
    add_real_sampling_argument(a)
    add_fixed_validation_arguments(a)
    args = a.parse_args()
    if args.mode == 'guard':
        guard(args.data, args.run_id)
    elif args.mode == 'report':
        report(args.data, load(args.data))
    elif args.mode == 'sample':
        safe.sample(args.data, args.run_id)
    else:
        run(args.data, args.mode, args.stop_on_target, args.world_backend_config, args.pipeline_config, args.cost_scheduler_config,args.model_free,args.num_eval_workers,fixed_validation_overrides(args),batch_autotune=args.batch_autotune,trajectory_jit=args.trajectory_jit,real_sampling=args.real_sampling,real_workers=args.real_workers,no_micro_cache_trim=args.no_micro_cache_trim,rollout_inventory_gate=args.rollout_inventory_gate,real_episodes_per_minute=args.real_episodes_per_minute, trainer_mps_percent=args.trainer_mps_percent, all_spatial_tasks=args.all_spatial_tasks, trainer_compile=args.trainer_compile, compile_action_inference=args.compile_action_inference, fp8_base_linear=args.fp8_base_linear, fp8_bf16_forward=args.fp8_bf16_forward, jit_train_micro=args.jit_train_micro, distributed_deferred_forward_vote=args.distributed_deferred_forward_vote, policy_backend=args.policy_backend, flat_ipc_weights=args.flat_ipc_weights, trainer_yield_gate=args.trainer_yield_gate, trainer_yield_control=args.trainer_yield_control, early_refill=args.early_refill, policy_lr_decay_steps=args.policy_lr_decay_steps, policy_lr_min_ratio=args.policy_lr_min_ratio, freeze_vit=args.freeze_vit, lm_head_adam_eps=args.lm_head_adam_eps, benchmark=args.benchmark, train_task_id=args.train_task_id, real_env_step_budget=args.real_env_step_budget, pretrained_policy=args.pretrained_policy, policy_train_start_step=args.policy_train_start_step, max_policy_updates=args.max_policy_updates, initial_weights=args.initial_weights, policy_lr=args.policy_lr, value_lr=args.value_lr, kl_coef=args.kl_coef, policy_warmup_steps=args.policy_warmup_steps, value_warmup_steps=args.value_warmup_steps)
