"""CPU-only evidence checks shared by the training and queue supervisors."""

ROLLOUT_TARGET_REASON = 'rollout_success_target_reached'
POLICY_UPDATE_CAP_REASON = 'policy_update_cap_reached'
LEGACY_VALIDATION_REASONS = ('fixed_validation_plateau', 'fixed_validation_target_reached')
AUTOMATIC_REASONS = ('real_budget_exhausted', 'policy_action_budget_exhausted', ROLLOUT_TARGET_REASON, POLICY_UPDATE_CAP_REASON, *LEGACY_VALIDATION_REASONS)


def rollout_target_config():
    from model_free_success import WINDOW_SIZE, TARGET_SUCCESSES
    return {'window_size': WINDOW_SIZE, 'window_successes': TARGET_SUCCESSES}


def audit_checkpoint_training_task(initial_queue, state):
    """Reconstruct selected-task episode evidence from the actual weights' embedded journal."""
    from initial_state_env import spatial_pool_digest
    from initial_state_scheduler import InitialStateScheduler
    from model_free_control import collection_budget

    pool = initial_queue['pool']
    subset = state.get('train_task_ids')
    suite = 'libero_spatial' if subset is not None else 'libero_10'
    scope_key = 'train_task_subset_scope' if subset is not None else 'train_task_scope'
    if (initial_queue.get('enabled') is not True or pool.get('count') != 500
            or pool.get('task_suite') != suite
            or pool['sha256'] != spatial_pool_digest(pool['task_names'], pool['task_pools'], suite)):
        raise ValueError(f'Checkpoint must retain the full {suite} state registry')
    config = state['pipeline_config']
    selection = {'train_task_ids': subset} if subset is not None else {'train_task_id': state['train_task_id']}
    journal = InitialStateScheduler.from_snapshot(initial_queue['scheduler'], state_count=500,
        **selection, seed=config['initial_state_seed'],
        max_env_steps=config['real_env_step_budget'], state_asset_sha256=pool['sha256'])
    status = journal.status()
    scope = collection_budget({'initial_states': status})[scope_key]
    receipt = state.get('automatic_completion')
    if (status['recovery_required_tokens'] or status['episodes_cancelled']
            or scope['completed_episodes'] != scope['assigned_episodes']
            or (receipt is not None and scope != receipt.get(scope_key))):
        raise ValueError('Checkpoint training task ledger differs from the completed run')
    return scope


def validate_automatic_completion(details, state, stop_flag=None):
    def require(condition, message):
        if not condition:
            raise RuntimeError('Model-free automatic completion: '+message)

    def natural(value):
        return type(value) is int and value >= 0

    reason=details.get('stop_reason')
    require(state.get('model_free') is True and details.get('model_free') is True,
            'mode evidence missing')
    require(not stop_flag and not state.get('error'), 'stop/fault evidence takes precedence')
    require(reason in AUTOMATIC_REASONS, 'unsupported stop reason')
    budget=details.get('budget_status') or {}
    fields=('max_env_steps','consumed_env_steps','available_env_steps','reset_steps',
            'reserved_env_steps','active_real','episodes_inflight',
            'conservative_unknown_env_steps','episodes_cancelled')
    require(all(natural(budget.get(key)) for key in fields), 'incomplete budget counters')
    require(budget.get('initialized') is True and not budget.get('failure'), 'budget not healthy')
    require(all(budget[key] == 0 for key in fields[4:]), 'real collection not cleanly drained')
    require(budget['max_env_steps'] > 0
            and budget['max_env_steps'] == state.get('pipeline_config',{}).get('real_env_step_budget')
            and budget['consumed_env_steps']+budget['available_env_steps'] == budget['max_env_steps'],
            'budget does not match frozen capacity')
    receipt = {'stop_reason': reason}
    task = state.get('train_task_id')
    config = state.get('pipeline_config', {})
    subset = state.get('train_task_ids')
    scope_key = 'train_task_scope'
    if subset is not None or config.get('train_task_ids') is not None or 'train_task_subset_scope' in budget:
        scope_key = 'train_task_subset_scope'
        scope = budget.get(scope_key)
        require(task is None and config.get('train_task_id') is None and 'train_task_scope' not in budget
                and state.get('benchmark', 'libero_spatial') == 'libero_spatial'
                and state.get('spatial_comparison') is True and config.get('train_task_ids') == subset
                and isinstance(subset, list) and len(subset) == 3 and all(type(i) is int and 0 <= i < 10 for i in subset)
                and len(set(subset)) == len(subset) and isinstance(scope, dict) and scope.get('task_ids') == subset,
                'Spatial task subset differs from the admitted run')
        per_task = scope.get('policy_actions_by_task')
        require(isinstance(per_task, dict) and set(per_task) == {str(i) for i in subset}
                and all(type(n) is int and n > 0 for n in per_task.values())
                and sum(per_task.values()) == scope.get('action_steps') == budget.get('known_action_steps'),
                'selected tasks do not account for all executed policy actions')
    else:
        scope = budget.get(scope_key)
        if task is not None or scope is not None or config.get('train_task_id') is not None:
            require(type(task) is int and 0 <= task < 10 and state.get('benchmark') == 'libero_10'
                    and config.get('train_task_id') == task and isinstance(scope, dict)
                    and type(scope.get('task_id')) is int and scope['task_id'] == task,
                    'selected training task differs')
    if scope is not None:
        require(state.get('all_spatial_tasks') is True and scope.get('registered_states') == 500,
                'selected training task or full suite differs')
        counts = scope.get('completed_state_counts')
        assigned = scope.get('assigned_state_counts')
        expected_ids = {str(50*t + i) for t in (subset or [task]) for i in range(50)}
        digest = scope.get('pool_sha256')
        require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
                and isinstance(counts, dict) and set(counts) == expected_ids and all(natural(n) for n in counts.values())
                and isinstance(assigned, dict) and all(natural(n) for n in assigned.values()) and counts == assigned
                and natural(scope.get('completed_episodes')) and natural(scope.get('assigned_episodes'))
                and natural(scope.get('action_steps')) and natural(scope.get('settling_steps'))
                and scope['action_steps'] + scope['settling_steps'] == budget['consumed_env_steps']
                and scope['completed_episodes'] == scope.get('assigned_episodes') == sum(counts.values()) > 0,
                'completed episode counts do not match selected task and eligible global IDs')
        receipt[scope_key] = scope
    if ('model_free_success_target' in state or 'model_free_success' in details
            or reason == ROLLOUT_TARGET_REASON):
        from model_free_success import validate_model_free_success
        require(state.get('model_free_success_target') == rollout_target_config(),
                'frozen rollout target differs')
        require(reason not in LEGACY_VALIDATION_REASONS, 'fixed validation is diagnostic')
        try:
            snapshot = validate_model_free_success(details.get('model_free_success'))
        except ValueError as exc:
            raise RuntimeError('Model-free automatic completion: invalid rollout statistics') from exc
        require(snapshot['run_started_ns'] == state.get('started_ns') == details.get('run_started_ns'),
                'rollout statistics belong to a different run')
        require(snapshot['total_env_steps'] + snapshot['total_episodes_processed'] * budget['reset_steps']
                <= budget['consumed_env_steps'], 'rollout actions and resets exceed consumed budget')
        require(('policy_action_budget' in budget or ('99' in snapshot['crossings']) == (reason == ROLLOUT_TARGET_REASON)),
                'rollout crossing disagrees with stop decision')
        require(natural(details.get('global_step')), 'missing final Policy step')
        receipt['model_free_success'] = snapshot
    if reason == 'policy_action_budget_exhausted' or 'policy_action_budget' in budget:
        from spatial_action_comparison import ACTION_BUDGET
        action_target = state.get('policy_action_budget', ACTION_BUDGET)
        require(reason == 'policy_action_budget_exhausted' and state.get('spatial_comparison') is True
                and state.get('pipeline_config', {}).get('real_training_action_horizons_by_task') == [220] * 10
                and budget.get('policy_action_budget') == budget.get('known_action_steps') == action_target
                and natural(budget.get('known_reset_steps')) and budget['max_env_steps'] == 11 * action_target
                and budget['known_action_steps'] + budget['known_reset_steps'] == budget['consumed_env_steps'],
                'executed action budget and physical steps disagree')
    if reason == 'real_budget_exhausted':
        require(budget.get('budget_exhausted') is True
                and budget['available_env_steps'] <= budget['reset_steps'], 'budget is not exhausted')
    elif reason == POLICY_UPDATE_CAP_REASON:
        cap = state.get('max_policy_updates')
        require(natural(cap) and cap > 0 and details.get('global_step') == cap,
                'policy update cap not reached')
    elif reason in LEGACY_VALIDATION_REASONS:
        target = reason == 'fixed_validation_target_reached'
        summary=details.get('fixed_validation') or {}
        config=summary.get('config') or {}
        require(config == state.get('fixed_validation_config'), 'validation configuration changed')
        require(all(natural(config.get(key)) for key in
                    ('interval_env_steps','patience','min_env_steps','min_delta_successes'))
                and config['interval_env_steps'] > 0 and config['patience'] > 0
                and 1 <= config['min_delta_successes'] <= 50, 'invalid plateau configuration')
        require(summary.get('enabled') is True and summary.get('case_count') == 50
                and summary.get('target_reached' if target else 'plateau_reached') is True,
                'target decision missing' if target else 'plateau decision missing')
        require(all(natural(summary.get(key)) for key in
                    ('completed_validations','post_baseline_validations','stale_count','best_successes','best_policy_step')),
                'incomplete validation counters')
        require(summary['completed_validations'] == summary['post_baseline_validations']+1,
                'validation counts do not match baseline')
        if not target:
            require(config['patience'] <= summary['stale_count'] <= summary['post_baseline_validations'],
                    'patience was not reached')
        baseline,last=summary.get('baseline') or {},summary.get('last') or {}
        for row in (baseline,last):
            require(all(natural(row.get(key)) for key in ('successes','cases','policy_step','consumed_env_steps'))
                    and row['cases'] == 50 and row['successes'] <= 50, 'incomplete fixed validation result')
        require(baseline['policy_step'] == 0 and baseline['consumed_env_steps'] <= last['consumed_env_steps'],
                'initial Policy baseline missing')
        require(natural(details.get('global_step')) and last['policy_step'] == details['global_step']
                and last['consumed_env_steps'] <= budget['consumed_env_steps'],
                'validation does not cover the final Policy/budget')
        if target:
            require(last['successes'] == 50, 'target requires all 50 completed cases to succeed')
        else:
            require(last['consumed_env_steps'] >= config['min_env_steps'],
                    'plateau does not cover the minimum budget')
            require(baseline['successes'] <= summary['best_successes'] <= 50
                    and summary['best_policy_step'] <= last['policy_step']
                    and last['successes'] < summary['best_successes']+config['min_delta_successes'],
                    'best validation result conflicts with plateau')
        from model_free_control import ModelFreeControl, ModelFreeControlConfig
        history=summary.get('validations')
        require(isinstance(history,list) and len(history) == summary['completed_validations'],
                'validation history missing')
        replay=ModelFreeControl(ModelFreeControlConfig(**config))
        try:
            for row in history:
                if replay.target_reached:
                    raise ValueError('Historical validation continued after its terminal full score')
                replay.observe(**row)
        except (TypeError,ValueError) as exc:
            raise RuntimeError('Model-free automatic completion: invalid validation history') from exc
        require(replay.summary() == summary, 'validation history disagrees with stop decision')
    return receipt
