"""Serialized, metadata-only collection leases for Policy-only training.

The scheduler owns the same global shuffled initial-state queue and conservative
simulator-step accounting used by model-based collection. No frame store, WM
replay, windows, or imagination inventory is created by this coordinator.
"""
from __future__ import annotations

from copy import deepcopy
from collections import deque
import json
import math
import os
from pathlib import Path
import time

from initial_state_scheduler import InitialStateScheduler
from pipeline_budget import PipelineBudgetConfig, PipelineBudgetError, LeaseExpiredError
from real_episode_sampling import REAL_BLOCK_SAMPLING


def _episode_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or rate < 0 or (rate and not math.isfinite(60. / rate)):
        raise ValueError('Real episode rate must be finite, nonnegative and have a finite interval')
    return rate


def configured_episode_rate(value, *, model_free, real_workers, trajectory_jit, real_sampling, inventory_gate):
    rate = _episode_rate(value)
    if rate and (not model_free or real_workers not in (8, 12) or not trajectory_jit
                 or real_sampling not in REAL_BLOCK_SAMPLING or inventory_gate):
        raise ValueError('Fixed episode rate requires eight- or twelve-worker model-free block sampling JIT '
                         'recipe with inventory gating disabled')
    return rate


def configured_early_refill(env, pipeline, benchmark):
    """Opt in on the driver. Never inherit an independent mode in worker processes."""
    mode = env.get('ACCERL_EARLY_REFILL', 'off')
    if mode == 'off':
        return mode
    if (mode not in ('shadow', 'limited', 'first-two') or not pipeline.model_free
            or not pipeline.initial_state_enabled or pipeline.initial_state_count != 500
            or benchmark != 'libero_spatial' or env.get('ACCERL_ALL_SPATIAL_TASKS') != '1'
            or pipeline.train_task_id is not None or pipeline.train_task_ids is not None
            or env.get('ACCERL_ROLLOUT_INVENTORY_GATE') != '1'
            or env.get('ACCERL_TRAINER_YIELD_GATE') == '1'
            or env.get('ACCERL_TRAINER_YIELD_CONTROL') not in (None, 'off')):
        raise ValueError('Early refill requires gated ten-task Spatial without trainer yield')
    return mode


class RealCollectionCoordinator:
    def __init__(self, pipeline_config, *, real_episodes_per_minute=0., early_refill='off'):
        self.pipeline_config = PipelineBudgetConfig.from_json(pipeline_config)
        if not self.pipeline_config.model_free:
            raise ValueError('RealCollectionCoordinator requires model_free collection')
        self.initial_state_scheduler = None
        self.initial_state_pool = None
        self.pipeline_stopped = False
        self._paused = False
        self._gate_revision = 0
        self._gate_closed_since = None
        self._gate_closed_seconds = 0.
        self._gate_deferred_polls = 0
        self._gate_transitions = 0
        self._episode_rate = _episode_rate(real_episodes_per_minute)
        if early_refill not in ('off', 'shadow', 'limited', 'first-two') or (self._episode_rate and early_refill != 'off'):
            raise ValueError('Invalid early refill mode or incompatible fixed episode rate')
        self._early_refill = early_refill
        self._first_eligible_version = None
        self._gate_policy = self._gate_stock = None
        self._refill = dict(mode=early_refill, candidate_versions=0, grants=0, version_grants=0,
                            last_candidate=None, last_grant=None)
        self._refill_events = deque(maxlen=128)
        self._refill_seq = self._refill_dropped = 0
        self._last_poll_key = None
        self._granted_tokens = {}
        self._episode_interval = 60. / self._episode_rate if self._episode_rate else 0.
        self._next_episode_at = float('-inf')
        self._rate_deferred_polls = 0
        self._rate_idle_budget = None
        self._leases = {}
        self._next_token = 0
        self._completed_ids = set()
        self._counts = dict(real_admitted=0, real_completed=0, real_cancelled=0)
        self._versions = None
        self._failure = None

    def _initial_state_owner(self, pool):
        if not self.pipeline_config.initial_state_enabled:
            return None
        if not isinstance(pool, dict):
            raise ValueError('Explicit initial-state allocation requires simulator pool metadata')
        if pool.get('count') != self.pipeline_config.initial_state_count:
            raise ValueError('Loaded initial-state pool count differs from the experiment configuration')
        if self.pipeline_config.train_task_id is not None and pool.get('task_suite') != 'libero_10':
            raise ValueError('Selected-task training requires the original LIBERO-10 registry')
        if self.pipeline_config.train_task_ids is not None and pool.get('task_suite') != 'libero_spatial':
            raise ValueError('Spatial subset training requires the original Spatial registry')
        for name, minimum in (('max_action_steps', 1), ('reset_steps', 0)):
            if type(pool.get(name)) is not int or pool[name] < minimum:
                raise ValueError('Initial-state pool has invalid ' + name)
        horizons = self.pipeline_config.real_training_action_horizons_by_task
        horizon = max(horizons) if horizons else self.pipeline_config.real_training_action_horizon
        if horizon is not None and pool['max_action_steps'] != horizon:
            raise ValueError('Real workers must apply the configured training horizon before reporting their pool')
        if self.initial_state_pool is not None and pool != self.initial_state_pool:
            raise ValueError('Real workers loaded different initial-state pools or horizons')
        if self.initial_state_scheduler is None:
            state_horizons = None
            if pool['count'] == 500:
                from initial_state_env import spatial_pool_digest
                from libero_benchmark import SUPPORTED_BENCHMARKS, benchmark_action_horizon
                task_suite = pool.get('task_suite')
                if (task_suite not in SUPPORTED_BENCHMARKS or
                        spatial_pool_digest(pool.get('task_names'), pool.get('task_pools'), task_suite=task_suite) != pool['sha256']):
                    raise ValueError('Spatial collection requires its task-indexed initial-state registry')
                expected_benchmark_horizon = benchmark_action_horizon(task_suite)
                if horizons:
                    state_horizons = []
                    for task, deadline in enumerate(horizons):
                        task_pool = pool['task_pools'][str(task)]
                        if (task_pool.get('max_action_steps') != deadline
                                or task_pool.get('benchmark_action_horizon') != expected_benchmark_horizon
                                or task_pool.get('reset_steps') != pool['reset_steps']):
                            raise ValueError(f'Spatial task {task} horizon or reset differs from configuration')
                        state_horizons.extend([deadline] * task_pool['count'])
            # JSON metadata is the only pool material admitted; state arrays stay
            # in each simulator, and the asset digest identifies their contents.
            copied_pool = json.loads(json.dumps(pool, allow_nan=False))
            directory = os.environ.get('ACCERL_DATA_DIR')
            checkpoint = Path(directory) / 'initial_state_queue.json' if directory else None
            self.initial_state_scheduler = InitialStateScheduler(
                state_count=pool['count'], seed=self.pipeline_config.initial_state_seed,
                max_env_steps=self.pipeline_config.real_env_step_budget,
                checkpoint_path=checkpoint, state_asset_sha256=pool['sha256'],
                action_horizons_by_state=state_horizons,
                policy_action_budget=int(os.environ["ACCERL_POLICY_ACTION_BUDGET"])
                                    if "ACCERL_POLICY_ACTION_BUDGET" in os.environ else None,
                train_task_id=self.pipeline_config.train_task_id,
                train_task_ids=self.pipeline_config.train_task_ids,
                wal_compact_interval_seconds=15.0)
            self.initial_state_pool = copied_pool
        return self.initial_state_scheduler

    def _check_leases(self):
        if self._failure is not None:
            raise PipelineBudgetError(self._failure)
        stale = [row['token'] for row in self._leases.values()
                 if time.monotonic() - row['acquired_at'] > self.pipeline_config.lease_timeout_seconds]
        if stale:
            self._failure = 'Real collection leases expired; refusing silent retry: %s' % stale
            raise LeaseExpiredError(self._failure)

    def initialize_initial_state_pool(self, pool):
        """Register validated simulator metadata without allocating a real episode."""
        self._check_leases()
        if not isinstance(pool, dict):
            raise ValueError('Explicit initial-state allocation requires simulator pool metadata')
        training_pool = deepcopy(pool)
        horizon = self.pipeline_config.real_training_action_horizon
        horizons = self.pipeline_config.real_training_action_horizons_by_task
        if horizons:
            horizon = max(horizons)
            for task, deadline in enumerate(horizons):
                task_pool = training_pool['task_pools'][str(task)]
                task_pool.setdefault('benchmark_action_horizon', task_pool['max_action_steps'])
                task_pool['max_action_steps'] = deadline
        if horizon is not None:
            benchmark_horizon = training_pool.get('benchmark_action_horizon',
                                                 training_pool.get('max_action_steps'))
            if type(benchmark_horizon) is not int or horizon > benchmark_horizon:
                raise ValueError('Real training horizon exceeds the validated benchmark horizon')
            # Match initial_state_pool_metadata after the real worker applies
            # set_real_training_action_horizon, retaining benchmark provenance.
            training_pool['benchmark_action_horizon'] = benchmark_horizon
            training_pool['max_action_steps'] = horizon
        self._initial_state_owner(training_pool)
        return self.initial_state_checkpoint()

    def _record_refill(self, reason, status=None, **extra) -> None:
        """One entry per changed decision input, plus each admitted lease and its outcome."""
        if self._early_refill == 'off':
            return
        version = self._versions[0] if self._versions else None
        if status is not None:
            key = (version, self._gate_revision, len(self._leases), len(self._granted_tokens),
                   reason, self._refill['version_grants'])
            if key == self._last_poll_key:
                return
            self._last_poll_key = key
            extra.update(env_steps_left=status.get('available_env_steps'),
                         policy_actions_done=status.get('known_action_steps'),
                         policy_action_budget=status.get('policy_action_budget'))
        self._refill_seq += 1
        if len(self._refill_events) == self._refill_events.maxlen:
            self._refill_dropped += 1
        self._refill_events.append(dict(seq=self._refill_seq, ts_ns=time.time_ns(), reason=reason,
            policy_version=version, gate_policy_version=self._gate_policy, revision=self._gate_revision,
            closed=self._gate_closed_since is not None, eligible_next=self._gate_stock,
            gate_transitions=self._gate_transitions, active_refill=len(self._granted_tokens),
            active_real=len(self._leases), pending_episode_count=0, **extra))

    def _settle_refill(self, token, reason, **details):
        entry = self._granted_tokens.pop(token, None)
        if entry is not None:
            self._record_refill(reason, **entry, **details)

    def _refill_candidate(self, status):
        # Only the serialized lease owner can observe the live count. The model-free
        # coordinator has no pending episode queue. Include any recovered reservations.
        if self._early_refill == 'off' or not self._versions or self._versions[0] < 8:
            return None
        if self._gate_policy != self._versions[0] or self._gate_stock is None:
            return self._record_refill('stale_snapshot', status)
        if self._gate_stock > 1152:
            return self._record_refill('high_stock', status)
        if self._refill['version_grants'] >= 2:
            return self._record_refill('version_cap', status)
        if max(len(self._leases), status.get('episodes_inflight', 0)) > 2:
            return self._record_refill('inflight', status)
        if status.get('recovery_required_tokens'):
            return self._record_refill('recovery', status)
        if status and status['available_env_steps'] <= self.initial_state_pool['reset_steps']:
            return self._record_refill('env_budget', status)
        if 'policy_action_budget' in status:
            reserved = sum(x['initial_state']['max_action_steps'] for x in self._leases.values())
            if status['known_action_steps'] + reserved >= status['policy_action_budget']:
                return self._record_refill('action_budget', status)
        # A publication, reservation or arrival can change inventory repeatedly
        # within one closure. Never restart the window on a revision or log flush.
        if self._early_refill == 'first-two':
            if self._first_eligible_version is None:
                self._first_eligible_version = self._gate_policy
            if self._gate_policy > self._first_eligible_version + 1:
                return self._record_refill('window_expired', status,
                                           first_eligible_version=self._first_eligible_version)
        self._record_refill('candidate', status)
        candidate = dict(policy_version=self._gate_policy, revision=self._gate_revision,
                         eligible_next=self._gate_stock, active_real=len(self._leases),
                         pending_episode_count=0)
        prior = self._refill['last_candidate']
        if prior is None or prior['policy_version'] != self._gate_policy:
            self._refill['candidate_versions'] += 1
            self._refill['last_candidate'] = candidate
        return candidate if self._early_refill in ('limited', 'first-two') else None

    def acquire_real(self, worker_id, initial_state_pool=None):
        if self.pipeline_stopped:
            return {'stopped': True}
        self._check_leases()
        owner = self._initial_state_owner(initial_state_pool)
        worker_id = str(worker_id)
        for row in self._leases.values():
            if row['worker_id'] == worker_id:
                return deepcopy(row)
        if self._paused:
            return None
        if self._episode_interval and time.monotonic() < self._next_episode_at:
            # 等待期间不占用初态或预算。最后一个回合结束后仍须向采集端报告预算耗尽。
            if not self._leases and owner is not None and self._rate_idle_budget is None:
                status = owner.status()
                self._rate_idle_budget = status if self._budget_exhausted(status) else {}
            if self._rate_idle_budget:
                return {'budget_exhausted': True, 'status': self._rate_idle_budget}
            self._rate_deferred_polls += 1
            return None
        if owner is not None:
            status = owner.status()
            if self._budget_exhausted(status):
                return {'budget_exhausted': True, 'status': status}
        active_count = status['episodes_inflight'] if owner is not None else len(self._leases)
        if active_count >= self.pipeline_config.max_real_in_flight:
            return None
        # 只挡新回合。已分配的初态、在途动作和预算收尾照常处理。
        grant = None
        if self._gate_closed_since is not None:
            grant = self._refill_candidate(status if owner is not None else {})
            if grant is None:
                self._gate_deferred_polls += 1
                return None
        initial_state = None
        if owner is not None:
            action_limit = initial_state_pool['max_action_steps']
            if self.pipeline_config.real_collection_action_limit is not None:
                action_limit = min(action_limit, self.pipeline_config.real_collection_action_limit)
            initial_state = owner.acquire(worker_id, max_action_steps=action_limit,
                                          reset_steps=initial_state_pool['reset_steps'])
            if initial_state is None:
                return None
        self._next_token += 1
        lease = dict(token='real:%d' % self._next_token, worker_id=worker_id,
                     acquired_at=time.monotonic())
        if initial_state is not None:
            lease['initial_state'] = initial_state
        self._leases[lease['token']] = lease
        self._counts['real_admitted'] += 1
        if grant is not None:
            self._refill['grants'] += 1
            self._refill['version_grants'] += 1
            self._refill['last_grant'] = grant
            evidence = dict(allocation_id=(initial_state or {}).get('allocation_id'),
                            granted_version=grant['policy_version'], granted_ns=time.time_ns())
            self._granted_tokens[lease['token']] = evidence
            self._record_refill('granted', **evidence)
        if self._episode_interval:
            self._next_episode_at = lease['acquired_at'] + self._episode_interval
            self._rate_idle_budget = None
        return deepcopy(lease)

    def finish_real_episode(self, token, payload):
        if self.pipeline_stopped:
            return {'stopped': True, 'discarded_episode': payload['episode_id']}
        self._check_leases()
        if not isinstance(payload, dict) or set(payload) != {'episode_id', 'metadata'}:
            raise ValueError('Real collection completion accepts episode identity and metadata only')
        episode_id, metadata = payload['episode_id'], payload['metadata']
        if not isinstance(episode_id, str) or not episode_id or episode_id in self._completed_ids:
            raise ValueError('Real collection requires a unique nonempty episode identity')
        if not isinstance(metadata, dict):
            raise ValueError('Real collection completion requires metadata')
        assigned = self._leases[token].get('initial_state')
        if assigned is not None:
            digest = metadata.get('initial_state_hash')
            reason = metadata.get('termination_reason')
            versions = metadata.get('policy_versions', [])
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in '0123456789abcdef' for char in digest)):
                raise ValueError('Initial-state completion must retain a SHA256 identity')
            if not isinstance(reason, str) or not reason or len(reason) > 128:
                raise ValueError('Termination reason must be a short string')
            if not isinstance(versions, list) or any(type(value) is not int or value < 0 for value in versions):
                raise ValueError('Policy publication evidence must be a list of nonnegative versions')
            for name, field in (('initial_state_id', 'initial_state_id'), ('env_seed', 'env_seed'),
                                ('reset_env_steps', 'reset_steps')):
                if type(metadata.get(name)) is not int or metadata[name] != assigned[field]:
                    raise ValueError('Collected %s does not match its global assignment' % name)
            task_metadata = {}
            from libero_benchmark import SUPPORTED_BENCHMARKS
            pool_suite = self.initial_state_pool.get('task_suite')
            if pool_suite in SUPPORTED_BENCHMARKS:
                from initial_state_env import spatial_task_state
                task, local = spatial_task_state(assigned['initial_state_id'])
                if (metadata.get('task_suite') != pool_suite
                        or type(metadata.get('task_id')) is not int or metadata['task_id'] != task
                        or type(metadata.get('task_initial_state_id')) is not int
                        or metadata['task_initial_state_id'] != local):
                    raise ValueError('Collected task or local initial state does not match its global lease')
                task_metadata = dict(task_suite=pool_suite, task_id=task, task_initial_state_id=local)
                if self.pipeline_config.real_training_action_horizons_by_task is not None:
                    horizon = self.pipeline_config.real_training_action_horizons_by_task[task]
                    limit = assigned['max_action_steps']
                    if metadata.get('task_action_horizon') != horizon or metadata.get('budget_action_limit') != limit:
                        raise ValueError('Collected horizon or budget limit does not match its Spatial assignment')
                    if reason in ('real_env_budget', 'task_horizon') and (
                            metadata['action_steps'] != limit or metadata['success']
                            or (reason == 'real_env_budget') != (limit < horizon)):
                        raise ValueError('Termination reason disagrees with the Spatial horizon and budget')
                    task_metadata.update(task_action_horizon=horizon, budget_action_limit=limit)
            # Whitelist the same small completion evidence as EpisodeReplayMixin.
            # The scheduler validates measured consumption before any lease is freed.
            self.initial_state_scheduler.finish(assigned['token'],
                action_steps=metadata['action_steps'], reset_steps=metadata['reset_env_steps'],
                success=metadata['success'], episode_id=episode_id,
                initial_state_hash=metadata['initial_state_hash'],
                termination_reason=metadata['termination_reason'],
                policy_versions=metadata.get('policy_versions', []), **task_metadata)
        del self._leases[token]
        self._settle_refill(token, 'completed', episode_id=episode_id,
                            action_steps=metadata.get('action_steps'))
        self._completed_ids.add(episode_id)
        self._counts['real_completed'] += 1
        return {'episode_id': episode_id}

    def cancel_real(self, token):
        if self.pipeline_stopped:
            return {'stopped': True}
        assigned = self._leases[token].get('initial_state')
        if assigned is not None:
            self.initial_state_scheduler.cancel(assigned['token'], reason='producer_failure')
        del self._leases[token]
        self._settle_refill(token, 'cancelled')
        self._counts['real_cancelled'] += 1
        return self.pipeline_status()

    def initial_state_checkpoint(self):
        if self.initial_state_scheduler is not None:
            self.initial_state_scheduler.flush()
        return dict(enabled=self.pipeline_config.initial_state_enabled,
                    pool=deepcopy(self.initial_state_pool),
                    scheduler=self.initial_state_scheduler.snapshot() if self.initial_state_scheduler else None)

    def pipeline_status(self, *, drain_refill_log=False):
        self._check_leases()
        states = self.initial_state_scheduler.status() if self.initial_state_scheduler else {}
        extra = {}
        if self._early_refill != 'off':
            extra['early_refill'] = dict(deepcopy(self._refill),
                current_version=self._versions[0] if self._versions else None,
                gate_policy_version=self._gate_policy, eligible_next=self._gate_stock)
            if drain_refill_log:
                extra['early_refill'].update(events=list(self._refill_events),
                                             dropped_events=self._refill_dropped,
                                             outstanding=len(self._granted_tokens))
                self._refill_events.clear()
        return dict(budget=dict(config=self.pipeline_config.to_dict(),
                    active_real=len(self._leases), active_imagine=0,
                    reserved_frame_bytes=0, pending_episode_count=0, pending_seed_count=0,
                    stopped=self.pipeline_stopped, failure=self._failure, paused=self._paused,
                    budget_exhausted=self._budget_exhausted(states),
                    reset_steps=self.initial_state_pool['reset_steps'] if self.initial_state_pool else None,
                    rollout_gate_closed=self._gate_closed_since is not None,
                    rollout_gate_closed_seconds=self._gate_closed_seconds + (
                        time.monotonic() - self._gate_closed_since if self._gate_closed_since is not None else 0.),
                    rollout_gate_transitions=self._gate_transitions,
                    rollout_gate_deferred_polls=self._gate_deferred_polls,
                    real_episodes_per_minute=self._episode_rate,
                    real_rate_deferred_polls=self._rate_deferred_polls,
                    real_rate_wait_seconds=max(0., self._next_episode_at - time.monotonic()),
                    **extra, **self._counts), initial_states=states,
                    frames={'resident_frame_bytes': 0}, train_windows=0, eval_windows=0, pending_draws=0)

    def _budget_exhausted(self, states):
        return bool(states and self.initial_state_pool and not self._failure
            and not self._leases and not states['episodes_inflight']
            and not states['reserved_env_steps'] and not states['episodes_cancelled']
            and not states['conservative_unknown_env_steps']
            and not states['recovery_required_tokens']
            and states['available_env_steps'] <= self.initial_state_pool['reset_steps'])

    def set_rollout_gate(self, revision, closed, policy_version=None, eligible_next=None):
        # Replay 是唯一发布方。迟到的旧通知不能覆盖较新的准入状态。
        if self._episode_rate:
            raise ValueError('The fixed real episode rate and Replay inventory gate are mutually exclusive')
        if revision <= self._gate_revision:
            return
        if self._early_refill != 'off':
            if (policy_version is not None and (type(policy_version) is not int or policy_version < 0)
                    or type(eligible_next) is not int or eligible_next < 0):
                raise ValueError('Expected versioned inventory for early refill')
            self._gate_policy, self._gate_stock = policy_version, eligible_next
        self._gate_revision = revision
        if closed == (self._gate_closed_since is not None):
            return
        self._gate_transitions += 1
        self._first_eligible_version = None
        now = time.monotonic()
        if closed:
            self._gate_closed_since = now
        else:
            self._gate_closed_seconds += now - self._gate_closed_since
            self._gate_closed_since = None

    def set_paused(self, paused):
        """Pause new admissions; existing leases retain identity and can finish."""
        if type(paused) is not bool:
            raise ValueError('paused must be boolean')
        self._check_leases()
        self._paused = paused
        return self.pipeline_status()

    def stop_pipeline(self):
        # A stop cannot prove how far an active simulator stepped. Charge every
        # remaining reservation conservatively before discarding its local lease.
        for token in list(self._leases):
            self.cancel_real(token)
        if self.initial_state_scheduler is not None:
            self.initial_state_scheduler.flush()
        self.pipeline_stopped = True
        # Include settlements after the last periodic log in the existing stop reply.
        return self.pipeline_status(drain_refill_log=self._early_refill != 'off')

    def set_fresh_replay_versions(self, policy, world=0):
        if type(policy) is not int or policy < 0 or type(world) is not int or world != 0:
            raise ValueError('Model-free publication requires a nonnegative Policy version and no World version')
        if self._versions is not None and policy < self._versions[0]:
            raise ValueError('Policy publication versions cannot move backwards')
        if self._versions is None or self._versions[0] != policy:
            self._refill['version_grants'] = 0
        self._versions = policy, 0
        return {'production_versions': [policy, 0]}
