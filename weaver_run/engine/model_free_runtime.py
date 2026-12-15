"""Driver-only admission and finite validation; no model state is reconstructed."""
from pathlib import Path
import json
import time

from model_free_control import ModelFreeControl, collection_budget
from model_free_success import validate_model_free_success


class ValidationInterrupted(Exception):
    pass


class ModelFreeRuntime:
    def __init__(self, *, ray, collector, replay, stats_actor, inference_pool, worker_refs, cfg,
                 benchmark, dtype, render_bindings, environment, config, writer,
                 experiment, requested_stop, global_batch_size, max_policy_updates=None):
        if max_policy_updates is not None and (type(max_policy_updates) is not int or max_policy_updates <= 0):
            raise ValueError('max_policy_updates must be a positive integer')
        self.ray, self.collector, self.replay = ray, collector, replay
        self.stats_actor = stats_actor
        self.reported_thresholds = set()
        self.inference_pool, self.worker_refs = inference_pool, worker_refs
        self.cfg, self.benchmark, self.dtype = cfg, benchmark, dtype
        self.render_bindings, self.environment = render_bindings, environment
        self.control = ModelFreeControl(config)
        self.writer, self.experiment = writer, experiment
        self.requested_stop, self.global_batch_size = requested_stop, global_batch_size
        self.max_policy_updates = max_policy_updates
        self.sleep = time.sleep
        self.last_budget, self.last_result = None, None

    def status(self):
        status = self.ray.get(self.collector.pipeline_status.remote(), timeout=15)
        self.last_budget = collection_budget(status)
        return status

    def check_workers(self):
        if self.worker_refs:
            ready, _ = self.ray.wait(self.worker_refs, timeout=0, num_returns=1)
            if ready:
                self.ray.get(ready[0])
                raise RuntimeError('A real collection worker exited at the pre-update boundary')

    def rollout_success(self):
        snapshot = validate_model_free_success(
            self.ray.get(self.stats_actor.get_model_free_success.remote(), timeout=15))
        for label, crossing in snapshot['crossings'].items():
            if label not in self.reported_thresholds:
                self.experiment.event('model_free_rollout_success_milestone', ts_ns=crossing['observed_ns'],
                    details=dict(crossing, threshold_percent=int(label)))
                self.experiment.flush()
                self.reported_thresholds.add(label)
        return snapshot

    def completion_fields(self):
        self.status()
        return dict(model_free=True, budget_status=self.last_budget,
                    fixed_validation=self.control.summary(), model_free_success=self.rollout_success())

    def boundary_reason(self, policy_step=None):
        self.check_workers()
        self.status()
        success = self.rollout_success()
        if self.requested_stop():
            return 'requested_stop'
        if 'policy_action_budget' in self.last_budget:
            if (self.last_budget['known_action_steps'] == self.last_budget['policy_action_budget']
                    and self.last_budget['active_real'] == 0 and self.last_budget['episodes_inflight'] == 0):
                return 'policy_action_budget_exhausted'
        elif '99' in success['crossings']:
            return 'rollout_success_target_reached'
        if self.max_policy_updates is not None and policy_step is not None and policy_step >= self.max_policy_updates:
            return 'policy_update_cap_reached'
        if self.last_budget['budget_exhausted']:
            return 'real_budget_exhausted'
        return None

    def before_update(self, policy_step, prepare_update=None):
        """Only return None after one full cohort is reserved and safe to dispatch."""
        started = time.monotonic()
        shortage_started = None
        not_ready_polls = 0
        while True:
            reason = self.boundary_reason(policy_step)
            if reason is not None:
                return reason
            if (self.environment.get('ACCERL_SPATIAL_SHORT_RUN') == '1'
                    and 'train_task_subset_scope' in self.last_budget and self._short_subset_stop()):
                return 'requested_stop'
            if self.control.should_validate(self.last_budget['consumed_env_steps'], policy_step):
                validation_started = time.monotonic()
                try:
                    self.validate(policy_step)
                except ValidationInterrupted:
                    return 'requested_stop'
                # The validation pause has independent simulator and drain deadlines.
                validation_seconds = time.monotonic() - validation_started
                started += validation_seconds
                if shortage_started is not None:
                    shortage_started += validation_seconds
                reason = self.boundary_reason(policy_step)
                if reason is not None:
                    return reason
            admission = self.ray.get(
                self.replay.admit_model_free_batch.remote(self.global_batch_size), timeout=30)
            observed = time.monotonic()
            if admission['ready']:
                shortage_wait = 0. if shortage_started is None else observed - shortage_started
                dispatch = False
                try:
                    if prepare_update is not None:
                        prepare_update(policy_step + 1)
                # 校准期间采集还在继续。若刚达标，归还已预留的这一批。
                    reason = self.boundary_reason(policy_step)
                    if reason is None:
                        stamp = {}
                        progress = {}
                        if self.environment.get('ACCERL_SUPPLY_PROGRESS_PAGE'):
                            from supply_progress import current
                            supply = current().admit(admission['reservation_token'], policy_step+1)
                            stamp['ts_ns'] = supply['t0_ns']
                            progress['supply_progress'] = supply
                        self.experiment.event('model_free_update_admitted', **stamp, details={
                            **progress,
                            'policy_step': policy_step + 1, **admission,
                            'not_ready_polls': not_ready_polls, 'shortage_wait_seconds': shortage_wait})
                        dispatch = True
                    return reason
                finally:
                    if not dispatch:
                        self.ray.get(self.replay.cancel_model_free_admission.remote(
                            admission['reservation_token']), timeout=30)
            not_ready_polls += 1
            if shortage_started is None:
                shortage_started = observed
            if observed - started > 3600:
                raise TimeoutError('Model-free Replay did not supply a complete eligible cohort in 3600 seconds')
            self.sleep(.25)

    def _short_subset_stop(self):
        """Pause admission before the normal window stop flag can cancel in-flight tasks."""
        from spatial_short_run import SUBSET_DRAIN_REQUEST, SUBSET_DRAIN_ACK, SUBSET_DRAIN_SECONDS
        directory = Path(self.environment['ACCERL_DATA_DIR'])
        request_file = directory / SUBSET_DRAIN_REQUEST
        if not request_file.is_file():
            return False
        request = json.loads(request_file.read_bytes())
        if (request.get('run_id') != self.environment['ACCERL_RUN_ID']
                or request.get('task_ids') != self.last_budget['train_task_subset_scope']['task_ids']
                or type(request.get('trigger_ns')) is not int):
            raise ValueError('Short-run drain request differs from the active training run')
        from frozen_policy_eval import atomic_json
        self.ray.get(self.collector.set_paused.remote(True), timeout=15)
        try:
            self.drain(timeout=SUBSET_DRAIN_SECONDS)
        except ValidationInterrupted:
            return True
        if not self.last_budget['paused']:
            raise RuntimeError('Collector reopened during the short-run drain')
        atomic_json(directory / SUBSET_DRAIN_ACK, request)
        # Only the normal queue stop command may end this run. Never infer
        # successful completion from the drain acknowledgement alone.
        deadline = time.monotonic() + 30
        while not self.requested_stop():
            self.check_workers()
            if time.monotonic() >= deadline:
                raise TimeoutError('Missing queue stop after the short-run drain')
            self.sleep(.25)
        return True

    def drain(self, *, timeout=1800):
        """Wait for every admitted real lease, including its acknowledged statistics."""
        deadline = time.monotonic() + timeout
        while True:
            if self.requested_stop():
                raise ValidationInterrupted()
            self.check_workers()
            self.status()
            if all(self.last_budget[key] == 0 for key in
                   ('active_real', 'episodes_inflight', 'reserved_env_steps')):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('Existing real episodes did not drain at the Policy boundary')
            self.sleep(.25)

    def validate(self, policy_step, *, force=False):
        self.status()
        consumed = self.last_budget['consumed_env_steps']
        if not self.control.should_validate(consumed, policy_step, force=force):
            return self.last_result
        if self.requested_stop():
            raise ValidationInterrupted()
        from environment_rendering import render_worker_options, render_backend
        from frozen_policy_eval import atomic_json
        from periodic_fixed_eval import PeriodicFixedEvalWorker
        if render_backend(self.environment) != 'egl':
            raise ValueError('Periodic model-free fixed validation requires EGL')
        data_dir = self.environment.get('ACCERL_DATA_DIR')
        if not data_dir:
            raise ValueError('Periodic fixed validation requires a managed data directory')
        directory = Path(data_dir)
        output = directory / 'fixed_validation'
        output.mkdir(parents=True, exist_ok=True)
        started = time.time()
        activity = dict(run_id=self.environment.get('ACCERL_RUN_ID'), active=True,
            policy_step=policy_step, started_unix_seconds=started,
            deadline_unix_seconds=started + 5400, phase='drain')
        atomic_json(directory / 'fixed_validation_activity.json', activity)
        actor = None
        self.experiment.event('fixed_validation_started', details=activity)
        self.experiment.flush()
        self.ray.get(self.collector.set_paused.remote(True), timeout=15)
        completed = False
        try:
            self.drain()
            # No Real requests, no online Eval, and no update/critic refresh can
            # submit inference while this driver owns the validation boundary.
            self.ray.get([infer.set_training_batch_limit.remote(1)
                          for infer in self.inference_pool], timeout=15)
            options = render_worker_options(self.render_bindings, 0, 'eval-999', environ=self.environment)
            actor = self.ray.remote(PeriodicFixedEvalWorker).options(max_concurrency=2, **options).remote(
                self.inference_pool[0], self.cfg, self.benchmark, self.dtype)
            activity['phase'] = 'evaluate'
            atomic_json(directory / 'fixed_validation_activity.json', activity)
            pool = self.ray.get(self.collector.initial_state_checkpoint.remote(), timeout=15).get('pool')
            evaluation = actor.run.remote(policy_step, timeout_seconds=3600, expected_pool=pool)
            deadline = time.monotonic() + 3600
            while True:
                if self.requested_stop():
                    self.ray.get(actor.stop.remote(), timeout=15)
                    raise ValidationInterrupted()
                self.check_workers()
                ready, _ = self.ray.wait([evaluation], timeout=1, num_returns=1)
                if ready:
                    result = self.ray.get(evaluation)
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('Periodic fixed validation exceeded 3600 seconds')
            if (result.get('complete') is not True or result.get('completed_cases') != 50
                    or result.get('num_cases') != 50 or result.get('policy_version') != policy_step):
                raise RuntimeError('Incomplete or wrong-version fixed validation')
            if self.last_result is not None and result['protocol_sha256'] != self.last_result['protocol_sha256']:
                raise RuntimeError('Fixed validation case protocol changed between checkpoints')
            if self.last_result is not None and any(
                    result['initial_state_pool'][key] != self.last_result['initial_state_pool'][key]
                    for key in ('count', 'shape', 'sha256')):
                raise RuntimeError('Fixed validation initial-state asset changed between checkpoints')
            self.ray.get(self.collector.initialize_initial_state_pool.remote(
                result['initial_state_pool']), timeout=15)
            self.status()
            summary = self.control.observe(result['success_count'], policy_step=policy_step,
                consumed_env_steps=self.last_budget['consumed_env_steps'], cases=50)
            self.last_result = result
            record = dict(result, control=summary, budget_status=self.last_budget,
                          validation_seconds=time.time() - started)
            atomic_json(output / ('P%d.json' % policy_step), record)
            atomic_json(output / 'latest.json', record)
            self.experiment.event('fixed_validation_completed', details=record)
            for name, value in (('Success_Rate', result['success_rate']),
                                ('Success_Count', result['success_count']),
                                ('Budget_Env_Steps', self.last_budget['consumed_env_steps']),
                                ('Duration_Seconds', record['validation_seconds'])):
                self.writer.add_scalar('FixedValidation/' + name, value, policy_step)
            self.writer.flush()
            self.experiment.flush()
            completed = True
            return result
        finally:
            # This actor owns only a temporary simulator. No trainer is killed,
            # no optimizer/Replay is reloaded, and no active collective exists.
            try:
                if actor is not None:
                    self.ray.kill(actor, no_restart=True)
                self.ray.get([infer.set_training_batch_limit.remote(2)
                              for infer in self.inference_pool], timeout=15)
            finally:
                resume = (completed and not force and not self.requested_stop()
                          and '99' not in self.rollout_success()['crossings'])
                self.ray.get(self.collector.set_paused.remote(not resume), timeout=15)
                activity.update(active=False, finished_unix_seconds=time.time())
                atomic_json(directory / 'fixed_validation_activity.json', activity)

    def finish(self, policy_step):
        # Disable new leases even when fixed validation is disabled or this
        # version has already been evaluated. stop_pipeline cancels live leases.
        self.ray.get(self.collector.set_paused.remote(True), timeout=15)
        try:
            self.drain()
            self.validate(policy_step, force=True)
        except ValidationInterrupted:
            pass
        self.check_workers()
        stopped = self.ray.get(self.collector.stop_pipeline.remote(), timeout=30)
        if self.environment.get('ACCERL_EARLY_REFILL', 'off') != 'off':
            budget = stopped['budget']
            if not budget['stopped'] or budget['active_real'] or budget['early_refill']['outstanding']:
                raise RuntimeError('Incomplete early refill shutdown')
            self.experiment.event('early_refill_final', details=dict(
                policy_step=policy_step, budget=dict(early_refill=budget['early_refill'])))
        return self.completion_fields()
