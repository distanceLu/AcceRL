"""Budget/stop decisions happen before collective-producing epoch RPCs."""
from types import SimpleNamespace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from model_free_runtime import ModelFreeRuntime
from model_free_control import ModelFreeControl, ModelFreeControlConfig


def rollout_snapshot(percent=0, run_started_ns=1000000000):
    def row(episodes, successes):
        return dict(window_size=1000, window_episodes=min(episodes, 1000),
                    window_successes=successes, success_rate=successes / 1000,
                    total_episodes_processed=episodes, total_env_steps=episodes,
                    observed_ns=run_started_ns + episodes * 1000000,
                    run_started_ns=run_started_ns, elapsed_seconds=episodes / 1000)
    crossings = {}
    if percent >= 98:
        crossings['98'] = row(1000, 980)
    if percent >= 99:
        crossings['99'] = row(1010, 990)
    return dict(row(1030, 989) if percent == 99 else row(1000, 980) if percent == 98
                else row(0, 0), crossings=crossings)


class Method:
    def __init__(self, fn): self.remote = fn


class RuntimeTests(unittest.TestCase):
    def test_short_subset_finishes_inflight_before_standard_stop(self):
        from spatial_short_run import subset_drain_pending
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            run = self.runtime()
            run.environment.update(ACCERL_DATA_DIR=temp, ACCERL_RUN_ID='mine', ACCERL_SPATIAL_SHORT_RUN='1')
            state = run.status()
            tasks = [5, 7, 8]
            state['initial_states'].update(train_task_ids=tasks, policy_actions_by_task={},
                state_count=500, state_asset_sha256='a'*64, episodes_assigned=2, episodes_completed=1,
                known_action_steps=100, known_reset_steps=10, completed_state_counts={},
                assigned_state_counts={}, episodes_inflight=1, reserved_env_steps=220)
            state['budget'].update(active_real=1)
            receipt = dict(run_id='mine', stop_trigger=dict(reason='short_steady_window_elapsed', at_ns=123))
            self.assertTrue(subset_drain_pending(directory, receipt, tasks, elapsed=0, interrupted=False))
            calls = []
            def pause(value):
                self.assertTrue(value)
                state['budget']['paused'] = True
                calls.append('pause')
            def await_stop(seconds):
                self.assertTrue(state['budget']['paused'])
                if state['budget']['active_real']:
                    self.assertTrue(subset_drain_pending(directory, receipt, tasks, elapsed=1, interrupted=False))
                    state['budget']['active_real'] = 0
                    state['initial_states'].update(episodes_inflight=0, reserved_env_steps=0, episodes_completed=2)
                    calls.append('completed')
                else:
                    self.assertFalse(subset_drain_pending(directory, receipt, tasks, elapsed=2, interrupted=False))
                    calls.append('stop_requested')
            run.collector.set_paused = Method(pause)
            run.sleep = await_stop
            run.requested_stop = lambda: 'stop_requested' in calls
            self.assertEqual(run.before_update(57), 'requested_stop')
            self.assertEqual(calls, ['pause', 'completed', 'stop_requested'])
            self.assertEqual(self.admissions, [])
            run.collector.stop_pipeline = Method(lambda: calls.append('stop_pipeline'))
            fields = run.finish(57)
            self.assertEqual(calls[-1], 'stop_pipeline')
            self.assertEqual(fields['budget_status']['train_task_subset_scope']['completed_episodes'], 2)
            self.assertEqual(fields['budget_status']['episodes_cancelled'], 0)

    def test_subset_drain_does_not_delay_fault_manual_stop_or_other_workloads(self):
        from spatial_short_run import subset_drain_pending, SUBSET_DRAIN_SECONDS, SAVE_RESERVE_SECONDS
        self.assertLess(SUBSET_DRAIN_SECONDS, SAVE_RESERVE_SECONDS)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for reason, tasks, interrupted in [('short_steady_window_elapsed', None, False),
                                               ('short_steady_window_elapsed', [5,7,8], True),
                                               ('exact_user_stop_flag', [5,7,8], False),
                                               ('runner_error_state', [5,7,8], False),
                                               ('spatial_comparison_wall_limit', [5,7,8], False)]:
                receipt = dict(run_id='mine', stop_trigger=dict(reason=reason, at_ns=123))
                self.assertFalse(subset_drain_pending(directory, receipt, tasks, elapsed=0, interrupted=interrupted))
            self.assertEqual(list(directory.iterdir()), [])
            receipt = dict(run_id='mine', stop_trigger=dict(reason='short_steady_window_elapsed', at_ns=123))
            self.assertTrue(subset_drain_pending(directory, receipt, [5,7,8], elapsed=0, interrupted=False))
            self.assertFalse(subset_drain_pending(directory, receipt, [5,7,8],
                                                  elapsed=SUBSET_DRAIN_SECONDS, interrupted=False))

    def test_explicit_stop_interrupts_subset_drain_and_no_foreign_ack_is_accepted(self):
        from spatial_short_run import subset_drain_pending, SUBSET_DRAIN_ACK
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            tasks = [5, 7, 8]
            receipt = dict(run_id='mine', stop_trigger=dict(reason='short_steady_window_elapsed', at_ns=123))
            self.assertTrue(subset_drain_pending(directory, receipt, tasks, elapsed=0, interrupted=False))
            run = self.runtime()
            run.environment.update(ACCERL_DATA_DIR=temp, ACCERL_RUN_ID='mine', ACCERL_SPATIAL_SHORT_RUN='1')
            run.status()['budget']['active_real'] = 1
            run.last_budget['train_task_subset_scope'] = dict(task_ids=tasks)
            run.sleep = lambda _: setattr(run, 'requested_stop', lambda: True)
            self.assertTrue(run._short_subset_stop())
            self.assertFalse((directory / SUBSET_DRAIN_ACK).exists())
            (directory / SUBSET_DRAIN_ACK).write_text('{"run_id":"other"}')
            with self.assertRaisesRegex(ValueError, 'acknowledgement'):
                subset_drain_pending(directory, receipt, tasks, elapsed=1, interrupted=False)

    def runtime(self, *, exhausted=False, ready=True):
        self.events, self.admissions = [], []
        scheduler = dict(max_env_steps=100, consumed_env_steps=100 if exhausted else 10,
            available_env_steps=0 if exhausted else 90, reserved_env_steps=0,
            episodes_inflight=0, conservative_unknown_env_steps=0, episodes_cancelled=0)
        status = dict(budget=dict(active_real=0, failure=None, paused=False, stopped=False,
                                  reset_steps=10, budget_exhausted=exhausted),
                      initial_states=scheduler, initial_state_pool=dict(reset_steps=10))
        # Coordinator supplies its canonical normalized accounting receipt.
        status['collection_budget'] = dict(initialized=True, **scheduler, active_real=0,
            reset_steps=10, budget_exhausted=exhausted, paused=False, failure=None, stopped=False)
        collector = SimpleNamespace(pipeline_status=Method(lambda: status))
        def admit(count):
            self.admissions.append(count)
            return {'ready': ready}
        replay = SimpleNamespace(admit_model_free_batch=Method(admit))
        ray = SimpleNamespace(get=lambda value, **kw: value, wait=lambda refs, **kw: ([], refs))
        runtime = ModelFreeRuntime(ray=ray, collector=collector, replay=replay,
            stats_actor=SimpleNamespace(get_model_free_success=Method(rollout_snapshot)),
            inference_pool=[], worker_refs=[], cfg=None, benchmark='libero_spatial', dtype=None,
            render_bindings=[], environment={}, config=ModelFreeControlConfig(interval_env_steps=0),
            writer=SimpleNamespace(add_scalar=lambda *a: None, flush=lambda: None),
            experiment=SimpleNamespace(event=lambda *a, **k: self.events.append((a, k)), flush=lambda: None),
            requested_stop=lambda: False, global_batch_size=576)
        self.cancelled = []
        runtime.replay.cancel_model_free_admission = Method(self.cancelled.append)
        runtime.collector.set_paused = Method(lambda paused: None)
        runtime.collector.stop_pipeline = Method(lambda: None)
        return runtime

    def test_latched_99_during_successful_admission_cancels_reservation(self):
        runtime = self.runtime()
        runtime.stats_actor.get_model_free_success = Method(
            lambda: rollout_snapshot(99 if self.admissions else 98))
        def admit(count):
            self.admissions.append(count)
            return dict(ready=True, reservation_token='cohort')
        runtime.replay.admit_model_free_batch = Method(admit)
        self.assertEqual(runtime.before_update(7), 'rollout_success_target_reached')
        self.assertEqual(self.cancelled, ['cohort'])
        self.assertEqual(self.admissions, [576])
        self.assertEqual([event[1]['details']['threshold_percent'] for event in self.events
                          if event[0] == ('model_free_rollout_success_milestone',)], [98, 99])
        runtime.completion_fields()
        self.assertEqual(len(self.events), 2)

    def test_fault_during_batch_configuration_releases_admission_and_propagates(self):
        runtime = self.runtime()
        runtime.replay.admit_model_free_batch = Method(
            lambda count: dict(ready=True, reservation_token='reserved'))
        def fail(step):
            raise RuntimeError('autotune failed')
        with self.assertRaisesRegex(RuntimeError, 'autotune failed'):
            runtime.before_update(1, prepare_update=fail)
        self.assertEqual(self.cancelled, ['reserved'])

    def test_finalization_drains_and_includes_last_real_receipt_with_validation_disabled(self):
        runtime = self.runtime()
        status = runtime.status()
        status['budget']['active_real'] = 1
        calls = []
        def release_lease(seconds):
            self.assertEqual(calls, ['pause'])
            status['budget']['active_real'] = 0
            calls.append('drained')
        def stop_pipeline():
            self.assertEqual(calls, ['pause', 'drained'])
            calls.append('stopped')
        runtime.sleep = release_lease
        runtime.collector.set_paused = Method(lambda value: calls.append('pause') if value else self.fail())
        runtime.collector.stop_pipeline = Method(stop_pipeline)
        runtime.stats_actor.get_model_free_success = Method(
            lambda: rollout_snapshot(99 if 'drained' in calls else 98))
        fields = runtime.finish(2)
        self.assertEqual(calls, ['pause', 'drained', 'stopped'])
        self.assertEqual(fields['budget_status']['active_real'], 0)
        self.assertEqual(fields['model_free_success']['crossings']['99']['total_episodes_processed'], 1010)

    def test_refill_final_uses_stop_reply_without_an_extra_poll(self):
        runtime = self.runtime()
        runtime.environment['ACCERL_EARLY_REFILL'] = 'limited'
        ref = dict(outstanding=0, events=[dict(seq=5)])
        runtime.collector.set_paused = Method(lambda value: self.assertTrue(value))
        runtime.collector.stop_pipeline = Method(lambda: dict(budget=dict(
            stopped=True, active_real=0, early_refill=ref)))
        runtime.finish(9)
        self.assertEqual(self.events, [(('early_refill_final',), dict(
            details=dict(policy_step=9, budget=dict(early_refill=ref))))])
        ref['outstanding'] = 1
        with self.assertRaisesRegex(RuntimeError, 'Incomplete early refill'):
            runtime.finish(10)

    def test_simultaneous_budget_and_rollout_crossing_prefers_rollout(self):
        runtime = self.runtime(exhausted=True)
        runtime.stats_actor.get_model_free_success = Method(lambda: rollout_snapshot(99))
        self.assertEqual(runtime.before_update(7), 'rollout_success_target_reached')
        self.assertEqual(self.admissions, [])

    def test_manual_stop_wins_when_99_has_already_crossed(self):
        runtime = self.runtime(exhausted=True)
        runtime.stats_actor.get_model_free_success = Method(lambda: rollout_snapshot(99))
        runtime.requested_stop = lambda: True
        self.assertEqual(runtime.before_update(7), 'requested_stop')
        self.assertEqual(self.admissions, [])

    def test_exhaustion_never_admits_an_epoch(self):
        runtime = self.runtime(exhausted=True)
        self.assertEqual(runtime.before_update(7), 'real_budget_exhausted')
        self.assertEqual(self.admissions, [])

    def test_manual_stop_never_admits_an_epoch(self):
        runtime = self.runtime()
        runtime.requested_stop = lambda: True
        self.assertEqual(runtime.before_update(7), 'requested_stop')
        self.assertEqual(self.admissions, [])

    def test_complete_reserved_batch_allows_next_epoch(self):
        runtime = self.runtime()
        self.assertIsNone(runtime.before_update(7))
        self.assertEqual(self.admissions, [576])
        receipt = self.events[-1][1]['details']
        self.assertEqual((receipt['not_ready_polls'], receipt['shortage_wait_seconds']), (0, 0.))

    def test_shortage_wait_starts_at_first_negative_reply_and_excludes_validation_and_preparation(self):
        runtime = self.runtime()
        clock = [100.]
        def advance(seconds):
            clock[0] += seconds
        def admit(count):
            self.admissions.append(count)
            advance(7 if len(self.admissions) == 1 else 1)
            return dict(ready=len(self.admissions) == 3, reservation_token='three')
        runtime.replay.admit_model_free_batch = Method(admit)
        runtime.control.should_validate = lambda steps, policy: len(self.admissions) == 1
        runtime.validate = lambda policy: advance(75.)
        runtime.sleep = advance
        with patch('model_free_runtime.time.monotonic', side_effect=lambda: clock[0]):
            self.assertIsNone(runtime.before_update(4, prepare_update=lambda policy: advance(50.)))
        receipt = self.events[-1][1]['details']
        self.assertEqual(receipt['not_ready_polls'], 2)
        self.assertEqual(receipt['shortage_wait_seconds'], 2.5)

    def test_stop_is_polled_while_replay_has_no_cohort(self):
        runtime = self.runtime(ready=False)
        runtime.sleep = lambda seconds: None
        runtime.requested_stop = lambda: bool(self.admissions)
        self.assertEqual(runtime.before_update(7), 'requested_stop')
        self.assertEqual(self.admissions, [576])

    def test_validation_time_does_not_spend_replay_supply_timeout(self):
        runtime = self.runtime(ready=False)
        runtime.control = ModelFreeControl()
        clock = [0.]
        runtime.sleep = lambda seconds: None
        runtime.validate = lambda step: clock.__setitem__(0, clock[0] + 4000.)
        runtime.requested_stop = lambda: bool(self.admissions)
        with patch('model_free_runtime.time.monotonic', side_effect=lambda: clock[0]):
            self.assertEqual(runtime.before_update(0), 'requested_stop')
        self.assertEqual(clock[0], 4000.)

    def validation_fixture(self, directory, result=None):
        runtime = self.runtime()
        runtime.control = ModelFreeControl(ModelFreeControlConfig())
        runtime.environment = {'ACCERL_DATA_DIR': directory, 'ACCERL_RUN_ID': 'test',
                               'MUJOCO_GL': 'egl'}
        self.pauses, self.limits, self.killed = [], [], []
        runtime.collector.set_paused = Method(lambda value: self.pauses.append(value))
        runtime.collector.initial_state_checkpoint = Method(lambda: {'pool': None})
        runtime.collector.initialize_initial_state_pool = Method(lambda pool: None)
        runtime.inference_pool = [SimpleNamespace(set_training_batch_limit=Method(
            lambda value: self.limits.append(value)))]
        result = result or dict(complete=True, num_cases=50, completed_cases=50,
            policy_version=0, success_count=48, success_rate=.96, protocol_sha256='a'*64,
            initial_state_pool=dict(count=50, shape=[50,45], sha256='b'*64))
        actor = SimpleNamespace(run=Method(lambda *args, **kw: result), stop=Method(lambda: None))
        factory = SimpleNamespace(options=lambda **kw: SimpleNamespace(remote=lambda *args: actor))
        runtime.ray.remote = lambda cls: factory
        runtime.ray.wait = lambda refs, **kw: (refs[:1], refs[1:])
        runtime.ray.kill = lambda owner, **kw: self.killed.append(owner)
        return runtime

    def test_finite_validation_restores_batch_cap_and_records_one_complete_score(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                'environment_rendering.render_worker_options', return_value={}):
            runtime = self.validation_fixture(directory)
            runtime.validate(0)
            self.assertEqual(self.pauses, [True, False])
            self.assertEqual(self.limits, [1, 2])
            self.assertEqual(len(self.killed), 1)
            self.assertEqual(runtime.control.summary()['completed_validations'], 1)
            record = json.loads((Path(directory)/'fixed_validation/P0.json').read_text())
            self.assertEqual(record['success_count'], 48)
            activity = json.loads((Path(directory)/'fixed_validation_activity.json').read_text())
            self.assertFalse(activity['active'])
            runtime.validate(0, force=True)
            self.assertEqual(len(self.killed), 1)  # no duplicate patience observation

    def test_partial_validation_is_fatal_and_does_not_spend_patience(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                'environment_rendering.render_worker_options', return_value={}):
            runtime = self.validation_fixture(directory, dict(complete=False, completed_cases=49))
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                runtime.validate(0)
            self.assertEqual(runtime.control.summary()['completed_validations'], 0)
            self.assertEqual(self.pauses, [True, True])  # failure must not restart producers
            self.assertEqual(self.limits, [1, 2])
            self.assertEqual(len(self.killed), 1)
            self.assertFalse((Path(directory)/'fixed_validation/latest.json').exists())

    def test_final_validation_keeps_collection_paused(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                'environment_rendering.render_worker_options', return_value={}):
            runtime = self.validation_fixture(directory)
            runtime.validate(0, force=True)
            self.assertEqual(self.pauses, [True, True])


if __name__ == '__main__': unittest.main()
