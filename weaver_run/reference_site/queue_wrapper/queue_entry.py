"""Manual online WEAVER training -> final audit -> bounded 200-episode paired evaluation.

The queue reservation has no training deadline. A user boundary stop ends the
training phase. Only then does the separately bounded evaluation phase start.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import training_entry as training

DEFAULT_EVAL_SECONDS = 2 * 3600
FINAL_CLEANUP_SECONDS = 1800


def validate_budgets(args):
    budgets = training.validate_manual_contract(args.post_stop_grace_seconds)
    if getattr(args,'stop_control',None) is not None or getattr(args,'measurement_seconds',None) is not None:
        raise ValueError('JIT deployment is manual-stop only')
    budgets.update(stop_at_ns=None, four_hour_cutoff_enabled=False)
    maximum = DEFAULT_EVAL_SECONDS * (10 if getattr(args, "all_spatial_tasks", False) else 1)
    if (type(args.evaluation_seconds) is not int or args.evaluation_seconds < 60
            or args.evaluation_seconds > maximum):
        raise ValueError(f'Evaluation phase must be independently bounded to 60..{maximum} seconds')
    budgets.update(evaluation_seconds=args.evaluation_seconds,
                   final_cleanup_reserve_seconds=FINAL_CLEANUP_SECONDS,
                   ordered_phases=['training', 'final_checkpoint_cpu_audit',
                                   'frozen_policy_evaluation', 'cleanup'])
    return budgets


def evaluation_command(args, seconds, *, run_id='weaverintegrated_plan_only', deadline_unix=None):
    command = [sys.executable, str(Path(__file__).resolve().parent.parent / 'parallel_eval/parallel_eval.py'),
               '--source', str(args.source), '--queue-wrapper', str(Path(__file__).resolve().parent),
               '--master', str(args.root), '--run-id', run_id, '--git-commit', args.git_commit,
               '--output-root', str(args.root / 'policy_eval'),
               '--max-seconds', str(seconds),
               '--modes', args.evaluation_modes, '--seed', str(args.evaluation_seed),
               '--repeats', str(args.evaluation_repeats)]
    if getattr(args, 'all_spatial_tasks', False):
        command += ['--all-spatial-tasks']
    workers_per_gpu = getattr(args, 'eval_workers_per_gpu', 1)
    if workers_per_gpu != 1:
        command += ['--workers-per-gpu', str(workers_per_gpu)]
    if deadline_unix is not None:
        command += ['--deadline-unix', str(deadline_unix)]
    if args.baseline_checkpoint is not None:
        command += ['--baseline-checkpoint', str(args.baseline_checkpoint)]
    return command


def evaluation_acceptance(root, exit_code, remaining, *, modes='greedy,stochastic', repeats=1,
                          all_spatial_tasks=False, benchmark='libero_spatial', workers_per_gpu=1):
    path = root / 'policy_eval/completed.json'
    reasons = []
    if exit_code != 0:
        reasons.append('evaluator_exit_nonzero')
    if remaining:
        reasons.append('evaluation_owned_processes_remain')
    try:
        complete = training.read_json(path)
        if complete.get('complete') is not True:
            reasons.append('paired_full_pool_evaluation_incomplete')
        if (complete.get('errors') != [] or complete.get('cleanup',{}).get('survivors') != []
                or complete.get('cleanup',{}).get('errors') != []):
            reasons.append('parallel_worker_errors_or_cleanup_unconfirmed')
        expected = 2 * 50 * (10 if all_spatial_tasks else 1) * len(modes.split(',')) * repeats
        if (complete.get('initial_state_count') != 50
                or complete.get('modes') != modes.split(',')
                or complete.get('expected_episode_records') != expected
                or complete.get('completed_episode_records') != expected):
            reasons.append('paired_pool_or_episode_counts_mismatch')
        hashes = complete.get('checkpoint_sha256', {})
        if (set(hashes) != {'baseline', 'final'}
                or any(not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value)
                       for value in hashes.values())):
            reasons.append('frozen_checkpoint_fingerprints_missing')
    except (OSError, ValueError) as exc:
        complete = {'read_error': repr(exc)}
        reasons.append('evaluation_completion_receipt_unavailable')
    for name in ('summary.json', 'episodes.jsonl', 'plan.json'):
        if not (root / 'policy_eval' / name).is_file():
            reasons.append('evaluation_artifact_missing:' + name)
    try:
        parallel_dir = str(Path(__file__).resolve().parent.parent / 'parallel_eval')
        if parallel_dir not in sys.path:
            sys.path.insert(0, parallel_dir)
        import plan_contract
        plan = training.read_json(root / 'policy_eval/plan.json')
        shards = training.read_json(root / 'policy_eval/shards.json')
        plan_contract.validate_shards(plan, shards)
        workers = shards['workers']
        if (type(workers_per_gpu) is not int or workers_per_gpu not in (1, 2, 4, 8)
                or shards.get('workers_per_gpu', 1) != workers_per_gpu
                or [worker['gpu_uuid'] for worker in workers] != list(training.GPUS) * workers_per_gpu):
            reasons.append('four_gpu_eval_protocol_mismatch')
        base = plan_contract.load_base(Path(__file__).resolve().parents[2] / 'engine')
        rows = base.read_rows(root / 'policy_eval/episodes.jsonl', plan)
        by_worker = {worker['worker_index']: [] for worker in workers}
        for row in rows:
            by_worker[row['execution_worker_index']].append(row)
        checked_rows = plan_contract.merge_rows(plan, shards, by_worker, complete.get('run_token'), base)
        reconstructed = base.summarize(plan, checked_rows)
        if (len(checked_rows) != len(rows) or not reconstructed['complete']
                or any(complete.get(key) != reconstructed.get(key) for key in ('groups', 'paired', 'per_task'))):
            reasons.append('parallel_episode_ledger_coverage_or_summary_mismatch')
        expected_horizon = plan_contract.SUPPORTED_SUITE_HORIZONS.get(benchmark, 220)
        if (plan.get('horizon_action_steps') != expected_horizon
                or plan.get('task_suite', 'libero_spatial') != benchmark
                or plan.get('task_ids', [plan.get('task_id')]) != (list(range(10)) if all_spatial_tasks else [0])
                or complete.get('plan_sha256') != plan.get('sha256')
                or complete.get('shards_sha256') != shards.get('sha256')):
            reasons.append('four_gpu_eval_protocol_mismatch')
        worker_dir = root / 'policy_eval/workers'
        receipt_dirs = {path.parent.name for path in worker_dir.glob('worker_*/completed.json')}
        if receipt_dirs != {f'worker_{worker["worker_index"]}' for worker in workers}:
            reasons.append('parallel_worker_receipt_set_mismatch')
        for worker in workers:
            index = worker['worker_index']
            result = training.read_json(worker_dir / f'worker_{index}' / 'completed.json')
            if (result.get('complete') is not True or result.get('errors') != []
                    or type(result.get('exit_code')) is not int or result['exit_code'] != 0
                    or type(result.get('worker_index')) is not int or result['worker_index'] != index
                    or result.get('run_token') != complete.get('run_token')
                    or result.get('plan_sha256') != plan.get('sha256')
                    or result.get('shards_sha256') != shards.get('sha256')
                    or result.get('gpu_uuid') != worker.get('gpu_uuid')
                    or result.get('expected_episode_records') != worker.get('expected_episode_records')
                    or result.get('completed_episode_records') != worker.get('expected_episode_records')):
                reasons.append('parallel_worker_result_mismatch:' + str(index))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reasons.append('parallel_evaluation_evidence_unavailable:' + str(exc))
    return {'passed': not reasons, 'reasons': reasons,
            'completion_receipt': complete, 'exit_code': exit_code,
            'scope': 'frozen checkpoints, paired full 50-state pool per selected task; '
                     'not an assertion of model improvement'}


def run(args):
    started_wall = time.time()
    budgets = validate_budgets(args)
    workers_per_gpu = getattr(args, 'eval_workers_per_gpu', 1)
    if not getattr(args,'model_free',False) and getattr(args, 'native_gpu_preflight', False) is not True:
        raise ValueError('Online WEAVER requires one explicit --native-gpu-preflight after queue admission')
    for relative in ('policy_eval', 'training_queue_receipt.json'):
        if os.path.lexists(args.root / relative):
            raise ValueError('Existing evaluation output cannot be reused: ' + relative)
    comparison = getattr(args, 'spatial_comparison', False)
    short_run = getattr(args, 'spatial_short_run', False)
    startup = getattr(args,'spatial_startup_probe',False)
    if startup and not short_run:
        raise ValueError('Startup probe requires the short-run wrapper')
    if short_run and not comparison:
        raise ValueError('Spatial short runs require the isolated comparison setup')
    root_record = training.read_json(args.root / 'experiment.json') if (args.root / 'experiment.json').is_file() else {}
    training_seed = getattr(args, 'training_seed', None)
    task_ids = getattr(args, 'train_task_ids', None)
    if workers_per_gpu == 6 or root_record.get('eval_workers_per_gpu') == 6 or 'milestone_eval' in root_record:
        expected = dict(profile='no_cudnn_sdp', trace_first_action=True,
                        modes=['greedy','stochastic'], workers_per_gpu=6)
        if (not comparison or short_run or startup or tuple(task_ids or ()) != (5, 7, 8)
                or workers_per_gpu != 6 or root_record.get('eval_workers_per_gpu') != 6
                or root_record.get('milestone_eval') != expected):
            raise ValueError('Invalid six-worker Spatial panel manifest')
    early_refill = getattr(args, 'early_refill', 'off')
    if (early_refill != root_record.get('early_refill', 'off') or
            (early_refill != 'off' and (not comparison or startup or task_ids is not None))):
        raise ValueError('Early refill requires the matching ten-task Spatial comparison manifest')
    action_budget = getattr(args, 'policy_action_budget', None)
    if short_run and (action_budget is not None or root_record.get('policy_action_budget') != 1_000_000):
        raise ValueError('Spatial short runs require the implicit 1M action budget')
    if startup and task_ids is not None:
        raise ValueError('The startup probe requires the full Spatial task set')
    if task_ids is not None or root_record.get('train_task_ids') is not None:
        if not comparison or list(task_ids or ()) != root_record.get('train_task_ids'):
            raise ValueError('Training task subset differs from the manifest')
    if action_budget is not None and (not comparison or action_budget != root_record.get('policy_action_budget')):
        raise ValueError('Policy action budget differs from the manifest')
    if training_seed != root_record.get('training_seed') or (training_seed is not None and not comparison):
        raise ValueError('Training seed differs from the Spatial comparison manifest')
    mode = getattr(args, 'model_free_opt', None)
    if root_record.get('model_free_opt') != mode or (mode and not (args.model_free and args.trajectory_jit)):
        raise ValueError('ModelFree optimization differs from the experiment manifest')
    if comparison:
        sys.path.insert(0, str(args.source))
        from spatial_startup_probe import comparison_limit as wall_limit, validate_recipe
        comparison_limit = wall_limit(short_run, startup, early_refill)
        budgets.update(expected_queue_manual=False, expected_queue_timeout_seconds=comparison_limit)
        record = training.read_json(args.root / 'experiment.json')
        if (not record.get('spatial_comparison') or record.get('spatial_short_run', False) != short_run
                or record.get('spatial_startup_probe',False) != startup or record.get('wall_limit_seconds') != comparison_limit):
            raise ValueError('Missing pinned Spatial comparison experiment')
        if short_run and early_refill != 'off':
            from spatial_short_run import steady_seconds, WARMUP_UPDATES
            if (record.get('steady_seconds') != steady_seconds(early_refill)
                    or record.get('warmup_updates') != WARMUP_UPDATES
                    or record['job']['timeout_seconds'] != comparison_limit):
                raise ValueError('Spatial refill timing differs from the admitted experiment')
        if startup:
            validate_recipe(record)
        sys.path.insert(0, str(args.source))
        from spatial_action_comparison import engine_overlay
        import tempfile
        with tempfile.TemporaryDirectory(dir=args.root) as temp:
            overlay = engine_overlay(Path(temp))
            verification_env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(overlay), str(args.source))),
                                    CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
            subprocess.run([sys.executable, '-Bc', 'from spatial_action_comparison import mapped_engine; print(mapped_engine())'],
                           env=verification_env, check=True, timeout=60)
    if args.validate_only:
        verified = training.validate(args.source, args.root, args.git_commit,**training.mode_kwargs(args))
        if comparison:
            observed = training.read_json(args.root / 'git-pipeline.json')['real_training_action_horizons_by_task']
            if observed != [220] * 10:
                raise ValueError("Unexpected Spatial comparison training horizons")
            verified['real_training_action_horizons_by_task'] = observed
            if task_ids is not None:
                selected = training.read_json(args.root / 'git-pipeline.json').get('train_task_ids')
                if selected != list(task_ids):
                    raise ValueError('Frozen pipeline did not select the admitted tasks')
                verified['train_task_ids'] = selected
            verified['policy_action_budget'] = record['policy_action_budget']
        if workers_per_gpu != 1:
            verified['eval_workers_per_gpu'] = workers_per_gpu
        training.log(validation=verified, budgets=budgets,
                     evaluation_argv=evaluation_command(args, args.evaluation_seconds),
                     **training.preflight_description(args),
                     valid=True, outputs_created=False)
        return 0
    started = time.monotonic()
    if comparison:
        args.comparison_deadline_unix = started_wall + comparison_limit - 30
    if task_ids is not None and not short_run:
        def paired_p0(abort):
            run_comparison_worker(args, p0=True, abort=abort)
            return training.read_json(args.root / "spatial_p0.json")
        training_exit = training.run(args, before_training=paired_p0)
    else:
        training_exit = training.run(args)
    receipt_path = args.root / 'queue_receipt.json'
    receipt = training.read_json(receipt_path)
    training.atomic_json(args.root / 'training_queue_receipt.json', receipt)
    receipt.update(schema=3, ordered_phases=budgets['ordered_phases'],
                   training_acceptance=receipt.get('acceptance'),
                   evaluation_budget_seconds=args.evaluation_seconds,
                   final_cleanup_reserve_seconds=FINAL_CLEANUP_SECONDS)
    if training_exit != 0:
        receipt.update(state='failed', evaluation={'skipped': True,
                       'reason': 'training_or_final_checkpoint_audit_failed'})
        training.atomic_json(receipt_path, receipt)
        return 1

    if startup:
        from spatial_startup_probe import build_startup_report
        output = args.root/'spatial_startup_probe.json'
        try:
            startup_report = build_startup_report(args.root, receipt, record)
        except (ValueError, OSError, KeyError) as exc:
            receipt.update(state='failed', reason='startup_probe_evidence', startup_probe_error=str(exc))
            training.atomic_json(receipt_path, receipt)
            return 1
        training.atomic_json(output, startup_report)
        receipt.update(state='succeeded', ordered_phases=['training','final_checkpoint_cpu_audit','startup_probe'],
                       startup_probe_report=str(output), evaluation={'skipped':True,'reason':'startup_diagnostic'})
        training.atomic_json(receipt_path, receipt)
        return 0
    if short_run:
        from spatial_short_run import build_report
        if early_refill != 'off' and (receipt.get('early_refill') != early_refill or
                receipt['short_measurement'].get('steady_seconds') != record['steady_seconds']):
            raise ValueError('Spatial refill measurement differs from the admitted experiment')
        report = build_report(args.root, receipt)
        report.update(precision=record['training_precision'], git_commit=record['git_commit'],
                      real_training_action_horizons_by_task=record['real_training_action_horizons_by_task'])
        if task_ids is not None:
            report['train_task_ids'] = list(task_ids)
        if record.get('trainer_yield_control') is not None:
            report['trainer_yield_control'] = record['trainer_yield_control']
        if early_refill != 'off':
            report['early_refill'] = early_refill
            report['steady_seconds'] = record['steady_seconds']
            report['wall_limit_seconds'] = record['wall_limit_seconds']
        training.atomic_json(args.root/'spatial_short_run.json', report)
        receipt.update(state='succeeded', ordered_phases=['training', 'final_checkpoint_cpu_audit', 'short_run_report'],
                       evaluation_budget_seconds=0, evaluation={'skipped': True, 'reason':'separately_scheduled_frozen_panel'},
                       short_run_report=str(args.root/'spatial_short_run.json'))
        training.atomic_json(receipt_path, receipt)
        return 0
    if comparison:
        return run_comparison_evaluation(args, receipt, receipt_path)
    if getattr(args, 'skip_final_evaluation', False):
        receipt.update(state='succeeded', all_owned_exited=True,
            evaluation={'skipped':True,'reason':'user_requested_no_final_evaluation_for_infra_trials',
                        'expected_episode_records':(500 if getattr(args, 'all_spatial_tasks', False) else 50)
                        *2*len(args.evaluation_modes.split(','))*args.evaluation_repeats,'completed_episode_records':0})
        training.atomic_json(receipt_path, receipt)
        return 0

    # Training_entry has confirmed all owned descendants exited and the final
    # checkpoint's CPU audit passed. Recheck admission before starting CUDA.
    seconds = args.evaluation_seconds
    child = None
    owned = []
    received = []
    failure = None
    remaining = []
    job_id = os.environ['EXPERIMENT_QUEUE_JOB_ID']
    env = training.launch_environment(args.root, args.source, os.environ)
    # Coordinator is CPU-only; workers independently bind the four reserved UUIDs.
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['ACCERL_RUN_ID'] = str(receipt['run_id']) + '_frozen_eval'
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda number, frame: received.append(number))
        # Admission checks inspect the full reservation, using the original
        # four-device environment; each independent worker receives one UUID.
        admission_env = dict(env, CUDA_VISIBLE_DEVICES=','.join(training.GPUS))
        training.wait_idle(args.source, admission_env)
        # Its own budget begins after training cleanup and the idle admission.
        # No wall-clock duration from training is subtracted or converted into
        # a hidden morning deadline.
        evaluation_started_ns = time.time_ns()
        deadline = time.monotonic() + seconds
        command = evaluation_command(args, seconds, run_id=receipt['run_id'],
                                     deadline_unix=evaluation_started_ns / 1e9 + seconds)
        benchmark_name = getattr(args, 'benchmark', 'libero_spatial')
        eval_horizon = 520 if benchmark_name == 'libero_10' else 220
        receipt.update(state='evaluating', evaluation={'argv': command,
                       'started_ns': evaluation_started_ns, 'budget_seconds': seconds,
                       'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
                       'worker_gpu_uuids': list(training.GPUS) * workers_per_gpu,
                       'worker_count': len(training.GPUS) * workers_per_gpu,
                       'horizon_action_steps': eval_horizon,
                       'checkpoint_selection': 'final and explicit baseline or initial snapshot'})
        training.atomic_json(receipt_path, receipt)
        child = subprocess.Popen(command, cwd=args.source, env=env,
                                 stdin=subprocess.DEVNULL)
        identity = training.proc_identity(child.pid)
        if identity is None or identity['uid'] != 1004:
            raise RuntimeError('Cannot identify evaluator PID/UID/birth')
        owned.append(identity)
        receipt['evaluation']['supervisor'] = identity
        training.atomic_json(receipt_path, receipt)
        stop_sent_at = None
        while child.poll() is None:
            now = time.monotonic()
            if (received or now >= deadline) and stop_sent_at is None:
                receipt['evaluation']['stop_cause'] = (
                    'external_signal_' + str(received[0]) if received
                    else 'evaluation_time_budget_elapsed')
                receipt['evaluation']['stop_signals'] = training.signal_verified(
                    owned, signal.SIGTERM)
                stop_sent_at = now
                training.atomic_json(receipt_path, receipt)
            if stop_sent_at is not None and now - stop_sent_at >= 60:
                raise RuntimeError('Evaluator exceeded graceful partial-result save allowance')
            time.sleep(1)
        child.wait(timeout=2)
    except BaseException as exc:
        failure = repr(exc)
    finally:
        remaining = training.marked_children(job_id, owned)
        if remaining:
            receipt['evaluation_emergency_cleanup'] = training.scoped_cleanup(job_id, remaining)
            remaining = receipt['evaluation_emergency_cleanup']['survivors']
        if child is not None:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                failure = failure or 'evaluator still alive after cleanup'
        evaluation = evaluation_acceptance(args.root,
                     child.returncode if child is not None else None, remaining,
                     modes=args.evaluation_modes, repeats=args.evaluation_repeats,
                     all_spatial_tasks=getattr(args, 'all_spatial_tasks', False),
                     benchmark=getattr(args, 'benchmark', 'libero_spatial'),
                     workers_per_gpu=workers_per_gpu)
        if failure:
            evaluation['passed'] = False
            evaluation['wrapper_error'] = failure
        receipt['evaluation_acceptance'] = evaluation
        receipt['all_owned_exited'] = not remaining
        receipt.update(finished_ns=time.time_ns(), elapsed_seconds=time.monotonic() - started,
                       state='succeeded' if evaluation['passed'] else 'failed')
        receipt['acceptance'] = {'passed': evaluation['passed'],
                                'training': receipt['training_acceptance'],
                                'evaluation': evaluation}
        training.atomic_json(receipt_path, receipt)
        training.log(final_receipt=str(receipt_path), state=receipt['state'],
                     acceptance=receipt['acceptance'])
    return 0 if receipt['state'] == 'succeeded' else 1


def comparison_command(args, *, p0=False):
    evaluator = Path(__file__).resolve().parents[1] / "weaver_spatial_campaign_eval.py"
    command = [sys.executable, "-Bu", str(evaluator), "--root", str(args.root),
               "--deadline", str(args.comparison_deadline_unix)]
    return [*command, "--p0"] if p0 else command


def run_comparison_worker(args, *, p0=False, abort):
    deadline = args.comparison_deadline_unix
    report = args.root / ("spatial_p0.json" if p0 else "spatial_comparison.json")
    if time.time() >= deadline - 10 or abort():
        raise TimeoutError("No time left for the paired frozen panel")
    child = subprocess.Popen(comparison_command(args, p0=p0), cwd=args.source, start_new_session=True)
    try:
        while child.poll() is None:
            if abort() or time.time() >= deadline - 10:
                raise TimeoutError("Comparison stopped by request or wall limit")
            time.sleep(1)
        if child.returncode or not training.read_json(report).get("complete"):
            raise RuntimeError(f"Frozen comparison panel did not complete: {report.name}, {child.returncode}")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def run_comparison_evaluation(args, receipt, receipt_path):
    receipt.update(state="evaluating", evaluation={"argv": comparison_command(args),
                                                  "wall_deadline_unix": args.comparison_deadline_unix})
    training.atomic_json(receipt_path, receipt)
    signals = []
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda number, frame: signals.append(number))
        run_comparison_worker(args, abort=lambda: bool(signals))
        receipt.update(state="succeeded", all_owned_exited=True)
        num_tasks = len(getattr(args, "train_task_ids", None) or range(10))
        report = training.read_json(args.root / "spatial_comparison.json")
        receipt["evaluation"]["completed_episode_records"] = sum(
            50 * num_tasks * len(entry.get("scores", {})) for entry in report.get("milestones", [])
        )
        return 0
    except Exception as error:
        receipt.update(state="failed", evaluation_error=repr(error))
        return 1
    finally:
        training.atomic_json(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial-comparison', action='store_true')
    parser.add_argument('--training-seed', type=int)
    parser.add_argument('--spatial-short-run', action='store_true',
                        help='720s steady / 1680s wall. Ten-task --early-refill shadow/limited/first-two uses 1080s steady / 2040s wall.')
    parser.add_argument('--spatial-startup-probe', action='store_true')
    parser.add_argument('--model-free-opt', choices=('throughput', 'memory'))
    parser.add_argument('--skip-final-evaluation',action='store_true')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--root', '--experiment-root', dest='root', type=Path, required=True)
    parser.add_argument('--git-commit', required=True)
    parser.add_argument('--post-stop-grace-seconds', type=int, default=1800)
    parser.add_argument('--native-gpu-preflight', action='store_true')
    parser.add_argument('--evaluation-seconds', type=int)
    parser.add_argument('--eval-workers-per-gpu', type=int, choices=(1, 2, 4, 6, 8), default=1)
    parser.add_argument('--evaluation-modes', choices=('greedy', 'greedy,stochastic'), default='greedy,stochastic')
    parser.add_argument('--evaluation-seed', type=int, default=20261026)
    parser.add_argument('--evaluation-repeats', type=int, default=1)
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--model-free',action='store_true')
    parser.add_argument('--num-eval-workers',type=int)
    parser.add_argument('--batch-autotune',action='store_true')
    parser.add_argument('--trajectory-jit',action='store_true')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from launch import add_fixed_validation_arguments, add_rollout_arguments, add_real_sampling_argument
    from reference_site.rlinf_counters.paper_task_subset import parse_task_ids
    parser.add_argument('--train-task-ids', type=parse_task_ids)
    parser.add_argument('--policy-action-budget', type=int)
    add_rollout_arguments(parser)
    add_real_sampling_argument(parser)
    add_fixed_validation_arguments(parser)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.evaluation_seconds is None:
        args.evaluation_seconds = DEFAULT_EVAL_SECONDS * (10 if args.all_spatial_tasks else 1)
    if args.evaluation_repeats < 1:
        parser.error('evaluation repeats must be positive')
    try:
        return run(args)
    except Exception as exc:
        training.log(state='failed_before_launch', error=repr(exc))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
