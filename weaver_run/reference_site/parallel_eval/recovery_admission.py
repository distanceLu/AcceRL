"""Admit a separate queue reservation to replay a failed, frozen evaluation."""
import json
import os
from pathlib import Path
import re
import sys


def check_paths(args):
    master, output = args.master, args.output_root
    if (master.resolve(strict=True) != master or output.resolve() != output
            or output.name != 'policy_eval' or output.parent == master
            or output.parent.parent != master.parent
            or args.plan != master / 'policy_eval/plan.json'
            or args.plan.resolve(strict=True) != args.plan
            or args.resume or args.reference_source or args.baseline_checkpoint or args.final_checkpoint):
        raise ValueError('Recovery requires the original saved plan and a separate sibling experiment')
    if not re.fullmatch('[0-9a-f]{40}', args.training_commit or ''):
        raise ValueError('Recovery requires the original full training commit')


def verify_parent(args, adapter, rows):
    old = args.recovery_parent_job_id
    job = os.environ['EXPERIMENT_QUEUE_JOB_ID']
    if not old or old == job or set(rows) != {old, job} or rows[old]['state'] != 'failed':
        raise ValueError('Recovery requires a separate reservation and a failed original queue job')
    live = rows[job]
    if live['state'] != 'running' or not live['identity_json']:
        raise ValueError('Recovery reservation is not running')
    identity = json.loads(live['identity_json'])
    current = adapter.proc_identity(os.getpid())
    while current and not adapter.same_process(identity, current) and current['ppid'] > 1:
        current = adapter.proc_identity(current['ppid'])
    if not adapter.same_process(identity, current) or identity['uid'] != 1004:
        raise ValueError('Recovery process does not belong to the running queue reservation')
    parent = adapter.read_json(args.master / 'queue_receipt.json')
    started = adapter.read_json(args.master / 'policy_eval/started.json')
    failed = adapter.read_json(args.master / 'policy_eval/completed.json')
    if (parent.get('job_id') != old or parent.get('run_id') != args.run_id
            or parent.get('state') != 'failed' or parent.get('all_owned_exited') is not True
            or parent.get('training_acceptance', {}).get('passed') is not True
            or parent.get('evaluation_acceptance', {}).get('passed') is not False
            or started.get('queue_job_id') != old or started.get('run_id') != args.run_id
            or started.get('git_commit') != args.training_commit
            or failed.get('complete') is not False or not started.get('run_token')
            or failed.get('run_token') != started['run_token']
            or failed.get('cleanup', {}).get('survivors') != []
            or failed.get('cleanup', {}).get('errors') != []):
        raise ValueError('Original training or failed evaluation receipts disagree')
    if adapter.marked_children(old):
        raise ValueError('Original queue-owned processes are still alive')
    return started, failed


def original_receipts(args, adapter):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cli
    rows = cli.queue_rows('select id,state,identity_json from jobs where id in (?,?)',
                          (args.recovery_parent_job_id, os.environ['EXPERIMENT_QUEUE_JOB_ID']))
    return verify_parent(args, adapter, {r['id']: r for r in rows})


def check_protocol(master, plan, shards, receipts):
    started, failed = receipts
    paths = {'baseline': 'checkpoints_initial', 'final': 'checkpoints'}
    hashes = {}
    for checkpoint in plan['checkpoints']:
        name = checkpoint['name']
        expected = master / 'formal_v3/training' / paths[name] / 'latest_weights.pt'
        if Path(checkpoint['path']) != expected or expected.resolve(strict=True) != expected:
            raise ValueError('Recovery checkpoint path differs from the original experiment')
        hashes[name] = checkpoint['sha256']
    if (plan['sha256'] != started['plan_sha256'] or shards['sha256'] != started['shards_sha256']
            or failed.get('plan_sha256') != plan['sha256'] or failed.get('shards_sha256') != shards['sha256']
            or set(hashes) != set(paths) or hashes != failed.get('checkpoint_sha256')):
        raise ValueError('Recovery must reproduce the original checkpoint fingerprints, plan and shards')
