"""Queue admission for the pinned, four-GPU RLinf Task 0 training baseline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory


PROFILE = 'rlinf_task0'
# Queue time is excluded. Allow time for both frozen panels and a first native PPO run.
TIMEOUT_SECONDS = 12 * 60 * 60


def receipt_for(record, row):
    return {
        'label': record['label'], 'output': record['output'],
        'submission_id': record['job']['submission_id'], 'job_id': row['id'],
        'state': row['state'], 'position': row['position'],
        'git_commit': record['git_commit'], 'rlinf_git_commit': record['rlinf_git_commit'],
        'waiting_behind': record['waiting_behind'],
    }


def submit(cli, label, *, rlinf_commit, check_only=False):
    cli.require(cli.LABEL.fullmatch(label), 'Invalid RLinf experiment label')
    root = cli.EXPERIMENTS / label
    cli.require(root.resolve() == root, 'Redirected RLinf output directory')
    sid = 'weaver-rlinf-task0-' + label
    found = cli.lookup(sid)
    record_path = root / 'experiment.json'
    receipt_path = root / 'submission.json'
    if root.exists() or found:
        cli.require(record_path.is_file(), 'Missing RLinf experiment identity for this label')
        previous = json.loads(record_path.read_bytes())
        cli.require(previous.get('profile') == PROFILE and previous.get('label') == label
                    and previous.get('output') == str(root)
                    and previous.get('job', {}).get('submission_id') == sid,
                    'Experiment label already belongs to another run')
        if found:
            job = previous['job']
            cli.require(all(found[key] == job[key] for key in ('name', 'cwd', 'manual', 'timeout_seconds'))
                        and json.loads(found['argv_json']) == job['argv'], 'Existing queue row differs from admission')
            receipt = receipt_for(previous, found)
            if not check_only and not receipt_path.exists():
                cli.json_write(receipt_path, receipt)
            return receipt
        cli.require(set(root.iterdir()) == {record_path}, 'Output has a receipt or worker artifacts without a queue row')

    commit = cli.published(cli.CHECKOUT, push=not check_only)
    runtime = cli.HOME / 'library' / 'rlinf-task0-code' / commit
    runtime.parent.mkdir(parents=True, exist_ok=True)
    if runtime.exists():
        cli.revision(runtime, commit)
    else:
        cli.pin_worktree(cli.CHECKOUT, runtime, commit)
    runner = runtime / 'weaver_run/reference_site/rlinf_task0_run.py'
    argv = [cli.PYTHON, '-I', '-B', str(runner), '--output', str(root)]
    output = cli.cpu([*argv, '--check-only'], cwd=runtime, timeout=300).strip().splitlines()
    cli.require(output, 'RLinf CPU admission returned no result')
    admission = json.loads(output[-1])
    cli.require(admission.get('valid') is True and admission.get('cuda_initialized') is False
                and admission.get('rlinf_git_commit') == rlinf_commit, 'RLinf CPU admission or pinned revision failed')
    cli.require(cli.published(cli.CHECKOUT) == commit, 'Published maintenance branch changed during admission')
    cli.revision(runtime, commit)
    if check_only:
        return dict(state='checked', label=label, output=str(root), git_commit=commit,
                    rlinf_git_commit=rlinf_commit, admission=admission)

    active = cli.queue_rows("select id from jobs where state in ('running','queued','blocked') order by position")
    job = dict(name='RLinf Task 0 ' + label, submission_id=sid, cwd=str(runtime), argv=argv,
               manual=False, timeout_seconds=TIMEOUT_SECONDS)
    record = dict(profile=PROFILE, label=label, output=str(root), git_commit=commit,
                  rlinf_git_commit=rlinf_commit, job=job, admission=admission,
                  waiting_behind=[row['id'] for row in active])
    # Publish the identity before the dispatcher can start the worker. A failed
    # CPU check leaves the label free. A lost queue reply is recovered by sid.
    if root.exists():
        cli.json_write(record_path, record)
    else:
        with TemporaryDirectory(dir=cli.EXPERIMENTS, prefix='.rlinf-admit-') as stage:
            stage = Path(stage)
            cli.json_write(stage / record_path.name, record)
            stage.rename(root)
    item = cli.create(job, cli.QUEUE)
    receipt = receipt_for(record, item)
    cli.json_write(receipt_path, receipt)
    return receipt
