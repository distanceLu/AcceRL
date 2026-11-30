"""Versioned starting Policy shared by the original-site pruned and JIT experiments."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace


def reference_policy(experiments=Path("/mnt/data/lcx1/dong/WEAVER/experiments")):
    checkpoint = (Path(experiments) / 'model-free-autobatch-prune-20261118-a' / 'formal_v3' /
                  'training' / 'checkpoints_initial' / 'latest_weights.pt')
    return dict(checkpoint=str(checkpoint), run_id='weaverintegrated_1119_001039_efef204a',
                sha256='1050accec71095b3d4a59c9f6973236d0f51426a86ab7799a11ad594f213204e',
                bytes=289371721, tensors=891, policy_step=0)


def validate_manifest(manifest, initial):
    if (manifest['steps'] != {'policy': 0} or manifest['metadata']['run_id'] != initial['run_id'] or
            manifest['tensor_counts'] != {'policy': initial['tensors']}):
        raise ValueError('Saved Policy does not match the pruned reference at P0')


def verify_reference_policy(root):
    initial = reference_policy()
    if json.loads((root/'experiment.json').read_bytes()).get('initial_policy') != initial:
        raise ValueError('Queued JIT initial Policy differs from the reference experiment')
    path = Path(initial['checkpoint'])
    manifest = json.loads((path.parent/'manifest.json').read_bytes())
    validate_manifest(manifest, initial)
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    if path.stat().st_size != initial['bytes'] or checksum.hexdigest() != initial['sha256']:
        raise ValueError('Pruned P0 weights archive failed checksum verification')
    return initial


def _file_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def describe_initial_weights(checkpoint_path, *, benchmark: str, pretrained_checkpoint: str | Path) -> dict:
    """Inspect and fingerprint an explicit accerl_parallel_weights_v1 warm-start snapshot."""
    path = Path(checkpoint_path)
    if not path.is_absolute() or path.is_symlink() or path.resolve() != path or not path.is_file():
        raise ValueError(f'Initial weights file must be an existing canonical absolute file: {checkpoint_path}')
    manifest_path = path.with_name('manifest.json')
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f'Initial weights manifest is missing or symlinked: {manifest_path}')
    manifest = json.loads(manifest_path.read_bytes())
    size = path.stat().st_size
    steps = manifest.get('steps')
    args = manifest.get('metadata', {}).get('args') or {}
    tensor_counts = manifest.get('tensor_counts') or {}
    policy_tensors = tensor_counts.get('policy')
    if (manifest.get('format') != 'accerl_parallel_weights_v1'
            or manifest.get('weights_only') is not True
            or manifest.get('weights_bytes') != size
            or not isinstance(steps, dict) or set(steps) != {'policy'}
            or type(steps['policy']) is not int or steps['policy'] < 0
            or args.get('benchmark') != benchmark
            or args.get('pretrained_checkpoint') != str(pretrained_checkpoint)
            or type(policy_tensors) is not int or policy_tensors <= 0):
        raise ValueError('Initial weights manifest metadata does not match the requested LIBERO recipe')
    run_id = manifest.get('metadata', {}).get('run_id')
    if not isinstance(run_id, str) or not run_id:
        raise ValueError('Initial weights manifest is missing run_id')
    return dict(
        checkpoint=str(path),
        run_id=run_id,
        sha256=_file_sha256(path),
        bytes=size,
        tensors=policy_tensors,
        policy_step=steps['policy'],
        benchmark=benchmark,
        pretrained_checkpoint=str(pretrained_checkpoint),
        warm_start=True,
    )


def verify_initial_weights(root, *, benchmark=None, pretrained_checkpoint=None) -> dict:
    """Verify the experiment's pinned warm-start weights file against disk contents."""
    initial = json.loads((Path(root) / 'experiment.json').read_bytes()).get('initial_policy')
    if not isinstance(initial, dict) or initial.get('warm_start') is not True:
        raise ValueError('Experiment record is missing an explicit warm-start initial_policy specification')
    recomputed = describe_initial_weights(
        initial['checkpoint'],
        benchmark=benchmark or initial['benchmark'],
        pretrained_checkpoint=pretrained_checkpoint or initial['pretrained_checkpoint'],
    )
    if recomputed != initial:
        raise ValueError('Initial warm-start weights or manifest changed after admission')
    return initial


def restore(model, rank):
    from parallel_checkpoint import apply_parallel_weights
    root = Path(os.environ['ACCERL_EXPERIMENT_ROOT'])
    custom = os.environ.get('ACCERL_INITIAL_WEIGHTS')
    if custom:
        initial = verify_initial_weights(root)
        checkpoint = Path(custom)
        if os.environ.get('ACCERL_TRAJECTORY_JIT') != '1' or str(checkpoint) != initial['checkpoint']:
            raise ValueError('Unexpected warm-start initial Policy for trajectory JIT')
        manifest = apply_parallel_weights(SimpleNamespace(model=model), checkpoint, active_kinds=('policy',))
        if (manifest.get('steps') != {'policy': initial['policy_step']}
                or manifest.get('metadata', {}).get('run_id') != initial['run_id']
                or manifest.get('tensor_counts') != {'policy': initial['tensors']}):
            raise ValueError('Warm-start weights payload disagrees with validated manifest')
    else:
        initial = reference_policy()
        checkpoint = Path(os.environ['ACCERL_TRAJECTORY_JIT_INITIAL_CHECKPOINT'])
        if (os.environ.get('ACCERL_TRAJECTORY_JIT') != '1' or str(checkpoint) != initial['checkpoint']
                or checkpoint.stat().st_size != initial['bytes']):
            raise ValueError('Unexpected initial Policy for trajectory JIT')
        manifest = apply_parallel_weights(SimpleNamespace(model=model), checkpoint, active_kinds=('policy',))
        validate_manifest(manifest, initial)
    receipt = dict(initial, rank=rank, loaded_before_deepspeed=True, optimizer_restored=False)
    output = root/f'initial_policy_rank_{rank}.json'
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
    temp.replace(output)
