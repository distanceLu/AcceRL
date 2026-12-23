"""Run the stock RLinf LIBERO evaluator in the isolated four-GPU queue.

This entry point never patches the model, simulator, or RLinf workers.
The checked-out evaluation package has no Spatial OFT preset. Reuse its
OpenVLA-OFT template and select the upstream Spatial environment group.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path('/mnt/data/lcx1/dong/WEAVER')
BUNDLE = HOME / 'operations/261216_official'
SOURCE = BUNDLE / 'upstream'
DIST = BUNDLE / 'libero-dist'
ENTRY = SOURCE / 'evaluations/eval_embodied_agent.py'
COMMIT = '28dea4ba95a40111eb9e2c227d86fb63d329d083'
TREE = '06499f5c11e71035527aae6b8ec65b3a2463998a'
MODELS = {
    'official-spatial-grpo': ('RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-spatial',
                              '618a800660cebba0306d716222d6e40d2cf101f9',
                              'bdaef1f8721e0e610e2189393c38ba5d686e3456c12729585e8261d3ae69b603'),
    'official-spatial-sft': ('Haozhan72/Openvla-oft-SFT-libero-spatial-traj1',
                             '39e5240e879c80b6cda6b3a83763dad717f5c05d',
                             'f81e4e990275706d9d1a0febf63358d10ae0229d730797bd69d1d233f2601c4e'),
}
# Additional matched-temperature control for learning curves. The publication
# baseline above remains greedy. Both use exactly the same checked SFT release.
SFT_SAMPLE = 'official-spatial-sft-sample'
MODELS[SFT_SAMPLE] = MODELS['official-spatial-sft']
CASE = re.compile(r'\[libero eval\] task_id=(\d+), trial_id=(\d+), success=(True|False)')
TASKS = {(t, i) for t in range(10) for i in range(50)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def model_dir(mode):
    return BUNDLE/'models'/MODELS[mode][0].split('/')[1]


def overrides(mode, work, *, checkpoint=None):
    sampled = mode in ('official-spatial-grpo', SFT_SAMPLE)
    base = mode if checkpoint is None else 'official-spatial-sft'
    name = mode.replace('-', '_') if checkpoint is None else 'official_spatial_checkpoint'
    return [
        'runner.logger.log_path='+str(work/'results'),
        'runner.logger.experiment_name='+name,
        *(['runner.ckpt_path='+str(checkpoint)] if checkpoint is not None else []),
        'rollout.model.model_path='+str(model_dir(base)),
        'rollout.model.unnorm_key=libero_spatial_no_noops', 'rollout.model.is_lora=false',
        'rollout.sampling_params.do_sample='+('true' if sampled else 'false'),
        'rollout.sampling_params.temperature_eval='+('1.6' if sampled else '0.0'),
        'rollout.sampling_params.top_p=1.0', 'rollout.sampling_params.top_k=-1',
        'env.eval.seed=0', 'env.eval.reset_gripper_open=false',
        'env.eval.video_cfg.save_video=false', 'env.eval.total_num_envs=100',
        'env.eval.rollout_epoch=5', 'env.eval.max_episode_steps=512',
        'env.eval.max_steps_per_rollout_epoch=512',
    ]


def preset(work):
    source = SOURCE/'evaluations/libero/libero_goal_openvlaoft_eval.yaml'
    raw = source.read_text()
    require(raw.count('env/libero_goal@env.eval') == 1, 'unexpected RLinf template')
    config = work/'config'
    config.mkdir()
    text = raw.replace('env/libero_goal@env.eval', 'env/libero_spatial@env.eval')
    text = text.replace('libero_goal_no_noops', 'libero_spatial_no_noops')
    (config/'official_spatial.yaml').write_text(text)
    return config


def verify_snapshot(mode):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(SOURCE), *args], text=True).strip()
    require(git('rev-parse', 'HEAD') == COMMIT and git('rev-parse', 'HEAD^{tree}') == TREE
            and not git('status', '--porcelain', '--untracked-files=all'), 'RLinf source drift')
    repo, rev, digest = MODELS[mode]
    root = model_dir(mode)
    meta = (BUNDLE/(root.name+'.hub.json')).read_bytes()
    require(hashlib.sha256(meta).hexdigest() == digest, 'model manifest changed')
    hub = json.loads(meta)
    require(hub['id'] == repo and hub['sha'] == rev, 'wrong release')
    files = {item['rfilename']: item for item in hub['siblings']}
    require({p.name for p in root.iterdir()} == set(files), 'unexpected or missing release files')
    total = 0
    for name, spec in files.items():
        file = root/name
        require(file.is_file() and not file.is_symlink() and file.stat().st_size == spec['size'], name)
        if 'lfs' in spec:
            h = hashlib.sha256()
            expected = spec['lfs']['sha256']
        else:
            h = hashlib.sha1(('blob '+str(spec['size'])+'\0').encode())
            expected = spec['blobId']
        with file.open('rb') as stream:
            for data in iter(lambda: stream.read(8*1024**2), b''):
                h.update(data)
        require(h.hexdigest() == expected, 'invalid release file '+name)
        total += spec['size']
    return dict(repo=repo, revision=rev, verified_files=len(files), verified_bytes=total)


def cpu_guard(work, mode, *, checkpoint=None):
    import torch
    import mujoco
    import rlinf
    import libero
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from libero.libero.benchmark import get_benchmark_dict
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
    from rlinf.envs.sim.libero.libero_env import LiberoEnv
    from ray._private.services import get_node_ip_address
    import ipaddress
    require(ipaddress.ip_address(get_node_ip_address()).is_loopback, 'private Ray namespace')
    require(EnvWorker and MultiStepRolloutWorker and LiberoEnv and 'sitecustomize' not in sys.modules,
            'unexpected startup hook')
    require(Path(rlinf.__file__).resolve().is_relative_to(SOURCE)
            and Path(libero.__file__).resolve().is_relative_to(DIST), 'unexpected imports')
    with initialize_config_dir(version_base='1.1', config_dir=str(work/'config')):
        cfg = compose(config_name='official_spatial', overrides=overrides(mode, work, checkpoint=checkpoint))
    check_recipe(cfg, mode, checkpoint=checkpoint)
    suite = get_benchmark_dict()['libero_spatial']()
    require(suite.n_tasks == 10 and all(len(suite.get_task_init_states(i)) == 50 for i in range(10)),
            'incorrect initial state pool')
    libs = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                   if 'libmujoco.so.' in line})
    require(mujoco.__version__ == '3.3.7' and len(libs) == 1 and libs[0].endswith('libmujoco.so.3.3.7'),
            'unexpected physics engine')
    require(not torch.cuda.is_initialized(), 'CPU validation touched CUDA')
    result = dict(mode=mode, valid=True, rlinf_git_commit=COMMIT, cuda_initialized=False,
                  python=sys.version.split()[0], torch=str(torch.__version__), mujoco=libs[0],
                  source=rlinf.__file__, libero=libero.__file__,
                  sampling=OmegaConf.to_container(cfg.rollout.sampling_params),
                  task_count=10, per_task=50, envs=100, waves=5, runs=2 if mode == 'official-spatial-grpo' else 1)
    if checkpoint is not None:
        return dict(result, runs=1, checkpoint=str(checkpoint))
    print(json.dumps(result), flush=True)


def check_recipe(cfg, mode, *, checkpoint=None):
    e, model, sp = cfg.env.eval, cfg.rollout.model, cfg.rollout.sampling_params
    base = mode if checkpoint is None else 'official-spatial-sft'
    if checkpoint is not None:
        require(cfg.runner.ckpt_path == str(checkpoint) and cfg.runner.resume_dir is None
                and cfg.rollout.rollout_backend == 'huggingface' and not model.add_value_head
                and not model.use_proprio and not model.use_film and model.num_images_in_input == 1
                and model.precision == 'bf16' and model.num_action_chunks == 8 and model.action_dim == 7
                and e.specific_reset_id is None, 'wrong checkpoint or actor')
    require(cfg.runner.only_eval and cfg.runner.task_type == 'embodied_eval' and not model.is_lora
            and model.implement_version == 'rlinf' and model.model_type == 'openvla_oft'
            and model.unnorm_key == 'libero_spatial_no_noops' and model.max_prompt_length == 128
            and model.model_path == str(model_dir(base)), 'wrong evaluation model')
    require(e.task_suite_name == 'libero_spatial' and e.is_eval and e.seed == 0 and e.group_size == 1
            and e.use_fixed_reset_state_ids and e.auto_reset and e.ignore_terminations
            and not e.reset_gripper_open and e.get('num_steps_wait', 15) == 15
            and e.max_steps_per_rollout_epoch == e.max_episode_steps == 512
            and e.total_num_envs == 100 and e.rollout_epoch == 5 and not e.get('task_id_filter')
            and not e.video_cfg.save_video, 'wrong evaluation protocol')
    sampled = mode in ('official-spatial-grpo', SFT_SAMPLE)
    require(sp.temperature_eval == (1.6 if sampled else 0.0) and sp.do_sample == sampled and sp.top_p == 1.0
            and sp.top_k == -1, 'sampling mode')


def tally(text):
    entries = [(int(t), int(i), ok == 'True') for t, i, ok in CASE.findall(text)]
    require(len(entries) == 500 and {(t, i) for t, i, _ in entries} == TASKS, 'expected 500 unique trials')
    entries.sort()
    wins = [sum(ok for task, i, ok in entries if task == t) for t in range(10)]
    return dict(episodes=500, successes=sum(wins), by_task=wins, rows=entries)


def collect(work):
    driver = (work/'driver.log').read_text(errors='replace')
    samples = [('driver', driver)]
    logs = work/'tmp/ray/session_latest/logs'
    for suffix in ['err', 'out']:
        paths = sorted(logs.glob('worker-*.'+suffix))
        samples.append((suffix, '\n'.join(p.read_text(errors='replace') for p in paths)))
    evidence = {}
    for source, raw in samples:
        try:
            evidence[source] = tally(raw)
        except ValueError:
            continue
    require(evidence and all(r == next(iter(evidence.values())) for r in evidence.values()),
            'no consistent complete per-case RLinf receipts')
    result = next(iter(evidence.values()))
    require('eval/success_once' in driver and 'eval/num_trajectories' in driver, 'missing RLinf metrics')
    result['sources'] = list(evidence)
    return result


def run_in_namespace(work, mode, *, gpu, checkpoint=None,renderer=None):
    from weaver_run.reference_site import rlinf_task0_run as host
    for d in ['home', 'tmp', 'cache', 'libero-config']:
        (work/d).mkdir()
    package = DIST/'libero/libero'
    paths = dict(benchmark_root=package, assets=package/'assets', init_states=package/'init_files',
                 bddl_files=package/'bddl_files', datasets=package.parent/'datasets')
    (work/'libero-config/config.yaml').write_text(''.join(f'{k}: {v}\n' for k, v in paths.items()))
    config = preset(work)
    env = host.environment(work, gpu)
    env = {k: v for k, v in env.items() if not k.startswith('RLINF_SPATIAL_')}
    env.update(PYTHONPATH=os.pathsep.join([str(SOURCE), str(DIST)]),
               EMBODIED_PATH=str(SOURCE/'examples/embodiment'), RAY_DEDUP_LOGS='0',
               RLINF_LOG_LEVEL='INFO', HYDRA_FULL_ERROR='1')
    prefix = [*host.namespace_argv(work, enable_gpu=gpu), str(host.VENV/'bin/python'), '-Bu']
    # Clean Python process in the same filesystem namespace. No AcceRL import or model hook.
    if not gpu:
        require(checkpoint is None, 'checkpoint admission uses a separate CPU source audit')
        command = [*prefix, '-c', 'import runpy, sys;from pathlib import Path;'
                   'runpy.run_path(sys.argv[1],run_name="guard")["cpu_guard"](Path(sys.argv[2]),sys.argv[3])',
                   str(Path(__file__).resolve()), str(work), mode]
        out = subprocess.check_output(command, env=env, timeout=210, text=True)
        return json.loads(out.strip().splitlines()[-1])
    inventory = subprocess.check_output([*prefix, '-c',
        'import subprocess;print(subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid",'
        '"--format=csv,noheader"],text=True).strip())'], env=env, text=True)
    host.check_card_order(inventory)
    host.write_result(work/'gpu_binding.json', dict(devices=inventory.splitlines()))
    if renderer is not None:
        from weaver_run.reference_site.rlinf_compact import render_route,matched
        require(checkpoint is not None and renderer['width']==25 and renderer['assignment']==[0,34,33,33]
                and hashlib.sha256(Path(render_route.__file__).read_bytes()).hexdigest()==renderer['module_sha256'],
                'unexpected evaluation placement')
        src=SOURCE/matched.FILES['reset'][0]
        require(src.resolve(strict=True)==src,'redirected renderer module')
        payload=render_route.patch(src.read_bytes(),25)
        require(hashlib.sha256(payload).hexdigest()==renderer['patch_sha256'],'changed renderer module')
        route=work/'render_venv.py'
        with route.open('xb')as f:f.write(payload)
        prefix=[*prefix[:-2],'--ro-bind',str(route),str(src),*prefix[-2:]]
    argv = [*prefix, str(ENTRY), '--config-path', str(config), '--config-name', 'official_spatial',
            *overrides(mode, work, checkpoint=checkpoint)]
    host.write_result(work/'invocation.json', dict(entry=str(ENTRY), args=argv[len(prefix)+1:],
                                                  pythonpath=env['PYTHONPATH'], commit=COMMIT))
    with (work/'driver.log').open('xb') as log:
        subprocess.run(argv, env=env, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=4700)
    return collect(work)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=tuple(MODELS), required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from weaver_run.reference_site import rlinf_task0_run as host
    root = args.output.resolve()
    require(root.parent == HOME/'experiments' and host.RLINF_COMMIT == COMMIT, 'original site only')
    release = verify_snapshot(args.mode)
    if args.check_only:
        with tempfile.TemporaryDirectory(dir=root.parent, prefix='.official-check-') as scratch:
            status = run_in_namespace(Path(scratch), args.mode, gpu=False)
        print(json.dumps(dict(status, release=release)))
        return
    spec = json.loads((root/'experiment.json').read_bytes())
    require(os.environ.get('EXPERIMENT_QUEUE_JOB_ID') and
            os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == list(host.GPU_UUIDS)
            and spec['admission']['release'] == release and spec['mode'] == args.mode, 'queue lease or model')
    result = dict(complete=False, mode=args.mode, git_commit=spec['git_commit'], release=release,
                  rlinf_git_commit=COMMIT, rounds=[])
    for i in range(2 if args.mode == 'official-spatial-grpo' else 1):
        work = root/f'round{i+1}'
        work.mkdir()
        evidence = run_in_namespace(work, args.mode, gpu=True)
        host.write_result(work/'cases.json', evidence)
        result['rounds'].append(dict(episodes=500, successes=evidence['successes'], by_task=evidence['by_task']))
        host.write_result(root/'official_results.json', result)
    total = sum(m['successes'] for m in result['rounds'])
    result.update(complete=True, successes=total, episodes=500*len(result['rounds']),
                  success_rate=total/(500*len(result['rounds'])))
    host.write_result(root/'official_results.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
