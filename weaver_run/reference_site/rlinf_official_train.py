"""One unmodified, synchronous, ten-task Spatial GRPO outer step inside the GPU4-7 queue."""
import argparse
from collections import Counter
from contextlib import closing, ExitStack
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

MODE = 'official-spatial-train1'
SFT = 'official-spatial-sft'
PRESET = 'libero_spatial_grpo_openvlaoft'
NAME = MODE.replace('-', '_')
FILE = Path(__file__).resolve()
REPO = FILE.parents[2]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def overrides(work, model):
    return ['actor.model.model_path=' + str(model), 'runner.max_steps=1',
            'runner.logger.log_path=' + str(work/'results'), 'runner.logger.experiment_name=' + NAME,
            'env.train.video_cfg.save_video=false', 'env.eval.video_cfg.save_video=false',
            '+algorithm.log_group_success_metrics=true']


def recipe(cfg, work, model, *, target=1, resume=None, env_seed=0, interval=25, sharding='full_shard',
           actor_seed=1234, end_frame=False):
    """Check both CPU Hydra composition and the trainer's saved TensorBoard config."""
    e, m, a, sp = cfg.env.train, cfg.actor.model, cfg.algorithm, cfg.rollout.sampling_params
    r, fs = cfg.runner, cfg.actor.fsdp_config
    require(e.get('skip_intermediate_renders',False) is end_frame and
            not cfg.env.eval.get('skip_intermediate_renders',False),'unexpected camera observations')
    require(r.task_type == 'embodied' and not r.only_eval and r.max_steps == target and r.max_epochs >= target
            and r.resume_dir == resume and r.ckpt_path is None and r.val_check_interval < 0 and r.save_interval == interval
            and r.logger.experiment_name == NAME and r.logger.log_path == str(work/'results')
            and list(r.logger.logger_backends) == ['tensorboard'], 'runner budget or logging')
    require(cfg.cluster.num_nodes == 1 and dict(cfg.cluster.component_placement) in (
        {'actor,env,rollout': 'all'}, {'actor,env,rollout': '0-3'})
        and cfg.rollout.pipeline_stage_num == 1 and cfg.rollout.enable_offload and cfg.actor.enable_offload,
        'expected four colocated ranks per role with native offload')
    require(e.task_suite_name == 'libero_spatial' and e.seed == env_seed and e.use_fixed_reset_state_ids
            and not e.is_eval and not e.get('task_id_filter') and e.specific_reset_id is None
            and not e.auto_reset and not e.ignore_terminations and not e.reset_gripper_open
            and e.get('num_steps_wait', 15) == 15 and e.total_num_envs == 64 and e.rollout_epoch == 16
            and e.max_episode_steps == e.max_steps_per_rollout_epoch == 512
            and not e.video_cfg.save_video and not cfg.env.eval.video_cfg.save_video, 'Spatial protocol')
    require(m.model_type == 'openvla_oft' and m.implement_version == 'rlinf' and not m.is_lora
            and not m.add_value_head and not m.use_proprio and m.num_images_in_input == 1
            and m.max_prompt_length == 128 and m.unnorm_key == 'libero_spatial_no_noops'
            and m.precision == 'bf16' and m.num_action_chunks == 8 and m.action_dim == 7
            and m.model_path == cfg.rollout.model.model_path == str(model), 'Spatial SFT policy')
    require(a.adv_type == 'grpo' and a.loss_type == 'actor' and a.get('update_epoch', 1) == 1
            and a.group_size == e.group_size == 8 and a.filter_rewards and a.log_group_success_metrics
            and a.reward_type == 'action_level' and a.logprob_type == 'token_level'
            and a.reward_coef == e.reward_coef == 5 and (a.rewards_lower_bound, a.rewards_upper_bound) == (0.5, 4.5)
            and (a.clip_ratio_low, a.clip_ratio_high) == (0.2, 0.28)
            and sp.do_sample and sp.temperature_train == 1.6 and sp.top_k == -1 and sp.top_p == 1,
            'GRPO recipe')
    require(sharding in ('full_shard','shard_grad_op')
            and cfg.actor.training_backend == fs.strategy == 'fsdp' and fs.sharding_strategy == sharding
            and fs.gradient_checkpointing and fs.get('save_full_model_weights', True) and cfg.actor.seed == actor_seed
            and cfg.actor.optim.lr == 2e-5 and cfg.actor.optim.critic_warmup_steps == 0
            and cfg.actor.global_batch_size == 16384 and cfg.actor.micro_batch_size == 32, 'FSDP or optimizer')
    trials = e.total_num_envs * e.rollout_epoch
    slots = trials * e.max_steps_per_rollout_epoch
    return dict(tasks=10, envs=e.total_num_envs, rollout_epoch=e.rollout_epoch, trajectories=trials,
                groups=trials//e.group_size, nominal_actions=slots, global_batch=cfg.actor.global_batch_size,
                micro_batch=cfg.actor.micro_batch_size, outer_steps=1,
                optimizer_steps=slots//m.num_action_chunks//cfg.actor.global_batch_size,
                **({'skip_intermediate_renders':True} if end_frame else {}))


def cpu_guard(work, model, source, distro, commit, *, arguments=None, checks=None):
    import ipaddress
    import torch
    import libero
    import mujoco
    import ray
    import rlinf
    from hydra import compose, initialize_config_dir
    from ray._private.services import get_node_ip_address
    from libero.libero.benchmark import get_benchmark_dict
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
    require(EmbodiedFSDPActor and EnvWorker and MultiStepRolloutWorker and 'sitecustomize' not in sys.modules
            and Path(rlinf.__file__).resolve().is_relative_to(source) and Path(libero.__file__).resolve().is_relative_to(distro)
            and ipaddress.ip_address(get_node_ip_address()).is_loopback, 'unexpected imports or network')
    with initialize_config_dir(version_base='1.1', config_dir=str(source/'examples/embodiment/config')):
        cfg = compose(config_name=PRESET, overrides=overrides(work, model) if arguments is None else arguments)
        plan = recipe(cfg, work, model, **(checks or {}))
    suite = get_benchmark_dict()['libero_spatial']()
    require(suite.n_tasks == 10 and all(len(suite.get_task_init_states(i)) == 50 for i in range(10)), 'initial states')
    libs = {s.split()[-1] for s in Path('/proc/self/maps').read_text().splitlines() if 'libmujoco.so.' in s}
    require(len(libs) == 1 and next(iter(libs)).endswith('libmujoco.so.3.3.7') and mujoco.__version__ == '3.3.7',
            'physics engine')
    require(not ray.is_initialized() and not torch.cuda.is_initialized(), 'CPU admission started Ray or CUDA')
    return dict(valid=True, mode=MODE, cuda_initialized=False, rlinf_git_commit=commit, recipe=plan,
                python=sys.version.split()[0], torch=str(torch.__version__), mujoco=next(iter(libs)),
                rlinf=rlinf.__file__, libero=libero.__file__)


def metrics(events, plan):
    values = {}
    for tag in ('time/step', 'time/sync_weights', 'time/generate_rollouts', 'time/actor_training',
                'env/episode_len', 'env/num_trajectories', 'env/success_once',
                'rollout/loss_mask_fraction', 'rollout/group_filter_keep_fraction',
                'train/actor/grad_norm', 'train/actor/lr', 'train/actor/approx_kl', 'train/actor/clip_fraction'):
        rows = events.get(tag, [])
        require(len(rows) == 1 and rows[0][0] == 0 and math.isfinite(rows[0][1]), 'invalid TensorBoard '+tag)
        values[tag] = rows[0][1]
    require(values['env/num_trajectories'] == plan['trajectories'] and values['env/episode_len'] == 512
            and 0 <= values['env/success_once'] <= 1 and values['train/actor/grad_norm'] > 0
            and math.isclose(values['train/actor/lr'], 2e-5, rel_tol=1e-5)
            and all(v > 0 for k,v in values.items() if k.startswith('time/')), 'unexpected training metrics')
    keep = values['rollout/group_filter_keep_fraction']
    mask = values['rollout/loss_mask_fraction']
    require(0 < mask <= keep <= 1 and (keep*plan['groups']).is_integer(), 'empty or inconsistent GRPO groups')
    return dict(scalars=values, kept_groups=round(keep*plan['groups']),
                post_filter_actions=round(mask*plan['nominal_actions']))


def read_events(tb):
    # TensorBoard's CPU record reader avoids importing an unrelated TensorFlow installation.
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.errors import OutOfRangeError
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import PyRecordReader_New
    events = {}
    for path in sorted(tb.glob('events.out.tfevents.*')):
        reader = PyRecordReader_New(str(path), 0, b'', None)
        while True:
            try:
                reader.GetNext()
            except OutOfRangeError:
                break
            record = Event.FromString(reader.record())
            for value in record.summary.value:
                if value.HasField('simple_value'):
                    events.setdefault(value.tag, []).append((record.step, value.simple_value))
    return events


def optimizer_steps(dcp, metadata, keys, *, export=False, proof=None):
    import torch
    expected = {'fsdp_checkpoint.optimizers.state.'+k+'.step' for k in keys}
    counts = Counter()
    require(not (export and proof is not None),'counter source conflict')
    files = ({p.name: p.stat().st_size for p in dcp.glob('*.distcp') if not p.is_symlink()}
             if proof is None else proof['dcp_shards'])
    require(set(files) == {f'__{n}_0.distcp' for n in range(4)} and all(files.values()), 'incomplete DCP ranks')
    raw_hash=hashlib.sha256()
    spans=[]
    with ExitStack() as stack:
        if proof is None:
            readers = {name: stack.enter_context((dcp/name).open('rb')) for name in files}
        else:
            path=dcp/'adam_steps.bin'
            require(path.resolve(strict=True)==path and path.is_file() and not list(dcp.glob('*.distcp')),
                    'invalid frozen counter ledger')
            ledger=stack.enter_context(path.open('rb'))
        parts=metadata.storage_data.items()
        if export or proof is not None:
            parts=sorted(parts,key=lambda item:(item[1].relative_path,item[1].offset))
        for index, part in parts:
            require(part.relative_path in files and 0 <= part.offset < part.offset+part.length <= files[part.relative_path],
                    'DCP extent outside shard')
            if index.fqn not in expected:
                continue
            expected.remove(index.fqn)
            if proof is None:
                f = readers[part.relative_path]
                f.seek(part.offset)
                raw=f.read(part.length)
            else:
                raw=ledger.read(part.length)
            require(len(raw)==part.length,'short optimizer counter')
            if export or proof is not None:
                raw_hash.update(raw)
                spans.append([part.relative_path,part.offset,part.length])
            value = float(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True))
            require(value.is_integer() and value >= 0, 'invalid optimizer step')
            counts[int(value)] += 1
        if proof is not None:
            require(not ledger.read(1) and raw_hash.hexdigest()==proof['counter_sha256'],
                    'counter ledger content changed')
    require(not expected, 'missing Adam counters')
    return dict(dcp_shards=files, optimizer_step_histogram={str(k):v for k,v in sorted(counts.items())},
                **({'counter_sha256':raw_hash.hexdigest()} if export or proof is not None else {}),
                **({'_counter_ranges':spans} if export else {}))


def checkpoint(path, model, *, metadata_only=False, export=False, proof=None):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from safetensors import safe_open
    dcp = path/('evaluation_proof' if proof is not None else 'dcp_checkpoint')
    meta = FileSystemReader(str(dcp)).read_metadata()
    index = json.loads((model/'model.safetensors.index.json').read_bytes())['weight_map']
    weights = path/'model_state_dict/full_weights.pt'
    require(weights.is_file() and not weights.is_symlink(), 'full_weights.pt missing')
    state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    require(set(state) == set(index) and state, 'checkpoint keys differ from SFT release')
    receipt = optimizer_steps(dcp,meta,set(state),export=export,proof=proof) if export or proof is not None else optimizer_steps(dcp, meta, set(state))
    if metadata_only:
        for key, tensor in state.items():
            info = meta.state_dict_metadata['fsdp_checkpoint.model.'+key]
            require(tensor.shape == info.size and tensor.dtype == info.properties.dtype == torch.bfloat16,
                    'incorrect weight layout '+key)
        return dict(receipt, full_weights=str(weights), size=weights.stat().st_size, tensor_count=len(state))
    changed = 0
    for shard in sorted(set(index.values())):
        with safe_open(model/shard, framework='pt', device='cpu') as base:
            for key in (k for k,v in index.items() if v == shard):
                tensor = state[key]
                info = meta.state_dict_metadata['fsdp_checkpoint.model.'+key]
                src = base.get_tensor(key)
                require(tensor.shape == info.size == src.shape and tensor.dtype == info.properties.dtype == torch.bfloat16,
                        'incorrect weight layout '+key)
                require(torch.isfinite(tensor).all().item(), 'nonfinite weights '+key)
                changed += int(not torch.equal(tensor, src.to(dtype=tensor.dtype)))
    digest = hashlib.sha256()
    with weights.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2), b''):
            digest.update(block)
    return dict(receipt, full_weights=str(weights), sha256=digest.hexdigest(), size=weights.stat().st_size,
                tensor_count=len(state), changed_tensors=changed)


def verify_result(work, model):
    import torch
    from omegaconf import OmegaConf
    results = work/'results'
    tb = results/'tensorboard'
    plan = recipe(OmegaConf.load(tb/'config.yaml'), work, model)
    checkpoints = results/NAME/'checkpoints'
    require([p.name for p in checkpoints.glob('global_step_*')] == ['global_step_1'], 'outer step count')
    stats = metrics(read_events(tb), plan)
    saved = checkpoint(checkpoints/'global_step_1/actor', model)
    require(not torch.cuda.is_initialized(), 'CPU evidence reader touched CUDA')
    return dict(recipe=plan, metrics=stats, checkpoint=saved)


def validate_result(result, plan):
    saved = result['checkpoint']
    require(result['recipe'] == plan and saved['changed_tensors'] > 0 and
            saved['optimizer_step_histogram'] == {str(plan['optimizer_steps']): saved['tensor_count']},
            'recipe changed, weights unchanged or optimizer updates missing')


def namespace(work, gpu, ev, host):
    env = {k:v for k,v in host.environment(work, gpu).items() if not k.startswith('RLINF_SPATIAL_')}
    env.update(PYTHONPATH=os.pathsep.join([str(ev.SOURCE), str(ev.DIST)]),
               EMBODIED_PATH=str(ev.SOURCE/'examples/embodiment'), RAY_DEDUP_LOGS='0',
               RLINF_LOG_LEVEL='INFO', HYDRA_FULL_ERROR='1')
    prefix = [*host.namespace_argv(work, enable_gpu=gpu), str(host.VENV/'bin/python'), '-Bu']
    return prefix, env


def prepare(work, ev):
    for name in ('tmp', 'home', 'cache', 'libero-config'):
        (work/name).mkdir()
    p = ev.DIST/'libero/libero'
    paths = dict(benchmark_root=p, assets=p/'assets', init_states=p/'init_files',
                 bddl_files=p/'bddl_files', datasets=p.parent/'datasets')
    (work/'libero-config/config.yaml').write_text(''.join(f'{k}: {v}\n' for k,v in paths.items()))


def cpu_read(work, ev, host, *, finished=False):
    prefix, env = namespace(work, False, ev, host)
    code = ('import json, runpy, sys; from pathlib import Path; '
            'f=runpy.run_path(sys.argv[1],run_name="audit"); '
            'w,m,s,d=map(Path,sys.argv[2:6]); '
            'r=f["verify_result"](w,m) if sys.argv[7]=="verify" else f["cpu_guard"](w,m,s,d,sys.argv[6]); '
            'print(json.dumps(r,allow_nan=False))')
    cmd = [*prefix, '-c', code, str(FILE), str(work), str(ev.model_dir(SFT)), str(ev.SOURCE), str(ev.DIST),
           ev.COMMIT, 'verify' if finished else 'check']
    out = subprocess.check_output(cmd, env=env, timeout=900 if finished else 240, text=True)
    return json.loads(out.strip().splitlines()[-1])


def verify_lease(root, ev, host, *, mode=MODE, runner=FILE, extra=()):
    from weaver_run.reference_site.dispatcher.worker import process_identity, same_process
    from weaver_run.reference_site.green_probe_queue import DATABASE, _matches
    spec = json.loads((root/'experiment.json').read_bytes())
    job = spec['job']
    job_id = os.environ.get('EXPERIMENT_QUEUE_JOB_ID')
    require(spec['mode'] == mode and spec['profile'] == 'rlinf_spatial10' and spec['label'] == root.name
            and spec['output'] == str(root) and spec['rlinf_git_commit'] == ev.COMMIT
            and job['submission_id'] == 'weaver-rlinf-sp10-'+root.name and job['manual'] is False
            and Path.cwd() == REPO == ev.HOME/'library/rlinf-spatial10-code'/spec['git_commit']
            and job['cwd'] == str(REPO) and job['argv'][1:] == [
                '-I','-B',str(runner),'--mode',mode,'--output',str(root),*extra], 'unexpected job manifest')
    require(job_id and os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') == list(host.GPU_UUIDS)
            and os.environ.get('EXPERIMENT_QUEUE_MANUAL') == '0'
            and os.environ.get('EXPERIMENT_QUEUE_TIMEOUT_SECONDS') == str(job['timeout_seconds']), 'GPU lease')
    end = time.monotonic()+5
    with closing(sqlite3.connect(DATABASE.as_uri()+'?mode=ro', uri=True, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        while True:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            require(row and row['state']=='running' and row['launch_claim'] and _matches(row, job), 'no live claim')
            if row['identity_json'] or time.monotonic() >= end:
                break
            time.sleep(0.05)
    require(same_process(json.loads(row['identity_json'] or 'null'), process_identity(os.getpid())), 'queue birth')
    return spec, job_id


def run(root, ev, host):
    spec, job_id = verify_lease(root, ev, host)
    budget_end = time.monotonic() + spec['job']['timeout_seconds'] - 1080
    work = root/'train1'
    work.mkdir()
    prepare(work, ev)
    receipt = dict(complete=False, state='running', mode=MODE, job_id=job_id, git_commit=spec['git_commit'],
                   rlinf_git_commit=ev.COMMIT, started_ns=time.time_ns(), phase='admission')
    output = root/'official_results.json'
    try:
        host.write_result(output, receipt)
        release = ev.verify_snapshot(SFT)
        check = cpu_read(work, ev, host)
        require(dict(check, release=release) == spec['admission'], 'admitted environment or SFT changed')
        receipt.update(release=release, recipe=check['recipe'], phase='binding')
        prefix, env = namespace(work, True, ev, host)
        inventory = subprocess.check_output([*prefix, '-c',
            'import subprocess;print(subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid",'
            '"--format=csv,noheader"],text=True).strip())'], env=env, timeout=60, text=True)
        host.check_card_order(inventory)
        host.write_result(root/'gpu_binding.json', dict(devices=inventory.splitlines()))
        argv = [str(ev.SOURCE/'examples/embodiment/train_embodied_agent.py'), '--config-name', PRESET,
                *overrides(work, ev.model_dir(SFT))]
        host.write_result(work/'invocation.json', dict(argv=argv, pythonpath=env['PYTHONPATH'], commit=ev.COMMIT))
        receipt.update(phase='training', train_started_ns=time.time_ns())
        host.write_result(output, receipt)
        with (work/'driver.log').open('xb') as log:
            subprocess.run([*prefix, *argv], env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=max(1, budget_end-time.monotonic()))
        receipt.update(phase='evidence', train_finished_ns=time.time_ns())
        host.write_result(output, receipt)
        receipt.update(cpu_read(work, ev, host, finished=True))
        validate_result(receipt, check['recipe'])
        receipt.update(complete=True, state='completed', phase='done')
    except BaseException as exc:
        receipt.update(state='failed', error=str(exc)[:500])
        raise
    finally:
        receipt['finished_ns'] = time.time_ns()
        host.write_result(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=(MODE,))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(REPO))
    from weaver_run.reference_site import rlinf_official_eval as ev, rlinf_task0_run as host
    root = args.output.resolve()
    require(root == args.output and root.parent == ev.HOME/'experiments' and host.RLINF_COMMIT == ev.COMMIT,
            'original site only')
    if args.check_only:
        release = ev.verify_snapshot(SFT)
        with tempfile.TemporaryDirectory(dir=root.parent, prefix='.train1-check-') as scratch:
            prepare(Path(scratch), ev)
            result = dict(cpu_read(Path(scratch), ev, host), release=release)
    else:
        result = run(root, ev, host)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
