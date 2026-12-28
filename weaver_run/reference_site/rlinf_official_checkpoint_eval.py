"""Evaluate a completed Spatial GRPO actor with the unmodified RLinf evaluator.

The stock HF worker loads the ten-task SFT policy, then calls strict
load_state_dict on runner.ckpt_path. Run greedy and sampled evaluation as
independent jobs within one queue lease so each covers all 500 distinct cases.
"""
import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
import time

FILE = Path(__file__).resolve()
MODE = 'official-spatial-checkpoint'
RENDER_MODE = MODE+'-render3'
DECODERS = {'greedy':'official-spatial-sft', 'stochastic':'official-spatial-grpo'}
HISTORICAL = '261210_tri_grpo_sync41_480k'
HISTORICAL_COMMIT = 'a467df425f55ced354edbcdc1c5094f3bad28f42'
HISTORICAL_SHA = 'e72c0bd8c0d117c27170a7f22efee3b52d083b6dd41c93967f47df866d425b78'
HF_SHA = 'd33a2bdb46ea383335fd5127fcf3c730b7135933700d24b49a7b641bf50dbc47'


def sibling(name):
    # The isolated evidence reader must not add project packages to PYTHONPATH.
    spec = importlib.util.spec_from_file_location(name, FILE.with_name(name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = sibling('rlinf_official_eval')
resume = sibling('rlinf_official_resume')
t, read, require = resume.t, resume.read, ev.require


def saved_step(source, step):
    """Allow only the steps actually produced in the selected training output."""
    require(type(step) is int and source['source_step'] < step <= source['target_step'], 'step outside source')
    if source['mode'] == t.MODE:
        require(step == 1, 'first outer step only')
        return None if source['needs_recheck'] else source['report']['checkpoint']
    require(source['mode'] in (resume.MODE,*resume.control.MODES) and not source['needs_recheck'],
            'unsupported training source')
    found = [r['checkpoint'] for r in source['report']['per_step'] if r['step'] == step]
    require(len(found) == 1 and found[0] is not None, 'missing or repeated checkpoint')
    return found[0]


def historical_source(root, step, host):
    """The only local-recipe exception is the hash-pinned #202 final full GRPO actor."""
    require(root.name == HISTORICAL and step == 61, 'historical source is limited to #202 step 61')
    spec, sub = read(root/'experiment.json'), read(root/'submission.json')
    ckpt = read(root/'training_complete.json')
    binding = read(root/'gpu_binding.json')
    host.check_card_order('\n'.join(binding['inventory']))
    require(binding['cuda_uuids'] == [v.removeprefix('GPU-') for v in host.GPU_UUIDS], 'historical GPU binding')
    folder = root/'spatial3_public_traj1_sync_grpo/checkpoints/global_step_61'
    weights = str(folder/'actor/model_state_dict/full_weights.pt')
    require(spec['profile'] == 'rlinf_spatial10' and spec['mode'] == sub['mode'] == 'sync512grpo'
            and spec['label'] == sub['label'] == root.name and spec['output'] == sub['output'] == str(root)
            and spec['git_commit'] == sub['git_commit'] == HISTORICAL_COMMIT
            and spec['rlinf_git_commit'] == sub['rlinf_git_commit'] == ev.COMMIT
            and spec['settings']['task_ids'] == [5,7,8] and spec['settings']['training_seed'] == 41
            and read(root/'worker_result.json')['state'] == 'completed'
            and read(root/'training_task_histogram.json')['generated_valid_actions'] == 482407
            and ckpt['global_step'] == step and ckpt['full_weights'] == weights, 'historical source mismatch')
    for i in range(4):
        ident = read(root/f'frozen_final_rlinf_shard{i}.json')['identity']
        require(ident['weights_sha256'] == HISTORICAL_SHA and ident['weights_path'] == weights
                and ident['policy_step'] == step, 'historical frozen actor mismatch')
    return folder, dict(mode='sync512grpo', job_id=sub['job_id'], git_commit=HISTORICAL_COMMIT,
                        needs_recheck=False), dict(sha256=HISTORICAL_SHA, size=15082826535, full_weights=weights)


def source_details(label, step, host):
    from weaver_run.reference_site.green_probe_queue import DATABASE, _matches
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', label), 'invalid source')
    root = ev.HOME/'experiments'/label
    require(root.resolve(strict=True) == root, 'redirected source')
    if label == HISTORICAL:
        folder, source, saved = historical_source(root, step, host)
    else:
        source = resume.source_record(ev, label, allow_evidence_retry=True, evaluation=True)
        saved = saved_step(source, step)
        folder = resume.directory(root, step)
    job = read(root/'experiment.json')['job']
    with closing(sqlite3.connect(DATABASE.as_uri()+'?mode=ro', uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute('SELECT * FROM jobs WHERE id=?', (source['job_id'],)).fetchone()
    require(row and _matches(row, job) and job['submission_id'] == 'weaver-rlinf-sp10-'+label
            and job['cwd'] == str(ev.HOME/'library/rlinf-spatial10-code'/source['git_commit'])
            and ((row['state'] == 'succeeded' and row['exitcode'] == 0 and not source['needs_recheck'])
                 or (row['state'] == 'failed' and source['needs_recheck'] and label == '261216_official_train1')),
            'source queue receipt')
    weights = folder/'actor/model_state_dict/full_weights.pt'
    require(weights.resolve(strict=True) == weights and weights.is_file(), 'missing or redirected weights')
    extra={}
    if source['mode'] in resume.control.variants.EXPORT:
        origin=resume.control.variants.origin(resume.control.variants.protocol(source['mode']))
        require(source['source_step']==origin and resume.control.variants.valid_end(origin,step)
                and (step==origin+2 or source['mode'] in resume.control.variants.SPAN)
                and saved and source['report']['evaluation_only'],'frozen export scope')
        extra['evaluation_proof']={k:saved[k]for k in ('metadata_sha256','dcp_shards','counter_sha256')}
        if 'window_diagnostics_replay'in source:
            extra['window_diagnostics_replay']=source['window_diagnostics_replay']
    return dict(source_label=label, source_mode=source['mode'], source_job_id=source['job_id'],
                source_commit=source['git_commit'], target_step=step, source_evidence_retry=source['needs_recheck'],
                weights=str(weights),**extra), saved


def check_weights(state, saved, step):
    resume.check_updates(state, step, full=True)
    require(state['tensor_count'] == 982 and state['size'] > 0, 'strict full actor layout')
    if saved is not None:
        fields = ('sha256','changed_tensors','size','full_weights','dcp_shards','tensor_count',
                  'metadata_sha256','optimizer_step_histogram','counter_sha256')
        require(all(state[k] == saved[k] for k in fields if k in saved), 'source checkpoint drift')


def check_metrics(driver, events, cases):
    """Require upstream summary, TensorBoard and unique trial receipts to agree."""
    require(cases['episodes'] == 500 and len(cases['by_task']) == 10
            and all(0 <= v <= 50 for v in cases['by_task'])
            and cases['successes'] == sum(cases['by_task']), 'invalid task totals')
    out = {}
    for tag, expected in [('eval/success_once',cases['successes']/500),
                          ('eval/num_trajectories',500), ('eval/episode_len',512)]:
        matches = re.findall(r"['\"]"+re.escape(tag)+r"['\"]\s*:\s*(?:array\()?([-+.0-9eE]+)", driver)
        rows = events.get(tag, [])
        require(len(matches) == len(rows) == 1 and rows[0][0] == 0
                and all(math.isclose(float(v), expected, rel_tol=0., abs_tol=1e-6)
                        for v in (matches[0], rows[0][1])), 'inconsistent RLinf metric '+tag)
        out[tag] = rows[0][1]
    return out


def inspect_cpu(work, provenance, decoder):
    import torch
    from omegaconf import OmegaConf
    weights = Path(provenance['weights'])
    if decoder:
        logs = work/'results/tensorboard'
        cfg = OmegaConf.load(logs/'config.yaml')
        ev.check_recipe(cfg, DECODERS[decoder], checkpoint=weights)
        require(cfg.runner.logger.log_path == str(work/'results'), 'unexpected upstream run directory')
        result = t.read_events(logs)
    else:
        status = [ev.cpu_guard(work, mode, checkpoint=weights) for mode in DECODERS.values()]
        proof=provenance.get('evaluation_proof')
        require((proof is not None)==(provenance.get('source_mode') in resume.control.variants.EXPORT),
                'frozen proof not applicable')
        saved = resume.inspect_step(weights.parents[2], ev.model_dir(t.SFT), provenance['target_step'], full=True,
                                    **({'proof':proof, 'origin':resume.control.variants.origin(
                                        resume.control.variants.protocol(provenance['source_mode']))}
                                       if proof is not None else {}))
        result = dict(checkpoint=saved, protocols=status)
        if provenance['source_evidence_retry']:
            train_dir = ev.HOME/'experiments'/provenance['source_label']/'train1'
            logs = train_dir/'results/tensorboard'
            result['recovered_recipe'] = t.recipe(OmegaConf.load(logs/'config.yaml'), train_dir, ev.model_dir(t.SFT))
    require(not torch.cuda.is_initialized(), 'CPU audit touched CUDA')
    return result


def cpu_read(work, host, provenance, *, decoder=None):
    prefix, env = t.namespace(work, False, ev, host)
    snippet = ('import json,sys,runpy;from pathlib import Path;'
               'f=runpy.run_path(sys.argv[1],run_name="audit");'
               'r=f["inspect_cpu"](Path(sys.argv[2]),json.loads(sys.argv[3]),sys.argv[4]);'
               'print(json.dumps(r,allow_nan=False))')
    cmd = [*prefix,'-c',snippet,str(FILE),str(work),json.dumps(provenance),decoder or '']
    raw = subprocess.check_output(cmd, env=env, text=True, timeout=900 if not decoder else 120)
    return json.loads(raw.strip().splitlines()[-1])


def admission(label, step, host, *, execution=MODE):
    require(execution in (MODE,RENDER_MODE),'unknown evaluator')
    provenance, previous = source_details(label, step, host)
    if execution==RENDER_MODE:
        from weaver_run.reference_site.rlinf_compact import matched,render_route
        require(step==9 and provenance['source_mode']in resume.control.variants.EXPORT,
                'renderer control limited to frozen S9 exports')
        source=ev.SOURCE/matched.FILES['reset'][0]
        require(source.resolve(strict=True)==source,'redirected LIBERO source')
        payload=render_route.patch(source.read_bytes(),25)
        provenance['render_route']=dict(width=25,assignment=[0,34,33,33],
             module_sha256=hashlib.sha256(Path(render_route.__file__).read_bytes()).hexdigest(),
             patch_sha256=hashlib.sha256(payload).hexdigest())
    release = ev.verify_snapshot(t.SFT)
    worker = ev.SOURCE/'rlinf/workers/rollout/hf/huggingface_worker.py'
    require(hashlib.sha256(worker.read_bytes()).hexdigest() == HF_SHA, 'changed upstream checkpoint loader')
    with tempfile.TemporaryDirectory(dir=ev.BUNDLE/'tmp',prefix='checkpoint-check-') as temp:
        work = Path(temp)
        t.prepare(work, ev)
        ev.preset(work)
        status = cpu_read(work, host, provenance)
    saved = status['checkpoint']
    check_weights(saved, previous, step)
    require(saved['full_weights'] == provenance['weights'], 'unexpected actor path')
    return dict(provenance, **status, release=release, mode=execution, valid=True, cuda_initialized=False,
                rlinf_git_commit=ev.COMMIT, weights_sha256=saved['sha256'], loader_sha256=HF_SHA)


def summarize(rounds):
    require([r['decoder'] for r in rounds] == list(DECODERS), 'incomplete or reordered decoders')
    return {r['decoder']: dict(episodes=500, successes=r['successes'], success_rate=r['successes']/500,
                               by_task=r['by_task'], tri_successes=sum(r['by_task'][k] for k in (5,7,8)),
                               tri_episodes=150) for r in rounds}


def run(root, label, step, host, *, execution=MODE):
    require(execution in (MODE,RENDER_MODE),'unknown evaluator')
    spec, job_id = t.verify_lease(root, ev, host, mode=execution, runner=FILE,
                                  extra=['--source',label,'--step',str(step)])
    require(spec['job']['timeout_seconds'] == 10800, 'expected three-hour lease')
    output = root/'official_results.json'
    require(not output.exists(), 'checkpoint evaluation output already exists')
    report = dict(mode=execution, source_label=label, target_step=step, git_commit=spec['git_commit'],
                  rlinf_git_commit=ev.COMMIT, job_id=job_id, complete=False, state='running',
                  phase='admission', rounds=[], started_ns=time.time_ns())
    try:
        host.write_result(output, report)
        check = admission(label, step, host, execution=execution)
        require(check == spec['admission'], 'trained actor or evaluation admission changed')
        report.update({k:check[k] for k in ('source_commit','source_job_id','source_mode','source_evidence_retry',
                                           'weights','weights_sha256','release','checkpoint','loader_sha256')})
        if 'window_diagnostics_replay'in check:
            report['window_diagnostics_replay']=check['window_diagnostics_replay']
        if execution==RENDER_MODE:
            report.update(render_route=check['render_route'],renderer={})
        weights = Path(check['weights'])
        initial = weights.stat()
        for decoder, mode in DECODERS.items():
            work = root/decoder
            work.mkdir()
            report['phase'] = decoder
            host.write_result(output, report)
            if execution==RENDER_MODE:
                from weaver_run.reference_site.rlinf_compact import render_route
                cases=ev.run_in_namespace(work,mode,gpu=True,checkpoint=weights,renderer=check['render_route'])
                report['renderer'][decoder]=render_route.evidence(work,25)
            else:
                cases = ev.run_in_namespace(work, mode, gpu=True, checkpoint=weights)
            host.write_result(work/'cases.json', cases)
            current = weights.stat()
            require((initial.st_ino,initial.st_size,initial.st_mtime_ns)
                    == (current.st_ino,current.st_size,current.st_mtime_ns), 'weights changed during evaluation')
            events = cpu_read(work, host, check, decoder=decoder)
            metrics = check_metrics((work/'driver.log').read_text(errors='replace'), events, cases)
            report['rounds'].append(dict(decoder=decoder, metrics=metrics, sources=cases['sources'],
                episodes=cases['episodes'], successes=cases['successes'], by_task=cases['by_task'],
                case_sha256=hashlib.sha256((work/'cases.json').read_bytes()).hexdigest()))
            host.write_result(output, report)
        report.update(complete=True, state='completed', phase='done', by_mode=summarize(report['rounds']))
    except BaseException as exc:
        report.update(state='failed', error=str(exc)[:500])
        raise
    finally:
        report['finished_ns'] = time.time_ns()
        host.write_result(output, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=[MODE,RENDER_MODE])
    parser.add_argument('--source', required=True)
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(FILE.parents[2]))
    from weaver_run.reference_site import rlinf_task0_run as host
    root = args.output.resolve()
    require(root == args.output and root.parent == ev.HOME/'experiments' and root.name != args.source
            and host.RLINF_COMMIT == ev.COMMIT, 'expected a new output at the original site')
    result = (admission(args.source,args.step,host,execution=args.mode)if args.check_only else
              run(root,args.source,args.step,host,execution=args.mode))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
