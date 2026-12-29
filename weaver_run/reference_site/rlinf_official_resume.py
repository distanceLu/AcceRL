"""Bounded multi-iteration Spatial GRPO with native RLinf FSDP resume.

The actor checkpoint restores model, optimizer, scheduler and actor RNG. A fresh
environment process is not restored by upstream. Use a distinct environment
seed range at a resume boundary and record that distinction in the receipt.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

FILE = Path(__file__).resolve()
# The CPU evidence reader runs in the same clean namespace as the upstream
# process. Import only the pure helpers, without adding AcceRL to PYTHONPATH.
_spec = importlib.util.spec_from_file_location('official_train', FILE.with_name('rlinf_official_train.py'))
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)
_control = importlib.util.spec_from_file_location('compact_control', FILE.with_name('rlinf_compact_control.py'))
control = importlib.util.module_from_spec(_control)
_control.loader.exec_module(control)
require = t.require
MODE = 'official-spatial-resume'
COLD = 'public-sft'


def read(path):
    require(path.is_file() and not path.is_symlink(), 'missing or redirected '+path.name)
    return json.loads(path.read_bytes())


def directory(root, step):
    return root/'train1/results'/t.NAME/'checkpoints'/f'global_step_{step}'


WINDOW_REPORT='cfbcbe0ff80a8f9420217cd3f16487b0a2753517ee625cfe4dca37d51561d613'


def replay_window(root,report):
    """Re-verify the one affected S9 export, including all terminal forwards.

    The old OFT counter included terminal probes but its verifier did not.
    Keep the native report intact. Rebuild every diagnostic from raw logs and
    require an exact match outside the two entries affected by that error.
    This is available only to the frozen evaluator, never for continuation.
    """
    from weaver_run.reference_site.rlinf_compact import matched
    raw=(root/'official_results.json').read_bytes()
    mode=control.variants.WINDOW
    require(root.name=='261223_g401_oft40' and report['mode']==mode
            and report['git_commit']=='6213ae256c3e72ec1ef2c453cedb934fc3d96eae'
            and report['job_id']=='c251fcd687fb459e89c63dd5affa15c2'
            and report['training_seed']==401 and report['evaluation_only']is True
            and (report['source_step'],report['target_step'])==(7,9)
            and hashlib.sha256(raw).hexdigest()==WINDOW_REPORT and json.loads(raw)==report,
            'unrecognized window export')
    old=report['matched']
    require(old['diagnostics_ok']is False and 'oft_window'not in old
            and old['live']==dict(valid=False,error='OFT action window: coverage or fallback'),
            'unexpected window diagnostics')
    result=matched.evidence(root/'train1',report['per_step'],401,'fixed4',mode=mode)
    require(result.get('diagnostics_ok')is True and result.get('live',{}).get('valid')is True
            and result.get('oft_window',{}).get('valid')is True,
            'incomplete window reconstruction')
    def other(m):
        return {k:v for k,v in m.items()if k not in ('live','diagnostics_ok','oft_window')}
    w=result['oft_window']
    require(other(result)==other(old)and w['probe_calls']==sum(x['probes']for x in old['terminal']['cycles'])==55
            and w['probe_rows']==16*w['probe_calls']and (w['worker_calls'],w['worker_rows'])==(7404,57278)
            and (w['actor_calls'],w['actor_rows'])==(1020,32640)and w['projection_positions']==[295,351]
            and (w['prompt'],w['length'],w['attention_length'])==(40,352,352),
            'window reconstruction disagrees with the recorded work')
    payload=json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    return dict(verified=True,native_verified=False,source_sha256=WINDOW_REPORT,
                replay_sha256=hashlib.sha256(payload).hexdigest(),probe_calls=w['probe_calls'],probe_rows=w['probe_rows'])


def source_record(ev, label, *, allow_evidence_retry=False, evaluation=False,follow=False):
    """Check a finished upstream training job's identities. Check the DCP separately."""
    from weaver_run.reference_site import rlinf_task0_run as host
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', label) and label != COLD, 'invalid source label')
    root = ev.HOME/'experiments'/label
    require(root.resolve(strict=True) == root, 'redirected source output')
    spec = read(root/'experiment.json')
    sub = read(root/'submission.json')
    report = read(root/'official_results.json')
    mode = spec['mode']
    a = spec['admission']
    commit = spec['git_commit']
    require(spec['profile'] == 'rlinf_spatial10'
            and mode not in control.PROFILE
            and (mode in (t.MODE, MODE) or (evaluation and mode in control.MODES)
                 or (follow and control.can_follow(mode)))
            and spec['label'] == sub['label'] == label and spec['output'] == sub['output'] == str(root)
            and spec['job']['submission_id'] == sub['submission_id'] == 'weaver-rlinf-sp10-'+label
            and report['job_id'] == sub['job_id'] and report['job_id']
            and re.fullmatch('[0-9a-f]{40}', commit) and report['git_commit'] == sub['git_commit'] == commit
            and a['valid'] is True and a['cuda_initialized'] is False
            and a['mode'] == sub['mode'] == report['mode'] == mode
            and a['rlinf_git_commit'] == sub['rlinf_git_commit'] == spec['rlinf_git_commit']
            == report['rlinf_git_commit'] == ev.COMMIT
            and a['release'] == report['release'] and a['recipe'] == report['recipe']
            and (a['release']['repo'], a['release']['revision']) == ev.MODELS[t.SFT][:2],
            'source identity or admission mismatch')
    host.check_card_order('\n'.join(read(root/'gpu_binding.json')['devices']))
    done = report['complete'] is True and report['state'] == 'completed' and report['phase'] == 'done'
    retry = (allow_evidence_retry and mode == t.MODE and report['complete'] is False
             and report['state'] == 'failed' and report['phase'] == 'evidence')
    require((done or retry) and report['train_started_ns'] < report['train_finished_ns'] <= report['finished_ns'],
            'source training did not finish cleanly')
    start, end = (0, 1) if mode == t.MODE else (a['source_step'], a['target_step'])
    if mode in (MODE, *control.MODES):
        expected_seed = a.get('training_seed') if mode in control.SEEDED else 4*start
        if mode in control.SEEDED:
            require(type(expected_seed) is int and 0 < expected_seed <= 1_000_000
                    and report.get('training_seed') == spec['settings'].get('training_seed') == expected_seed,
                    'source training seed mismatch')
        require(start == report['source_step'] and end == report['target_step']
                and a['source_label'] == report['source_label'] and report['env_seed'] == expected_seed
                and 1 <= end-start <= 6 and [x['step'] for x in report['per_step']] == list(range(start+1, end+1)),
                'incomplete source chain')
    if mode in control.MODES:
        require(done and report['experiment'] == mode and report['overlay'] == a['overlay']
                and control.valid_cycles(mode,end-start) and report['execution'] == control.verify_training(
                    root/'train1',mode,report['per_step']),
                'unconfirmed experimental checkpoint')
    if mode in control.variants.SERIES:
        require(evaluation and not follow and report['milestones']==series_points(report)
                and report['checkpoint']==report['per_step'][-1]['checkpoint'],
                'unverified multi-round milestones')
    extra={}
    if mode in control.variants.EXPORT:
        require(evaluation and not follow and a['evaluation_only'] and report['evaluation_only']
                and ((mode in control.variants.SFT_PAIR and start==0 and end in (2,4,6)) or
                     (mode not in control.variants.SFT_PAIR and start==7 and
                      (end==9 or (mode in control.variants.SPAN and end in (11,13)))))
                and report['checkpoint']==report['per_step'][-1]['checkpoint']
                and re.fullmatch('[0-9a-f]{64}',report['checkpoint']['counter_sha256']),
                'ineligible frozen-only endpoint')
        if report['matched']['diagnostics_ok']is not True:
            require(mode==control.variants.WINDOW and allow_evidence_retry,
                    'ineligible frozen-only endpoint')
            extra['window_diagnostics_replay']=replay_window(root,report)
    if done:
        require(report['checkpoint']['full_weights'] == str(directory(root,end)/'actor/model_state_dict/full_weights.pt'),
                'wrong final checkpoint path')
    return dict(mode=mode, root=root, job_id=report['job_id'], git_commit=commit, source_step=start,
                target_step=end, report=report, needs_recheck=not done,**extra)


def plan(label, target, record=None, *, mode=MODE, training_seed=None):
    require(mode in (MODE,*control.MODES), 'unsupported execution mode')
    if mode in control.SEEDED:
        require(type(training_seed) is int and 0 < training_seed <= 1_000_000, 'expected a positive matched training seed')
    else:
        require(training_seed is None, 'seed override is only available to matched runs')
    require((label == COLD) == (record is None), 'expected a completed source or public-sft')
    start = record['target_step'] if record else 0
    require(type(target) is int and type(start) is int and 0 <= start < target <= 1000
            and 1 <= target-start <= 6, 'expected one to six new outer steps')
    path = directory(record['root'], start) if record else None
    if record:
        require(record['root'].name == label and path.resolve(strict=True) == path, 'source step or path mismatch')
    cold_pair=mode in control.variants.SFT_PAIR
    if cold_pair:
        require(record is None and start==0 and control.variants.valid_end(start,target)
                and control.valid_cycles(mode,target),'SFT serial controls require a public, untrained origin')
    elif mode in control.MODES:
        require(record and not record['needs_recheck'] and control.valid_cycles(mode,target-start),
                'experimental runs require a completed official parent and a valid cycle count')
    if mode in control.FOLLOW:
        report=record['report']
        require(start in (9,11,13) and record['source_step']==start-2
                and record['mode']==(mode.replace('-follow-','-seed-') if start==9 else mode)
                and report.get('training_seed')==training_seed and report.get('matched',{}).get('diagnostics_ok') is True,
                'follow requires the verified same-seed arm at a completed two-round boundary')
    if mode in control.PROFILE:require(start==7 and target==8,'single-cycle S7 profile only')
    if mode in (control.variants.CALIBRATE,*control.variants.REPLAYS):
        require(label=='261217_official_s7' and record['mode']==MODE,'calibration requires the S7 reference')
    series=mode in control.variants.SERIES
    if mode in control.LAG and not cold_pair:
        require(start==7 and target in ((9,11,13) if series else (9,)) and record['mode']==MODE
                and label=='261217_official_s7','unexpected origin or horizon for paired training')
    return dict(source_label=label, source_step=start, target_step=target,
                **({'transient_checkpoint':True} if mode in control.PROFILE else {}),
                **({'evaluation_only':True} if mode in control.variants.EXPORT else {}),
                **({'save_endpoint_only':True,'stream_origin':7} if mode in control.FOLLOW else {}),
                **({'save_endpoint_only':target-start==2,'lag_protocol':mode} if mode in control.LAG else {}),
                **({'save_steps':list(range(start+2,target+1,2))} if series else {}),
                **({'draw_step_offset':control.variants.SFT_DRAW_OFFSET} if cold_pair else {}),
                **({'experiment': mode} if mode in control.MODES else {}),
                **({'training_seed':training_seed} if mode in control.SEEDED else {}),
                resume_dir=str(path) if path else None, env_seed=training_seed or 4*start,
                source_job_id=record['job_id'] if record else None,
                source_commit=record['git_commit'] if record else None,
                source_evidence_retry=bool(record and record['needs_recheck']),
                environment_rng_restored=False, rollout_rng_restored=False)


def save_points(p):
    start,end=p['source_step'],p['target_step']
    if p.get('experiment') in control.variants.SERIES:
        expected=list(range(start+2,end+1,2))
        mode=p['experiment']
        if mode in control.variants.SFT_PAIR:
            require(p.get('source_label')==COLD and p.get('source_job_id') is None
                    and p.get('source_commit') is None and p.get('resume_dir') is None
                    and p.get('draw_step_offset')==control.variants.SFT_DRAW_OFFSET
                    and not p.get('parent_checkpoint') and not p.get('resume_message_seen'),
                    'public SFT control cannot inherit optimizer state')
        require(start==control.variants.origin(control.variants.protocol(mode))
                and control.variants.valid_end(start,end) and p['save_steps']==expected and
                p['save_endpoint_only'] is (end-start==2) and
                p.get('evaluation_only',False) is (p['experiment'] in control.variants.SPAN)
                and not p.get('transient_checkpoint'),'incorrect series retention policy')
        return set(expected)
    require('save_steps' not in p,'unexpected checkpoint schedule')
    return {end} if p.get('save_endpoint_only') else set(range(start+1,end+1))


def series_points(p):
    """Pair each saved policy with its cumulative driver time, including its own save."""
    mode=p['experiment']
    require(mode in control.variants.SERIES and
            p['recipe'].get('skip_intermediate_renders',False) is (mode in control.variants.END_FRAME),
            'wrong series recipe')
    schedule=save_points(p)
    start=p['source_step']
    m=p['matched']
    if mode in control.variants.SFT_PAIR:
        require(m['draws']['draw_step_offset']==p['draw_step_offset'] and
                m['lag_runner']['mode']==m['lag_trace']['mode']==control.variants.protocol(mode)
                and m['lag_runner']['overlap_s']==0,'unexpected SFT policy, stream or overlap')
    require(m['diagnostics_ok']is True,'missing long-run evidence')
    runner,trace=m['lag_runner'],m['lag_trace']
    require(runner['valid'] and trace['valid'] and runner['series_end']==p['target_step'] and
            len(p['per_step'])==len(runner['cycles'])==len(trace['cycles'])==p['target_step']-start,
            'incomplete multi-round execution')
    from weaver_run.reference_site.rlinf_compact.lag_runner import _version as rollout_version
    protocol=control.variants.protocol(mode)
    points=[]
    last=runner['start_ns']
    for i,(item,row,d)in enumerate(zip(p['per_step'],runner['cycles'],trace['cycles'],strict=True),start+1):
        behavior=rollout_version(protocol,i,runner.get('admissions'))
        distance=4*(i-1-behavior)
        ck=item['checkpoint']
        require(item['step']==row['step']==d['step']==i and row['end_ns']>last and
                row['version']==d['behavior_version']==behavior and
                d['lags']==list(range(distance,distance+4)) and
                row['saved'] is (i in schedule) and (ck is not None)==row['saved'],
                'inconsistent milestone or stale policy')
        last=row['end_ns']
        if ck is not None:
            check_updates(ck,i,full=True)
            require(ck['tensor_count']==982,'unexpected model layout')
            elapsed=(last-runner['start_ns'])/1e9
            points.append(dict(step=i,net_seconds=elapsed,net_gpu_h=elapsed/900,
                               updates_added=(i-start)*4,sha256=ck['sha256']))
    return points


def arguments(work, model, p):
    base = [x for x in t.overrides(work, model) if not x.startswith('runner.max_steps=')]
    base.extend(['runner.max_steps='+str(p['target_step']), 'runner.save_interval='+str(checks(p)['interval'])])
    if p['resume_dir']:
        base.extend(['runner.resume_dir='+p['resume_dir'], 'env.train.seed='+str(p['env_seed'])])
    if 'training_seed' in p:
        if p.get('experiment') in control.variants.SFT_PAIR:
            base.append('env.train.seed='+str(p['env_seed']))
        base.append('actor.seed='+str(p['training_seed']))
    if p.get('experiment')in control.variants.END_FRAME:
        base.append('+env.train.skip_intermediate_renders=true')
    if checks(p)['sharding'] == 'shard_grad_op':
        base.append('actor.fsdp_config.sharding_strategy=shard_grad_op')
    return base


def checks(p):
    sharding = control.MODES[p['experiment']][1] if 'experiment' in p else 'full_shard'
    interval=p['target_step'] if p.get('save_endpoint_only') else 1
    if p.get('experiment')in control.variants.SERIES:
        if len(save_points(p))>1:interval=2
    return dict(target=p['target_step'], resume=p['resume_dir'], env_seed=p['env_seed'], interval=interval, sharding=sharding,
                actor_seed=p.get('training_seed',1234),
                **({'end_frame':True} if p.get('experiment')in control.variants.END_FRAME else {}))


def inspect_step(folder, model, step, *, full, export=False, proof=None, origin=7):
    from torch.distributed.checkpoint import FileSystemReader
    actor = folder/'actor'
    location='evaluation_proof' if proof is not None else 'dcp_checkpoint'
    require(not (proof is not None and export) and
            ((proof is None and not export) or (control.variants.valid_end(origin,step) and full)), 'unsupported endpoint proof')
    require(folder.resolve(strict=True) == folder and all(
        (actor/sub).resolve(strict=True) == actor/sub for sub in (location,'model_state_dict')),
        'checkpoint directories must be local to the training output')
    dcp = actor/location
    if proof is not None:
        meta=dcp/'.metadata'
        require(meta.resolve(strict=True)==meta and hashlib.sha256(meta.read_bytes()).hexdigest()==proof['metadata_sha256']
                and not (actor/'dcp_checkpoint').exists(),'redirected or stale endpoint proof')
    md = FileSystemReader(str(dcp)).read_metadata()
    names = set(md.state_dict_metadata)
    require('fsdp_checkpoint.rng' in names and any(x.startswith('fsdp_checkpoint.lr_schedulers.') for x in names)
            and any(x.endswith('.exp_avg_sq') for x in names) and any(x.endswith('.exp_avg') for x in names),
            'missing actor RNG, LR schedule or Adam moments')
    saved = (t.checkpoint(actor,model,export=export,proof=proof)if proof is not None or export
             else t.checkpoint(actor, model, metadata_only=not full))
    saved.update(metadata_sha256=hashlib.sha256((dcp/'.metadata').read_bytes()).hexdigest(),
                 verification='full' if full else 'metadata_and_counters')
    check_updates(saved, step, full=full)
    return saved


def check_updates(saved, step, *, full):
    require(saved['tensor_count'] > 0 and saved['optimizer_step_histogram'] ==
            {str(step * 4):saved['tensor_count']}, 'Adam counters disagree at step '+str(step))
    if full:
        require(saved['changed_tensors'] > 0 and re.fullmatch('[0-9a-f]{64}', saved['sha256']),
                'missing or unchanged actor weights')


def admission(work, model, source, dist, commit, p):
    import torch
    status = t.cpu_guard(work, model, source, dist, commit, arguments=arguments(work,model,p), checks=checks(p))
    if 'experiment' in p:
        from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
        require(EmbodiedFSDPActor._weaver_compact == control.MODES[p['experiment']], 'missing experimental actor')
    if 'training_seed' in p:
        from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
        from rlinf.envs.sim.libero.libero_env import LiberoEnv
        from rlinf.envs.sim.libero.venv import ReconfigureSubprocEnv
        from rlinf.data.schema.embodied_trajectory import RolloutOutput
        for cls in (EmbodiedFSDPActor, MultiStepRolloutWorker, LiberoEnv, ReconfigureSubprocEnv, RolloutOutput):
            require(cls._weaver_match == (p['experiment'],p['training_seed']), 'matched hook missing')
        mode=p['experiment']
        require(bool(EmbodiedFSDPActor._weaver_probe_balance)==(mode==control.variants.CALIBRATE),
                'incorrect migration probe')
        require(bool(EmbodiedFSDPActor._weaver_probe_repeat)==(mode in control.variants.REPLAYS) and
                bool(EmbodiedFSDPActor._weaver_strict_update)==(mode==control.variants.STRICT),
                'incorrect backward diagnostic')
        require(bool(getattr(MultiStepRolloutWorker,'_weaver_terminal',False))==
                ('-terminal' in mode or mode in control.PROBES or mode in control.LAG),
                'incorrect terminal inference path')
        require(bool(getattr(MultiStepRolloutWorker,'_weaver_interference_infer',False))==
                bool(getattr(EmbodiedFSDPActor,'_weaver_interference_actor',False))==
                (mode in control.PROBES),'unexpected interference hooks')
        if mode in control.LAG:
            from rlinf.runners.embodied_runner import EmbodiedRunner
            protocol=control.variants.protocol(mode)
            require(all(getattr(cls,'_weaver_lag_series',None)is (mode in control.variants.SERIES)
                        for cls in (EmbodiedRunner,EmbodiedFSDPActor,MultiStepRolloutWorker)),
                    'wrong series protocol')
            require(EmbodiedRunner._weaver_lag_runner==protocol and
                    EmbodiedFSDPActor._weaver_lag_runner_peer==('actor',protocol) and
                    MultiStepRolloutWorker._weaver_lag_runner_peer==('worker',protocol) and
                    bool(EmbodiedFSDPActor._weaver_lag_actor) and bool(MultiStepRolloutWorker._weaver_lag_worker),
                    'missing runner or policy version audit')
            require(bool(MultiStepRolloutWorker._weaver_live)==(mode in control.variants.LIVE)
                    and bool(EmbodiedFSDPActor._weaver_balance_rows)==(mode in control.variants.BALANCE)
                    and bool(getattr(EmbodiedFSDPActor,'_weaver_mps_peer',False))==
                    bool(getattr(MultiStepRolloutWorker,'_weaver_mps_peer',False))==(mode in control.variants.MPS),
                    'incompatible resource scheduling hooks')
            if mode in control.variants.INTERLEAVE:
                from rlinf.workers.env.env_worker import EnvWorker
                require(EnvWorker._weaver_match==(mode,p['training_seed']) and all(
                        cls._weaver_interleave for cls in (EnvWorker,MultiStepRolloutWorker,RolloutOutput)),
                        'missing environment interleave or ordered collector')
            if mode in control.variants.SFT_PAIR:
                require(MultiStepRolloutWorker._weaver_draw_step_offset==p['draw_step_offset']
                        and all(cls._weaver_interleave_start==0 for cls in
                                (EnvWorker,MultiStepRolloutWorker,RolloutOutput)),
                        'missing SFT stream pairing or index bounds')
            fixed=mode in control.variants.FIXED_PROBES
            if fixed or mode in control.variants.SPAN_OBSERVED:
                from rlinf.algorithms import losses
                require(EmbodiedFSDPActor._weaver_row_measurement is (mode in control.variants.SPAN_OBSERVED)
                        and losses._weaver_row_sink.get() is None,'missing row observer or dirty context')
            require(getattr(EmbodiedFSDPActor,'_weaver_fixed_probe',None)==(mode if fixed else None)
                    and getattr(MultiStepRolloutWorker,'_weaver_probe_rollout',False) is fixed,
                    'incorrect fixed-input probe hooks')
            if mode in control.variants.GIPO:
                from rlinf.algorithms import losses
                require(EmbodiedFSDPActor._weaver_gipo==losses._weaver_gipo_spec and
                        losses._weaver_gipo_spec['sigma']==control.variants.GIPO[mode],
                        'missing Gaussian actor objective')
            if mode in control.variants.SHARE:
                from rlinf.scheduler.cluster.cluster import Cluster
                require(all(cls._weaver_share==mode for cls in (Cluster,EmbodiedFSDPActor,MultiStepRolloutWorker)),
                        'missing role-specific worker setup')
            if mode in control.variants.GUARDED:
                from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import OpenVLAOFTForRLActionPrediction
                require(MultiStepRolloutWorker._weaver_guard and OpenVLAOFTForRLActionPrediction._weaver_guard,
                        'missing pre-sampler checks')
            if mode in control.variants.WINDOWS:
                from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import OpenVLAOFTForRLActionPrediction
                require(all(cls._weaver_window==40 for cls in
                            (OpenVLAOFTForRLActionPrediction,EmbodiedFSDPActor,MultiStepRolloutWorker)),
                        'missing action window')
                require(getattr(OpenVLAOFTForRLActionPrediction,'_weaver_full_singleton',False)
                        is (mode==control.variants.FULL_SINGLETON),'unexpected live singleton policy')
                from transformers.models.llama.modeling_llama import LlamaSdpaAttention
                require(getattr(LlamaSdpaAttention,'_weaver_sdpa_shape',None)==(
                        (352,440) if mode in control.variants.RESTORE_MODES else None),
                        'unexpected SDPA restore setting')
        require(ReconfigureSubprocEnv._weaver_reset_schedule==control.SEEDED[mode],
                'incorrect reset schedule')
        expected=32 if mode in control.variants.INTERLEAVE else 16
        require(getattr(ReconfigureSubprocEnv,'_weaver_redirect',None)==(expected if mode in control.variants.REDIRECT else None),
                'unexpected simulator device route')
        if mode in control.FOLLOW:
            require(LiberoEnv._weaver_reset_stream==(p['training_seed'],p['source_step']),
                    'environment stream not positioned for continuation')
    status.update(p, mode=p.get('experiment',MODE))
    if p['resume_dir']:
        folder = Path(p['resume_dir'])
        status['parent_checkpoint'] = inspect_step(folder, model, p['source_step'], full=p['source_evidence_retry'])
    require(not torch.cuda.is_initialized(), 'checkpoint verification initialized CUDA')
    return status


def audit_parent(status, record):
    if record is None:
        require(status['source_label'] == COLD and status['source_step'] == 0
                and status['resume_dir'] is None and 'parent_checkpoint' not in status, 'unexpected cold-start source')
        return
    saved = status['parent_checkpoint']
    if record['needs_recheck']:
        check_updates(saved, 1, full=True)
        return
    ref = record['report']['checkpoint']
    require(all(saved[k] == ref[k] for k in ('full_weights','size','tensor_count','optimizer_step_histogram','dcp_shards'))
            and ('metadata_sha256' not in ref or ref['metadata_sha256'] == saved['metadata_sha256']),
            'source DCP metadata or counters changed after training')


def per_step_metrics(events, geometry, start, end):
    require([i for i,_ in events.get('time/step', [])] == list(range(start,end)), 'incorrect TensorBoard step sequence')
    return {step:t.metrics({k:[(0,value) for i,value in rows if i == step-1]
                            for k,rows in events.items()},geometry)
            for step in range(start+1,end+1)}


def verify(work, model, p):
    import torch
    from omegaconf import OmegaConf
    logs = work/'results/tensorboard'
    cfg = OmegaConf.load(logs/'config.yaml')
    geometry = t.recipe(cfg, work, model, **checks(p))
    start, end = p['source_step'], p['target_step']
    metrics = per_step_metrics(t.read_events(logs), geometry, start, end)
    paths = {step:directory(work.parent,step) for step in save_points(p)}
    require(set(paths[end].parent.glob('global_step_*')) == set(paths.values()), 'unexpected checkpoint sequence')
    steps = []
    for step in metrics:
        opts={'export':True,'origin':start} if p.get('evaluation_only') else {}
        full=step==end or p.get('experiment')in control.variants.SERIES
        saved = inspect_step(paths[step], model, step, full=full,**opts) if step in paths else None
        steps.append(dict(step=step, metrics=metrics[step], checkpoint=saved))
    require(not torch.cuda.is_initialized(), 'CPU results check touched CUDA')
    return dict(recipe=geometry, per_step=steps, checkpoint=steps[-1]['checkpoint'],
                optimizer_updates_added=4*(end-start))


def profile_mount(prefix,work,temp):
    if temp is None:return prefix
    require(temp.resolve(strict=True)==temp and temp.parent==work.parent and temp.name.startswith('.profile-')
            and temp.is_dir() and prefix[0]=='bwrap' and prefix[-1]=='-Bu','unexpected profile directory')
    dest=directory(work.parent,8).parent
    require(dest.resolve()==dest and dest.is_relative_to(work),'unexpected checkpoint directory')
    return [*prefix[:-2],'--bind',str(temp),str(dest),*prefix[-2:]]


def cpu_read(work, ev, host, p, *, finished=False,temp=None):
    prefix, env = t.namespace(work, False, ev, host)
    prefix=profile_mount(prefix,work,temp)
    if 'experiment' in p and not finished:
        prefix = control.mount(prefix,work,ev.SOURCE,p['experiment'])
    code = ('import json,runpy,sys;from pathlib import Path;'
            'f=runpy.run_path(sys.argv[1],run_name="inspect_job");'
            'w,m,s,d=map(Path,sys.argv[2:6]);p=json.loads(sys.argv[7]);'
            'r=f["verify"](w,m,p) if sys.argv[8]=="verify" else f["admission"](w,m,s,d,sys.argv[6],p);'
            'print(json.dumps(r,allow_nan=False))')
    args = [*prefix,'-c',code,str(FILE),str(work),str(ev.model_dir(t.SFT)),str(ev.SOURCE),str(ev.DIST),
            ev.COMMIT,json.dumps(p),'verify' if finished else 'check']
    out = subprocess.check_output(args, env=env, text=True, timeout=900 if finished else 600)
    return json.loads(out.strip().splitlines()[-1])


def preflight(work, ev, host, p, record):
    release = ev.verify_snapshot(t.SFT)
    if record:
        require(record['report']['release'] == release, 'mismatched source SFT')
    overlay = control.prepare(work,ev.SOURCE,p['experiment'],p.get('training_seed'),p['source_step']) if 'experiment' in p else None
    status = cpu_read(work, ev, host, p)
    if overlay:
        status['overlay'] = overlay
    audit_parent(status,record)
    return dict(status, release=release)


def _stage_endpoint(root,temp,saved,step,*,origin=7):
    """Publish the exact full weights, original DCP metadata and all raw Adam
    step scalars. Only the new temporary training state's tensors expire.
    No truncation, rewriting of checkpoints, or changes to another job.
    """
    require(control.variants.valid_end(origin,step),'unexpected export step')
    target=directory(root,step)
    require(temp.parent==root and temp.name.startswith('.profile-') and temp.resolve(strict=True)==temp
            and not os.path.lexists(target) and target.resolve()==target,'unsafe export location')
    source=temp/f'global_step_{step}'/'actor'
    dcp=source/'dcp_checkpoint'
    full=source/'model_state_dict'/'full_weights.pt'
    require(full.resolve(strict=True)==full and full.is_file() and dcp.resolve(strict=True)==dcp and
            (dcp/'.metadata').resolve(strict=True)==dcp/'.metadata','invalid export source')
    require(saved['size']==full.stat().st_size and
            saved['full_weights']==str(target/'actor'/'model_state_dict'/'full_weights.pt') and
            saved['optimizer_step_histogram']=={str(4*step):982} and saved['tensor_count']==982 and
            len(saved['_counter_ranges'])==982 and
            hashlib.sha256((dcp/'.metadata').read_bytes()).hexdigest()==saved['metadata_sha256'],
            'unexpected export receipt')
    stage=temp/f'verified_endpoint_{step}'
    stage.mkdir()
    ledger=stage/'actor'/'evaluation_proof'
    ledger.mkdir(parents=True)
    (stage/'actor'/'model_state_dict').mkdir()
    dig=hashlib.sha256()
    with ExitStack() as stack:
        files={}
        for name,size in saved['dcp_shards'].items():
            src=dcp/name
            require(name in {f'__{i}_0.distcp' for i in range(4)} and src.resolve(strict=True)==src
                    and src.is_file() and src.stat().st_size==size,'export shard mismatch')
            files[name]=stack.enter_context(src.open('rb'))
        require(len(files)==4,'missing export rank')
        out=stack.enter_context((ledger/'adam_steps.bin').open('xb'))
        for name,offset,length in saved['_counter_ranges']:
            require(0<=offset<offset+length<=saved['dcp_shards'][name] and length<=1048576,
                    'invalid Adam counter location')
            fd=files[name]
            fd.seek(offset)
            raw=fd.read(length)
            require(len(raw)==length,'short Adam counter')
            dig.update(raw)
            out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    require(dig.hexdigest()==saved['counter_sha256'],'changed optimizer counter payload')
    os.link(dcp/'.metadata',ledger/'.metadata',follow_symlinks=False)
    os.link(full,stage/'actor'/'model_state_dict'/full.name,follow_symlinks=False)
    return stage,target


def retain_span(root,temp,evidence,end,*,origin=7):
    # Verify each newly produced milestone before publishing any of them.
    # Other runs and previous checkpoints are never inputs to the export.
    rows=evidence['per_step']
    require(control.variants.valid_end(origin,end) and len(rows)==end-origin and rows[-1]['checkpoint']==evidence['checkpoint'],
            'wrong export horizon or final checkpoint')
    staged=[]
    for step,row in enumerate(rows,origin+1):
        saved=row['checkpoint']
        require(row.get('step',step if end==9 else None)==step and
                (saved is not None)==((step-origin)%2==0),'missing, unordered or extra milestone')
        if saved is not None:
            stage,target=_stage_endpoint(root,temp,saved,step,origin=origin)
            staged.append((stage,target,saved))
    for stage,target,saved in staged:
        target.parent.mkdir(exist_ok=True,parents=True)
        require(not os.path.lexists(target) and target.resolve()==target,'export target occupied')
        stage.rename(target)
        saved.pop('_counter_ranges')
    evidence['checkpoint']=dict(rows[-1]['checkpoint'])


def retain_endpoint(root,temp,evidence):
    retain_span(root,temp,evidence,9)


def run(root, ev, host, p, record):
    if p.get('evaluation_only'):
        points=save_points(p)
        require(p.get('experiment')in control.variants.EXPORT and
                ((p['target_step']==9 and p['save_endpoint_only'])or
                 (p['experiment']in control.variants.SPAN and control.variants.valid_end(p['source_step'],p['target_step'])))
                and not p.get('transient_checkpoint'),'unexpected endpoint policy')
        with tempfile.TemporaryDirectory(prefix='.profile-',dir=root)as scratch:
            try:
                return execute(root,ev,host,p,record,Path(scratch))
            except BaseException:
                # Preserve unverified state for diagnosis if the child completed
                # its save but failed before the frozen endpoint was published.
                for step in sorted(points):
                    unfinished=Path(scratch)/f'global_step_{step}'
                    if unfinished.is_dir() and not unfinished.is_symlink() and not directory(root,step).exists():
                        target=root/f'unverified_step{step}'
                        require(not os.path.lexists(target),'quarantine already occupied')
                        unfinished.rename(target)
                raise
    if p.get('transient_checkpoint'):
        require(p.get('experiment') in control.PROFILE and p['target_step']==8,'unexpected transient output')
        with tempfile.TemporaryDirectory(prefix='.profile-',dir=root)as scratch:
            return execute(root,ev,host,p,record,Path(scratch))
    return execute(root,ev,host,p,record)


def execute(root,ev,host,p,record,temp=None):
    mode = p.get('experiment',MODE)
    extra=['--source',p['source_label'],'--step',str(p['target_step'])]
    if 'training_seed' in p:
        extra.extend(['--training-seed',str(p['training_seed'])])
    spec, job_id = t.verify_lease(root,ev,host,mode=mode,runner=FILE,extra=extra)
    deadline = time.monotonic()+spec['job']['timeout_seconds']-1080
    work = root/'train1'
    work.mkdir()
    t.prepare(work,ev)
    receipt = dict(p, complete=False, state='running', mode=mode, job_id=job_id, git_commit=spec['git_commit'],
                   rlinf_git_commit=ev.COMMIT, started_ns=time.time_ns(), phase='admission')
    output = root/'official_results.json'
    if mode in control.variants.GIPO:
        from weaver_run.reference_site.rlinf_compact import gipo
        receipt['policy_objective']=gipo.spec(control.variants.GIPO[mode])
    if (mode in control.PROBES or mode in control.variants.FIXED_PROBES
            or mode in (control.variants.CALIBRATE,*control.variants.REPLAYS)):
        receipt.update(diagnostic_only=True,comparable_training_time=False)
    if mode in control.variants.SHARE:
        receipt['requested_caps']=dict(zip(('actor','infer'),control.variants.SHARE[mode]))
        if mode in control.variants.TRACES:
            receipt.update(profiled_rank=0,comparable_training_time=False)
        if mode in control.variants.PACED:
            receipt.update(dynamic_infer_sms=[24,48,78],progress_control='D8_profile_A8_D9_frontier')
        if mode in control.variants.SPAN_DYNAMIC:
            receipt.update(dynamic_infer_sms=[24,48,78],progress_control='per_window')
            receipt['actor_feedback']=dict(apply=True,sm=56,cache_policy='overlap_transition_pressure',
                budget=mode==control.variants.SPAN_BUDGET)
            if mode in control.variants.ADAPTIVE_SPANS:
                from weaver_run.reference_site.rlinf_compact.freshness import RULE
                receipt['actor_feedback']['admission_rule']=RULE
            if mode==control.variants.SPAN_REFRESH3:
                receipt['actor_feedback']['fresh_data_steps']=[s for s in (8,11) if s<=p['target_step']]
        if mode in control.variants.SPAN_OBSERVED:
            receipt['observed_update_indices']=[0,3]
        if mode==control.variants.FIXED56:
            receipt['actor_feedback']=dict(apply=True,sm=56,policy='fixed56_until_local_D9_end')
        if mode in control.variants.ACTOR_FEEDBACK:
            receipt['actor_feedback']=dict(apply=mode in control.variants.ACTIVE_FEEDBACK,sm=56)
            if mode==control.variants.PAIR_SKEW:
                receipt['actor_feedback']['coordination']='two_peers_two_micros'
            if mode in control.variants.PRESSURE_MODES:
                receipt['actor_feedback']['cache_policy']='A8_transition_pressure'
    try:
        host.write_result(output,receipt)
        status = preflight(work,ev,host,p,record)
        require(status == spec['admission'], 'source, release or training environment changed')
        receipt.update(release=status['release'], recipe=status['recipe'], phase='binding',
                       parent_checkpoint=status.get('parent_checkpoint'))
        prefix,env = t.namespace(work,True,ev,host)
        if mode==control.variants.STRICT:
            # Set once before CUDA initialization, identical for all A/B passes.
            env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
            receipt['replay_cublas_workspace']=env['CUBLAS_WORKSPACE_CONFIG']
        prefix=profile_mount(prefix,work,temp)
        if 'experiment' in p:
            receipt['overlay'] = status['overlay']
            prefix = control.mount(prefix,work,ev.SOURCE,mode)
        inventory = subprocess.check_output([*prefix,'-c',
            'import subprocess;print(subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid",'
            '"--format=csv,noheader"],text=True).strip())'], env=env, timeout=60, text=True)
        host.check_card_order(inventory)
        host.write_result(root/'gpu_binding.json',dict(devices=inventory.splitlines()))
        argv = [str(ev.SOURCE/'examples/embodiment/train_embodied_agent.py'),'--config-name',t.PRESET,
                *arguments(work,ev.model_dir(t.SFT),p)]
        host.write_result(work/'invocation.json',dict(argv=argv,pythonpath=env['PYTHONPATH'],commit=ev.COMMIT))
        receipt.update(phase='training',train_started_ns=time.time_ns())
        host.write_result(output,receipt)
        with (work/'driver.log').open('xb') as log:
            if mode==control.MPS100 or mode in control.variants.MPS:
                from weaver_run.reference_site.rlinf_compact import static_probe
                receipt['static_mps']=static_probe.run(work,prefix,argv,env,log=log,mode=mode,
                                                       timeout=max(1,deadline-time.monotonic()))
            else:
                subprocess.run([*prefix,*argv],env=env,check=True,stdout=log,stderr=subprocess.STDOUT,
                               timeout=max(1,deadline-time.monotonic()))
        receipt.update(phase='evidence',train_finished_ns=time.time_ns())
        host.write_result(output,receipt)
        evidence = cpu_read(work,ev,host,p,finished=True,temp=temp)
        require(evidence['recipe'] == status['recipe'], 'training configuration changed')
        if p.get('evaluation_only'):
            retain_span(root,temp,evidence,p['target_step'],origin=p['source_step'])
        receipt.update(evidence)
        if 'experiment' in p:
            receipt['execution'] = control.verify_training(work,mode,receipt['per_step'])
        if mode in control.SEEDED:
            from weaver_run.reference_site.rlinf_compact import matched
            receipt['matched'] = matched.evidence(work,receipt['per_step'],p['training_seed'],control.SEEDED[mode],mode,
                                                  p['source_step'] if mode in control.FOLLOW else None)
            if mode in control.variants.SERIES:
                receipt['milestones']=series_points(receipt)
        if record:
            parent = status['parent_checkpoint'] if record['needs_recheck'] else record['report']['checkpoint']
            require(parent['sha256'] != receipt['checkpoint']['sha256'], 'identical serialized checkpoint')
            receipt['resume_message_seen'] = 'Resuming training from checkpoint directory' in (
                work/'driver.log').read_text(errors='replace')
        elif mode in control.variants.SFT_PAIR:
            receipt['resume_message_seen']='Resuming training from checkpoint directory' in (
                work/'driver.log').read_text(errors='replace')
            require(not receipt['resume_message_seen'],'unexpected resume in public SFT control')
        receipt.update(complete=True,state='completed',phase='done')
    except BaseException as exc:
        receipt.update(state='failed',error=str(exc)[:500])
        raise
    finally:
        receipt['finished_ns'] = time.time_ns()
        host.write_result(output,receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode',required=True,choices=(MODE,*control.MODES))
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--step',required=True,type=int)
    parser.add_argument('--training-seed',type=int)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    sys.path.insert(0,str(t.REPO))
    from weaver_run.reference_site import rlinf_official_eval as ev, rlinf_task0_run as host
    root = args.output.resolve()
    require(root == args.output and root.parent == ev.HOME/'experiments' and root.name != args.source
            and host.RLINF_COMMIT == ev.COMMIT, 'expected a separate original-site output')
    record = None if args.source == COLD else source_record(ev,args.source,allow_evidence_retry=True,
                                                            follow=args.mode in control.FOLLOW)
    p = plan(args.source,args.step,record,mode=args.mode,training_seed=args.training_seed)
    if args.check_only:
        with tempfile.TemporaryDirectory(dir=root.parent,prefix='.resume-check-') as scratch:
            t.prepare(Path(scratch),ev)
            result = preflight(Path(scratch),ev,host,p,record)
    else:
        result = run(root,ev,host,p,record)
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
