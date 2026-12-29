"""Read-only overlays for paired Spatial experiments. No hooks in frozen evaluation.

One source, one rollout worker and one actor per physical card; keep the
actor's local sample ownership independent of who finished simulation first.
Only used for the pinned four-way, single-stage, full-horizon GRPO recipe.
"""
from functools import partial,wraps
import hashlib
import json
from pathlib import Path
from .variants import (BALANCE, CALIBRATE, FIXED_PROBES, FULL_SINGLETON, GIPO, GUARDED, INTERLEAVE,
                       LAG, LIVE, MPS, PACED, REPLAYS, SERIES, SHARE, STRICT, WINDOWS, RESTORE_MODES,
                       SPAN_OBSERVED, protocol, sharding)


HERE=Path(__file__).resolve().parent
FILES={
    'actor': ('rlinf/workers/actor/embodied_fsdp_actor_worker.py','EmbodiedFSDPActor',
              '43fe0fe9283879e046302925bfcb562fb178e4ecf3e7654d448fac60de1af53e'),
    'source': ('rlinf/data/schema/embodied_trajectory.py','RolloutOutput',
               '96b8758a4d46d6757f3b1bd5935cffc5608df83f3026cc67bf2450abbbe4922b'),
    'reset': ('rlinf/envs/sim/libero/venv.py','ReconfigureSubprocEnv',
              'cd8f648bcb276d7bdeabf1a37d409112c24c394a12a0a2be0f3b935f8620b11e'),
    'env': ('rlinf/envs/sim/libero/libero_env.py','LiberoEnv',
            '08f6c48fd930ef2d123b69ade0a8e19fb47c308b31cf3552c0200240522bc7f4'),
    'worker': ('rlinf/workers/rollout/hf/huggingface_worker.py','MultiStepRolloutWorker',
               'd33a2bdb46ea383335fd5127fcf3c730b7135933700d24b49a7b641bf50dbc47'),
}


def targets(mode):
    if mode not in INTERLEAVE:return FILES
    from .interleave import ENV_WORKER
    return dict(FILES,coordinator=ENV_WORKER)


def check(ok,why):
    if not ok:raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_once(s,before,after):
    check(s.count(before)==1,'source routing anchor missing or ambiguous')
    return s.replace(before,after)


def route(key,s):
    if key=='source':
        s=replace_once(s,'yield DEFAULT_KEY, shard','yield f"matched_actor_{env_rank}", shard')
        s=replace_once(s,'return None if self.mode is TrajectoryMode.PIPELINE else "least_loaded"',
                      'return None  # actors consume explicitly keyed shards')
        s=replace_once(s,'return None if mode is TrajectoryMode.PIPELINE else "least_loaded"',
                      'return None  # actors consume explicitly keyed shards')
    elif key=='actor':
        s=replace_once(s,'trajectory: Trajectory = await input_channel.get(async_op=True).async_wait()',
                      'trajectory: Trajectory = await input_channel.get(key=f"matched_actor_{self._rank}", async_op=True).async_wait()')
    return s


def prepare(work,source,mode,seed,hashes,variant,schedule,start=None):
    from . import seeded_rollout,terminal,interference
    from .variants import REDIRECT
    check(sha((source/seeded_rollout.MODEL).read_bytes())==seeded_rollout.MODEL_SHA,'policy source changed')
    check(type(seed) is int and 0<seed<=1_000_000,'matched training seed')
    destination=work/'compact'
    destination.mkdir()
    module_hashes={name:sha((HERE/name).read_bytes()) for name in (
        '__init__.py','compact.py','runtime.py','matched.py','group_trace.py','rollout_schedule.py','seeded_rollout.py',
        'variants.py')}
    if start is not None:
        module_hashes['resume_stream.py']=sha((HERE/'resume_stream.py').read_bytes())
    if terminal.applies(mode):
        module_hashes['terminal.py']=sha((HERE/'terminal.py').read_bytes())
    overlay={}
    original={**hashes,seeded_rollout.MODEL:seeded_rollout.MODEL_SHA}
    if mode in GIPO:
        from . import gipo
        check(mode not in SPAN_OBSERVED and mode not in FIXED_PROBES,'incompatible loss overlays')
        payload=gipo.patch((source/gipo.LOSS).read_bytes(),GIPO[mode])
        with (destination/'gipo_loss.py').open('xb') as f:f.write(payload)
        module_hashes['gipo.py']=sha((HERE/'gipo.py').read_bytes())
        overlay[gipo.LOSS]=sha(payload)
    if mode in SPAN_OBSERVED or mode in FIXED_PROBES:
        from . import row_measure
        payload=row_measure.patch((source/row_measure.LOSS).read_bytes())
        with (destination/'rows_loss.py').open('xb')as f:f.write(payload)
        module_hashes['row_measure.py']=sha((HERE/'row_measure.py').read_bytes())
        overlay[row_measure.LOSS]=sha(payload)
    if mode in LIVE:
        from . import live
        patch=live.patch
        if mode in GUARDED:
            from . import sampler_guard
            module_hashes['sampler_guard.py']=sha((HERE/'sampler_guard.py').read_bytes())
            patch=sampler_guard.patch
        if mode in WINDOWS:
            from . import oft_window
            module_hashes['oft_window.py']=sha((HERE/'oft_window.py').read_bytes())
            patch=partial(oft_window.patch,singleton=mode==FULL_SINGLETON)
            if mode in RESTORE_MODES:
                from . import sdpa_shape
                module_hashes['sdpa_shape.py']=sha((HERE/'sdpa_shape.py').read_bytes())
                adapted=sdpa_shape.patch(oft_window.HF.read_bytes())
                with (destination/'llama_sdpa.py').open('xb')as f:f.write(adapted)
                original[str(oft_window.HF)]=oft_window.SHA
                overlay[str(oft_window.HF)]=sha(adapted)
        payload=patch((source/seeded_rollout.MODEL).read_bytes())
        if mode in FIXED_PROBES:
            from . import probe_rollout
            payload=probe_rollout.patch(payload)
            from . import fixed_probe
            payload=fixed_probe.patch(payload)
            for name in ('fixed_probe.py','probe_rollout.py','probe_metrics.py','align.py'):
                module_hashes[name]=sha((HERE/name).read_bytes())
        with (destination/'live_model.py').open('xb') as f:f.write(payload)
        overlay[seeded_rollout.MODEL]=sha(payload)
        module_hashes['live.py']=sha((HERE/'live.py').read_bytes())
    if mode in BALANCE:
        module_hashes['balance.py']=sha((HERE/'balance.py').read_bytes())
    if mode==CALIBRATE:
        for name in ('align.py','migration.py'):
            module_hashes[name]=sha((HERE/name).read_bytes())
    if mode in REPLAYS:
        for name in ('align.py','repeat.py'):
            module_hashes[name]=sha((HERE/name).read_bytes())
    if mode in MPS:
        for name in ('static_probe.py','joint_mps.py','interference.py'):
            module_hashes[name]=sha((HERE/name).read_bytes())
    if mode in SHARE:
        from . import coexist
        payload=coexist.prepare(source,mode)
        with (destination/'cluster.py').open('xb')as f:f.write(payload)
        module_hashes['coexist.py']=sha((HERE/'coexist.py').read_bytes())
        from .variants import ACTOR_LANES,FORECAST,SPAN_DYNAMIC,ADAPTIVE_SPANS
        if mode in ADAPTIVE_SPANS:
            module_hashes['freshness.py']=sha((HERE/'freshness.py').read_bytes())
        if mode in SPAN_DYNAMIC:
            for file in ('horizon.py','pace.py','slack.py'):
                module_hashes[file]=sha((HERE/file).read_bytes())
        if mode in PACED or mode in ACTOR_LANES:module_hashes['pace.py']=sha((HERE/'pace.py').read_bytes())
        if mode in FORECAST:module_hashes['slack.py']=sha((HERE/'slack.py').read_bytes())
        if mode in ACTOR_LANES or mode in SPAN_DYNAMIC:
            from . import actor_lane
            module_hashes['actor_lane.py']=sha((HERE/'actor_lane.py').read_bytes())
            check(sha((source/actor_lane.MANAGER).read_bytes())==actor_lane.PIN,'unknown no_sync control')
            original[actor_lane.MANAGER]=actor_lane.PIN
        original.update(coexist.PIN)
        overlay[coexist.CLUSTER]=sha(payload)
    if mode in LAG:
        check(variant=='compact' and schedule=='fixed4'and start is None,'unsupported overlap geometry')
        src=source/interference.RUNNER
        check(sha(src.read_bytes())==interference.SHA,'unverified runner')
        hook=(f'\n\nimport sys as _weaver_sys\n_weaver_sys.path.insert(0,{str(HERE.parent)!r})\n'
              'try:\n    from rlinf_compact.lag_runner import install as _weaver_lag\n'
              'finally:\n    _weaver_sys.path.pop(0)\n'
              f'_weaver_lag(EmbodiedRunner,{protocol(mode)!r},series={mode in SERIES!r})\n')
        payload=src.read_bytes()+hook.encode()
        compile(payload,interference.RUNNER,'exec')
        with (destination/'lag_runner.py').open('xb')as f:f.write(payload)
        original[interference.RUNNER]=interference.SHA
        overlay[interference.RUNNER]=sha(payload)
        for name in ('lag_runner.py','lag_trace.py'):
            module_hashes[name]=sha((HERE/name).read_bytes())
    if mode in interference.PROBES:
        check(variant=='compact' and schedule=='fixed4' and start is None,'invalid probe geometry')
        original[interference.RUNNER]=interference.SHA
        overlay[interference.RUNNER]=interference.prepare(destination,source)
        for name in ('interference.py','interference_actor.py','interference_infer.py','align.py'):
            module_hashes[name]=sha((HERE/name).read_bytes())
        if mode==interference.MPS100:module_hashes['static_probe.py']=sha((HERE/'static_probe.py').read_bytes())
    if mode in INTERLEAVE:
        module_hashes['interleave.py']=sha((HERE/'interleave.py').read_bytes())
    for key,(rel,cls,digest) in targets(mode).items():
        raw=(source/rel).read_bytes()
        check(sha(raw)==digest,'unverified upstream '+rel)
        if mode in REDIRECT and key=='reset':
            from . import render_route
            module_hashes['render_route.py']=sha((HERE/'render_route.py').read_bytes())
            raw=render_route.patch(raw,32 if mode in INTERLEAVE else 16)
        original[rel]=digest
        hook=(f'\n\nimport sys as _weaver_sys\n_weaver_sys.path.insert(0,{str(HERE.parent)!r})\n'
              'try:\n    from rlinf_compact.matched import activate as _weaver_matched\n'
              'finally:\n    _weaver_sys.path.pop(0)\n'
              f'_weaver_matched({key!r},{cls},{mode!r},{seed!r},{variant!r},{schedule!r},{start!r})\n')
        payload=(route(key,raw.decode('utf-8'))+hook).encode()
        compile(payload,rel,'exec')
        overlay[rel]=sha(payload)
        with (destination/f'{key}.py').open('xb') as f:f.write(payload)
    return dict(variant=variant,sharding=sharding(mode),upstream=original,extension=module_hashes,
                patches=overlay,training_seed=seed,reset_policy=schedule,routing='env_rank_to_same_actor_rank')


def mount(prefix,work,source,mode=None):
    from . import interference,seeded_rollout
    args=[]
    if mode in GIPO:
        from . import gipo
        patch=work/'compact'/'gipo_loss.py'
        target=source/gipo.LOSS
        check(patch.is_file() and patch.resolve()==patch and target.resolve()==target
              and patch.read_bytes()==gipo.patch(target.read_bytes(),GIPO[mode]),'invalid GIPO loss mount')
        args.extend(['--ro-bind',str(patch),str(target)])
    if mode in SPAN_OBSERVED or mode in FIXED_PROBES:
        from . import row_measure
        patch=work/'compact'/'rows_loss.py'
        target=source/row_measure.LOSS
        check(patch.is_file() and patch.resolve()==patch and target.resolve()==target
              and patch.read_bytes()==row_measure.patch(target.read_bytes()),'invalid row audit mount')
        args.extend(['--ro-bind',str(patch),str(target)])
    if mode in RESTORE_MODES:
        from .oft_window import HF,SHA
        patch=work/'compact'/'llama_sdpa.py'
        check(patch.resolve(strict=True)==patch and patch.is_file()and HF.resolve(strict=True)==HF and
              sha(HF.read_bytes())==SHA,'changed or redirected attention source')
        args.extend(['--ro-bind',str(patch),str(HF)])
    if mode in SHARE:
        from .coexist import CLUSTER
        patch=work/'compact'/'cluster.py'
        target=source/CLUSTER
        check(patch.is_file()and patch.resolve()==patch and target.resolve()==target,'invalid cluster mount')
        args.extend(['--ro-bind',str(patch),str(target)])
    if mode in LIVE:
        patch=work/'compact'/'live_model.py'
        target=source/seeded_rollout.MODEL
        check(patch.is_file()and patch.resolve()==patch and target.resolve()==target,'invalid model mount')
        if mode in FIXED_PROBES:
            from . import live,probe_rollout,fixed_probe
            check(patch.read_bytes()==fixed_probe.patch(probe_rollout.patch(live.patch(target.read_bytes()))),
                  'invalid fixed-input model mount')
        args.extend(['--ro-bind',str(patch),str(target)])
    if mode in interference.PROBES or mode in LAG:
        patch=work/'compact'/('lag_runner.py' if mode in LAG else 'interference_runner.py')
        target=source/interference.RUNNER
        check(patch.is_file()and patch.resolve()==patch and target.resolve()==target,'invalid runner mount')
        args.extend(['--ro-bind',str(patch),str(target)])
    for key,(rel,_,_) in targets(mode).items():
        target=source/rel
        overlay=work/'compact'/f'{key}.py'
        check(overlay.is_file() and overlay.resolve()==overlay and target.resolve()==target,'unexpected overlay path')
        args.extend(['--ro-bind',str(overlay),str(target)])
    return [*prefix[:-2],*args,*prefix[-2:]]


def activate(key,cls,mode,seed,variant,schedule,start=None):
    from .variants import origin, SFT_PAIR, SFT_DRAW_OFFSET
    from . import interference
    check(not hasattr(cls,'_weaver_match'),'matched plugin already active')
    if key=='actor':
        from . import runtime,group_trace
        group_trace.install_actor(cls)
        runtime.activate(cls,variant,sharding(mode),balance_rows=mode in BALANCE,
                         probe_balance=mode==CALIBRATE,probe_repeat=mode in REPLAYS,
                         strict_update=mode==STRICT)
        original=cls._order_training_batch

        @wraps(original)
        def seeded_order(self):
            import torch
            # The DCP contains actor RNG. Re-key the actor after restore on BOTH arms.
            if start is None and self._training_round==0:
                torch.manual_seed(seed+self._rank)
            return original(self)
        cls._order_training_batch=seeded_order
        if mode in interference.PROBES:
            from . import interference_actor
            interference_actor.install(cls)
    elif key=='worker':
        from . import seeded_rollout,terminal
        if mode in SFT_PAIR:
            seeded_rollout.install(cls,seed,draw_step_offset=SFT_DRAW_OFFSET)
        else:
            seeded_rollout.install(cls,seed)
        cls._weaver_live=mode in LIVE
        if mode in FIXED_PROBES:
            cls._weaver_probe_rollout=True
        if terminal.applies(mode):
            terminal.install(cls,seed)
        if mode in interference.PROBES:
            from . import interference_infer
            interference_infer.install(cls)
    elif key=='reset':
        from . import rollout_schedule
        rollout_schedule.install(cls,mode=schedule,seed_base=seed)
    elif key=='env':
        from . import group_trace
        if start is not None:
            from . import resume_stream
            resume_stream.install(cls,seed,start)
        group_trace.install_env(cls)
    else:
        check(key=='source'or (key=='coordinator'and mode in INTERLEAVE),'unknown module')
    if mode in LAG and key in ('actor','worker'):
        from . import lag_trace,lag_runner
        if key=='actor':
            lag_trace.install_actor(cls,protocol(mode),observe_rows=mode in SPAN_OBSERVED,
                                    gipo_sigma=GIPO.get(mode))
            if mode in FIXED_PROBES:
                from . import fixed_probe
                fixed_probe.install(cls,mode)
        else:lag_trace.install_worker(cls,protocol(mode))
        lag_runner.install_worker(cls,key,protocol(mode),series=mode in SERIES)
        if mode in MPS:
            from .joint_mps import observe
            from .variants import SPAN_REFRESH3,ADAPTIVE_SPANS
            observe(cls,key,series=mode in SERIES,refresh=mode==SPAN_REFRESH3,adaptive=mode in ADAPTIVE_SPANS)
        if mode in SHARE:
            from . import coexist
            coexist.install(cls,key,mode)
            if mode in GUARDED and key=='worker':
                from . import sampler_guard
                sampler_guard.install(cls,mode)
        if mode in WINDOWS:
            from . import oft_window
            oft_window.install(cls,key)
    if mode in INTERLEAVE and key in ('worker','source','coordinator'):
        from . import interleave
        interleave.install(key,cls,series=mode in SERIES,origin=origin(protocol(mode)))
    cls._weaver_match=(mode,seed)


def evidence(work,steps,seed,schedule,mode=None,start=None):
    from . import group_trace,rollout_schedule,seeded_rollout,terminal,interference
    from .variants import REDIRECT, SFT_PAIR, SFT_DRAW_OFFSET, origin
    result={}
    draw_offset=SFT_DRAW_OFFSET if mode in SFT_PAIR else 0
    for name,fn,args in [('groups',group_trace.evidence,()),('reset',rollout_schedule.evidence,(schedule,seed)),
                         ('draws',seeded_rollout.evidence,(seed,draw_offset))]:
        try:
            record=fn(work,steps,*args)
            json.dumps(record,allow_nan=False)
            result[name]=record
        except Exception as exc:
            # Keep a valid model and optimizer receipt for postmortem. Never
            # count a run with incomplete diagnostics as a verified pair.
            result[name]=dict(valid=False,error=str(exc)[:500])
    result['diagnostics_ok']=bool(result['groups'].get('valid') and result['draws'].get('diagnostics_ok')
                                  and result['reset'].get('valid'))
    if start is not None:
        try:
            from . import resume_stream
            result['stream']=resume_stream.evidence(work,steps,seed,start)
            result['diagnostics_ok'] &= bool(result['stream']['valid'])
        except Exception as exc:
            result['stream']=dict(valid=False,error=str(exc)[:500])
            result['diagnostics_ok']=False
    if terminal.applies(mode):
        try:
            result['terminal']=terminal.evidence(work,steps)
        except Exception as exc:
            result['terminal']=dict(valid=False,error=str(exc)[:500])
            result['diagnostics_ok']=False
    if mode in REDIRECT:
        from . import render_route
        result['renderer']=render_route.evidence(work,32 if mode in INTERLEAVE else 16)
    if mode in LAG:
        from . import lag_runner,lag_trace
        end=steps[-1]['step'] if mode in SERIES else None
        result['lag_runner']=lag_runner.evidence(work,protocol(mode),series_end=end,seed=seed)
        result['lag_trace']=lag_trace.evidence(work,steps,protocol(mode),balanced=mode in BALANCE,series_end=end)
        result['diagnostics_ok'] &= bool(result['lag_runner']['valid']and result['lag_trace']['valid'])
        if mode in GIPO:
            from . import gipo
            result['gipo']=gipo.evidence(work,result['lag_trace'],GIPO[mode])
            result['diagnostics_ok'] &= result['gipo']['valid']
        if mode in FIXED_PROBES:
            try:
                from . import fixed_probe
                record=fixed_probe.evidence(work,steps,mode)
                json.dumps(record,allow_nan=False)
                check(type(record['valid']) is bool,'invalid fixed probe verdict')
                result['fixed_probe']=record
            except Exception as exc:
                result['fixed_probe']=dict(valid=False,error=str(exc)[:500])
            result['diagnostics_ok'] &= result['fixed_probe']['valid']
        if mode in SPAN_OBSERVED:
            from . import row_measure
            result['row_measure']=row_measure.evidence(work,result['lag_trace'])
        if mode in SHARE:
            try:
                from . import coexist
                result['timeline']=coexist.evidence(work,mode)
                if mode in GUARDED:
                    from . import sampler_guard
                    result['sampler_guard']=sampler_guard.evidence(work,mode)
            except Exception as exc:
                result['timeline']=dict(valid=False,error=str(exc)[:500])
                result['diagnostics_ok']=False
        if mode in LIVE:
            try:
                from . import live
                result['live']=live.evidence(work,steps)
                if mode in INTERLEAVE:
                    from . import interleave
                    result['interleave']=interleave.evidence(work,end=steps[-1]['step'],origin=origin(protocol(mode)))
                if mode in WINDOWS:
                    from . import oft_window
                    result['oft_window']=oft_window.evidence(work,result,restored=mode in RESTORE_MODES,
                                                              singleton=mode==FULL_SINGLETON)
            except Exception as exc:
                result['live']=dict(valid=False,error=str(exc)[:500])
                result['diagnostics_ok']=False
    if mode in interference.PROBES:
        result['interference']=interference.evidence(work)
        check(result['diagnostics_ok'],'missing group, reset or rollout evidence for diagnostic')
    return result
