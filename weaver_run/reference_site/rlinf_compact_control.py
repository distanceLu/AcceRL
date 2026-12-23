"""Queue-side manifest, isolated actor overlay and evidence checks for Spatial GRPO.

All experimental modes are explicit. Only the private process tree sees an
additional read-only bind for the upstream actor. No upstream files are edited.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

SERIES = 'spatial10-compact-series'
SEEDED = {
    'spatial10-seed-dense': 'observe',
    'spatial10-seed-compact': 'observe',
    'spatial10-seed-window2': 'fixed2',
    'spatial10-seed-window4': 'fixed4',
    'spatial10-seed-adaptive': 'adaptive',
    'spatial10-seed-terminal': 'observe',
    'spatial10-seed-terminal2': 'fixed2',
    'spatial10-seed-terminal4': 'fixed4',
    'spatial10-seed-terminal4-dense': 'fixed4',
    'spatial10-seed-terminaladaptive': 'adaptive',
}
FOLLOW = {'spatial10-follow-'+k:SEEDED['spatial10-seed-'+k]
          for k in ('compact','dense','terminal4','terminal4-dense')}
PROFILE = {k.replace('-seed-','-profile-'):p for k,p in SEEDED.items() if not k.endswith(('dense','compact'))}
INTERFERENCE = 'spatial10-profile-interference'
MPS100 = 'spatial10-profile-interference-mps100'
PROBES = (INTERFERENCE,MPS100)
PROFILE.update({m:'fixed4' for m in PROBES})
# This file also loads by path inside the isolated upstream CPU validator.
FILES = Path(__file__).resolve().parent/'rlinf_compact'
_spec = importlib.util.spec_from_file_location('spatial_variants',FILES/'variants.py')
variants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(variants)
LAG = variants.LAG
PROFILE[variants.CALIBRATE]='fixed4'
PROFILE.update({k:'fixed4'for k in variants.REPLAYS})
SEEDED.update({m:'fixed4' for m in LAG})
SEEDED.update(FOLLOW)
SEEDED.update(PROFILE)
MODES = {
    **{k: ('dense' if k.endswith('dense') else 'compact',variants.sharding(k)) for k in SEEDED},
    SERIES: ('compact','full_shard'),
    'spatial10-align': ('align', 'full_shard'),
    'spatial10-groups': ('group', 'full_shard'),
    'spatial10-compact': ('compact', 'full_shard'),
    'spatial10-dense-shardgrad': ('dense', 'shard_grad_op'),
    'spatial10-compact-shardgrad': ('compact', 'shard_grad_op'),
}
ACTOR = 'rlinf/workers/actor/embodied_fsdp_actor_worker.py'
ACTOR_SHA = '43fe0fe9283879e046302925bfcb562fb178e4ecf3e7654d448fac60de1af53e'


def require(cond, why):
    if not cond:
        raise ValueError(why)


def can_follow(source):
    """A saved paired endpoint must have an exact continuation mode."""
    return source in FOLLOW or source in {m.replace('-follow-','-seed-') for m in FOLLOW}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(work, source, mode, seed=None, start=None):
    variant, strategy = MODES[mode]
    spec = importlib.util.spec_from_file_location('weaver_compact_check', FILES/'compact.py')
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    hashes = core.preflight(source)
    if mode in SEEDED:
        from weaver_run.reference_site.rlinf_compact import matched
        return matched.prepare(work,source,mode,seed,hashes,MODES[mode][0],SEEDED[mode],
                               start if mode in FOLLOW else None)
    payload = (source/ACTOR).read_bytes()
    require(digest(payload) == ACTOR_SHA, 'unverified upstream actor')
    modules = {name: digest((FILES/name).read_bytes())
               for name in ('__init__.py','compact.py','align.py','runtime.py')}
    # The text is constant across CPU admission, private worker and evaluation.
    # Only fixed strings from the immutable runtime and MODES are interpolated.
    hook = (f'\n\nimport sys as _weaver_sys\n_weaver_sys.path.insert(0,{str(FILES.parent)!r})\n'
            'try:\n    from rlinf_compact.runtime import activate as _weaver_activate\n'
            'finally:\n    _weaver_sys.path.pop(0)\n'
            f'_weaver_activate(EmbodiedFSDPActor,{variant!r},{strategy!r})\n')
    merged = payload + hook.encode()
    compile(merged, ACTOR, 'exec')
    out = work/'compact'
    out.mkdir()
    with (out/'actor.py').open('xb') as f:
        f.write(merged)
    return dict(variant=variant, sharding=strategy, upstream=hashes, extension=modules,
                overlay_sha256=digest(merged), actor_sha256=ACTOR_SHA)


def mount(prefix, work, source, mode=None):
    require(prefix[0] == 'bwrap' and prefix[-1] == '-Bu', 'unexpected namespace command')
    if mode in SEEDED:
        from weaver_run.reference_site.rlinf_compact import matched
        return matched.mount(prefix,work,source,mode)
    overlay = work/'compact/actor.py'
    upstream = source/ACTOR
    require(overlay.is_file() and overlay.resolve() == overlay and upstream.resolve() == upstream,
            'missing or redirected overlay or actor')
    return [*prefix[:-2], '--ro-bind', str(overlay), str(upstream), *prefix[-2:]]


def verify_training(work, mode, steps):
    actions = [step['metrics']['post_filter_actions'] for step in steps]
    require(valid_cycles(mode,len(actions)), 'unexpected number of training cycles')
    return evidence(work, mode, actions if mode==SERIES or mode in SEEDED else actions[0])


def valid_cycles(mode, n):
    if mode in variants.SERIES:return type(n)is int and n in (2,4,6)
    if mode in LAG:return n==2
    if mode in PROFILE:return n==1
    if mode in FOLLOW:return n==2
    if mode in SEEDED:
        return 1 <= n <= 2
    return 2 <= n <= 4 if mode == SERIES else n == 1


def verify_repeat(events,mode):
    runs=[r for r in events if r['event']=='backward_repeat']
    phases=[r for r in events if r['event']=='repeat_phase']
    if mode not in variants.REPLAYS:
        require(not runs and not phases,'repeat outside disposable diagnostic')
        return
    require(len(runs)==1 and [r['phase']for r in phases]==['a1','a2','b1','b2','a3'],
            'incomplete repeated forward/backward passes')
    r=runs[0]
    require(r['restored']is True and r['optimizer_before']==r['optimizer_after']and
            set(r['optimizer_before'])=={28} and not r['initial_flags'][0] and
            set(r['pairs'])=={'aa','bb','ab','return'},'optimizer or probe state changed')
    valid=r['phases']['a1']['valid_actions']
    strict=mode==variants.STRICT
    width=2
    if strict:
        first=next(v for v in events if v['event']=='batch')
        width=first['micro_batches']
        require(width>2 and first['index']==0 and r['workspace']==':4096:8' and
                r['scope']=='strict_update','strict replay scope')
    for row in phases:
        phase=row['phase']
        item=r['phases'][phase]
        require(item['micro_batches']==width and item['valid_actions']==valid and valid>0 and
                all(row[k]==v for k,v in item.items())and
                item['flags']==([True,not strict]if phase.startswith('b')else r['initial_flags']),
                'invalid prefix geometry or determinism policy')
    for pair in r['pairs'].values():
        require(pair['gradient']['count']==7541237184 and pair['logprobs']['count']==7*valid,
                'not all parameters or active tokens were compared')
        if strict:require(pair['update']['count']==7541237184,'missing shadow update')


def evidence(work, mode, expected_actions):
    """Validate that all four ranks ran every original optimizer partition."""
    variant, strategy = MODES[mode]
    folder = work/'compact'
    paths = [folder/f'rank{i}.jsonl' for i in range(4)]
    require(set(folder.glob('rank*.jsonl')) == set(paths), 'missing rank receipts')
    counts = dict(original_rows=0, physical_rows=0, live_rows=0, valid_actions=0)
    actions = expected_actions if isinstance(expected_actions,list) else [expected_actions]
    require(valid_cycles(mode,len(actions)), 'unexpected experiment length')
    cycles = [dict(counts) for _ in actions]
    widths = []
    transport = [[] for _ in range(4*len(actions))]
    for rank,path in enumerate(paths):
        require(path.resolve() == path, 'redirected receipt')
        events = [json.loads(line) for line in path.read_bytes().splitlines()]
        verify_repeat(events,mode)
        require(all(e['rank'] == rank and e['experiment_variant'] == variant
                    and e['sharding'] == strategy for e in events), 'wrong actor identity')
        probes = [e for e in events if e['event'] in ('alignment','alignment_actual')]
        if variant == 'align' or mode==variants.CALIBRATE:
            require([e['event'] for e in probes] == ['alignment','alignment_actual'] and
                    all(e['passed'] is True for e in probes), 'alignment unconfirmed')
            if mode==variants.CALIBRATE:
                require(probes[0]['comparison']=='local_compact_vs_balanced_compact'
                        and probes[0]['verified_input_rows'] and probes[0]['rank_moved_total']>0
                        and probes[0]['unbalanced']['valid_actions']==probes[0]['balanced']['valid_actions']
                        and probes[0]['ab']['logprobs']['count']==7*probes[0]['balanced']['valid_actions'],
                        'incomplete inter-rank alignment evidence')
        else:
            require(not probes, 'probe included in timing run')
        batches = [e for e in events if e['event'] == 'batch']
        require([e['index'] for e in batches] == list(range(4))*len(cycles), 'wrong optimizer boundaries')
        if mode == SERIES or mode in SEEDED:
            rounds=[e.get('training_round') for e in batches]
            require(type(rounds[0]) is int and rounds[0]>=1 and
                    rounds==[rounds[0]+i//4 for i in range(len(batches))], 'wrong training round')
            if rank == 0:
                first_round = rounds[0]
            require(rounds[0]==first_round,'inconsistent initial training round')
        widths.append([b['micro_batches'] for b in batches])
        for index,b in enumerate(batches):
            require(('exchange' in b)==(mode in variants.BALANCE),'unexpected row transport')
            if 'exchange' in b:
                rec=b['exchange']
                require(rec['target']['rows']==b['live_rows'] and rec['target']['actions']==b['valid_actions']
                        and rec['source']['rows']==b['selected_rows']==b['rank_counts'][rank]
                        and b['pad_rows']==b['physical_rows']-b['live_rows'] and b['exchange_s']>=0,
                        'mismatched transported row counts')
                transport[index].append(b)
            require(b['original_rows']==4096 and 0<=b['live_rows']<=b['physical_rows']<=4096
                    and b['physical_rows']==32*b['micro_batches'] and b['micro_batches']>=1
                    and b['live_rows']<=b['valid_actions']<=8*b['live_rows'],
                    'invalid physical or active layout')
            for k in counts:
                counts[k] += b[k]
                cycles[index//4][k] += b[k]
    require(all(w == widths[0] for w in widths), 'ranks disagree on FSDP synchronization')
    require([c['valid_actions'] for c in cycles]==actions, 'masks disagree with rollout data')
    for i,c in enumerate(cycles):
        c['micro_batches_per_rank']=widths[0][4*i:4*i+4]
        if mode in variants.BALANCE:
            from weaver_run.reference_site.rlinf_compact.balance import verify
            details=[]
            for pack in transport[4*i:4*i+4]:
                sizes=[x['selected_rows']for x in pack]
                require(all(x['rank_counts']==sizes for x in pack),'source rank counts disagree')
                records=[x['exchange']for x in pack]
                moved=verify(records,sizes,pack[0]['physical_rows'])
                details.append(dict(source_rows=sizes,target_rows=[x['live_rows']for x in pack],
                    moved=moved,bytes=moved*records[0]['row_bytes'],seconds=max(x['exchange_s']for x in pack),
                    original_micro_batches=max(1,(max(sizes)+31)//32)))
            c['balance']=details
    if variant == 'dense':
        require(counts['original_rows'] == counts['physical_rows'], 'dense control lost rows')
    return dict(**counts, micro_batches_per_rank=widths[0], variant=variant, sharding=strategy,
                diagnostic=variant=='align' or mode in (variants.CALIBRATE,*variants.REPLAYS),
                metric_buckets='physical_micro_batches',
                **({'cycles':cycles} if mode==SERIES or mode in SEEDED else {}),
                rank_log_sha256=[digest(p.read_bytes()) for p in paths])
