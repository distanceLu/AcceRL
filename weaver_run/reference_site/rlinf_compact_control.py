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
LAG = tuple('spatial10-seed-'+k for k in ('fresh4','delay4','prefetch4'))
SEEDED.update({m:'fixed4' for m in LAG})
SEEDED.update(FOLLOW)
SEEDED.update(PROFILE)
MODES = {
    **{k: ('dense' if k.endswith('dense') else 'compact','full_shard') for k in SEEDED},
    SERIES: ('compact','full_shard'),
    'spatial10-align': ('align', 'full_shard'),
    'spatial10-groups': ('group', 'full_shard'),
    'spatial10-compact': ('compact', 'full_shard'),
    'spatial10-dense-shardgrad': ('dense', 'shard_grad_op'),
    'spatial10-compact-shardgrad': ('compact', 'shard_grad_op'),
}
ACTOR = 'rlinf/workers/actor/embodied_fsdp_actor_worker.py'
ACTOR_SHA = '43fe0fe9283879e046302925bfcb562fb178e4ecf3e7654d448fac60de1af53e'
FILES = Path(__file__).resolve().parent/'rlinf_compact'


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
    if mode in LAG:return n==2
    if mode in PROFILE:return n==1
    if mode in FOLLOW:return n==2
    if mode in SEEDED:
        return 1 <= n <= 2
    return 2 <= n <= 4 if mode == SERIES else n == 1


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
    for rank,path in enumerate(paths):
        require(path.resolve() == path, 'redirected receipt')
        events = [json.loads(line) for line in path.read_bytes().splitlines()]
        require(all(e['rank'] == rank and e['experiment_variant'] == variant
                    and e['sharding'] == strategy for e in events), 'wrong actor identity')
        probes = [e for e in events if e['event'] in ('alignment','alignment_actual')]
        if variant == 'align':
            require([e['event'] for e in probes] == ['alignment','alignment_actual'] and
                    all(e['passed'] is True for e in probes), 'alignment unconfirmed')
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
    if variant == 'dense':
        require(counts['original_rows'] == counts['physical_rows'], 'dense control lost rows')
    return dict(**counts, micro_batches_per_rank=widths[0], variant=variant, sharding=strategy,
                diagnostic=variant=='align', metric_buckets='physical_micro_batches',
                **({'cycles':cycles} if mode==SERIES or mode in SEEDED else {}),
                rank_log_sha256=[digest(p.read_bytes()) for p in paths])
