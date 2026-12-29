"""Only admitted combinations. Transport never changes a sample's Adam update."""
FRESH = 'spatial10-seed-fresh4'
DELAY = 'spatial10-seed-delay4'
PREFETCH = 'spatial10-seed-prefetch4'
# Public SFT has no optimizer history. Only the serial controls may
# start at true policy version zero; offset only the draw RNG, never Adam.
SFT_FRESH = 'spatial10-seed-sftfresh4'
SFT_DELAY = 'spatial10-seed-sftdelay4'
SFT_PROTOCOLS = (SFT_FRESH, SFT_DELAY)
SFT_DRAW_OFFSET = 7
# Six-step treatment: admit at most two stale generations after a fresh one.
REFRESH3 = PREFETCH + '-refresh3'
ADAPTIVE = PREFETCH + '-adaptive'
MID_REFRESH_DATA = 11   # D8 is the first fresh step, D11 starts a second three-step block.
# Base runner, use the existing MPS service, limit OFT to live slots, balance Actor.
EXPERIMENTS = {
    PREFETCH+'-mps':              (PREFETCH, True, False, False),
    PREFETCH+'-mps-live':         (PREFETCH, True, True, False),
    PREFETCH+'-mps-live-balance': (PREFETCH, True, True, True),
    PREFETCH+'-mps-balance':      (PREFETCH, True, False, True),
    PREFETCH+'-live':             (PREFETCH, False, True, False),
    PREFETCH+'-live-balance':     (PREFETCH, False, True, True),
    FRESH+'-live':                (FRESH, False, True, False),
    FRESH+'-balance':             (FRESH, False, False, True),
    FRESH+'-live-balance':        (FRESH, False, True, True),
    DELAY+'-live':                (DELAY, False, True, False),
    DELAY+'-live-balance':        (DELAY, False, True, True),
}
# Endpoints intended only for the independent frozen evaluator. These are
# explicit opt-in modes, never the resumable control or historical jobs.
EXPORT = {name+'-export':axes for name,axes in EXPERIMENTS.items() if name!=DELAY+'-live'}
EXPERIMENTS.update(EXPORT)
# Explicit native checkpoint series. All arms share the two work-saving
# operations and the same end-of-action-block observation settings.
SERIES = {name+'-frame-series':axes for name,axes in EXPERIMENTS.items()
          if name.endswith('-live-balance')}
EXPERIMENTS.update(SERIES)
# These are separate two-cycle arms. The first observed cap is the Actor's,
# the second the Rollout worker's. Never modify the server-wide MPS limit.
_BASE = PREFETCH+'-mps-live-balance'
TRACE = _BASE+'-a75i100-trace-export'
PACE = _BASE+'-green-pace-export'
# Fixed full-width clients with the same per-call timeline as the paced
# variants. Leave the older export without timeline instrumentation intact.
STATIC_FULL = _BASE+'-a100i100-export'
SHARE = {
    STATIC_FULL: (100,100),
    TRACE: (75,100),
    _BASE+'-a75i100-export': (75,100),
    _BASE+'-a100i60-export': (100,60),
    # The two clients see the full device as the parent. Actual D9 forwards
    # must switch between full and provisioned streams or fail the audit.
    PACE: (100,100),
}
# Separate, opt-in FSDP1 ablations. Keep all exposed scheduling knobs and
# each corresponding trace protocol unchanged. No implicit strategy switch.
_SG_BASES = (TRACE,PACE,STATIC_FULL,_BASE+'-a75i100-export',_BASE+'-a100i60-export')
RESIDENT = {base.removesuffix('-export')+'-sgo-export':base for base in _SG_BASES}
for _name,_ref in RESIDENT.items():
    SHARE[_name]=SHARE[_ref]
TRACES = {TRACE,*(name for name,base in RESIDENT.items()if base==TRACE)}
PACED = {PACE,*(name for name,base in RESIDENT.items()if base==PACE)}
GUARDED_PACE=_BASE+'-green-slack-export'
SHARE[GUARDED_PACE]=SHARE[PACE]
PACED.add(GUARDED_PACE)
# Same forecaster, physical layout and telemetry. Only the second arm
# issues training micros on the additional provisioned stream.
SHADOW_SGO=_BASE+'-green-slack-sgo-export'
TWO_WAY=_BASE+'-green-turn-sgo-export'
ACTOR_FEEDBACK=(SHADOW_SGO,TWO_WAY)
FORECAST={GUARDED_PACE,*ACTOR_FEEDBACK}
for _mode in ACTOR_FEEDBACK:
    RESIDENT[_mode]=GUARDED_PACE
    SHARE[_mode]=SHARE[PACE]
    PACED.add(_mode)
GUARDED = {_BASE+f'-a100i{cap}-guard-export':(100,cap) for cap in (60,75)}
SHARE.update(GUARDED)
for _name in SHARE:
    EXPORT[_name]=EXPERIMENTS[_name]=EXPERIMENTS[_BASE]
SERIAL_SGO = DELAY+'-live-balance-sgo-export'
RESIDENT[SERIAL_SGO]=DELAY+'-live-balance-export'
EXPORT[SERIAL_SGO]=EXPERIMENTS[SERIAL_SGO]=EXPERIMENTS[RESIDENT[SERIAL_SGO]]
# Standalone work-removal control paired with the serial stale-policy arm.
WINDOW = DELAY+'-live-balance-oft40-export'
EXPORT[WINDOW]=EXPERIMENTS[WINDOW]=EXPERIMENTS[DELAY+'-live-balance']
RESTORE_ATTN=DELAY+'-live-balance-oft40-attn440-export'
WINDOWS={WINDOW,RESTORE_ATTN}
EXPORT[RESTORE_ATTN]=EXPERIMENTS[RESTORE_ATTN]=EXPERIMENTS[WINDOW]
# Two independent physical vectors, one logical route per rank. First
# measure the producer pipeline in isolation under both policy versions.
INTERLEAVE={base+'-live-balance-interleave-export':base+'-live-balance'
            for base in (DELAY,FRESH)}
for _mode,_base in INTERLEAVE.items():
    EXPORT[_mode]=EXPERIMENTS[_mode]=EXPERIMENTS[_base]
# Explicit diagnostic placement for a device-local EGL stall. Keep all
# policy and FSDP clients on their original GPUs. No implicit fallback.
REDIRECT={DELAY+'-live-balance-render3-export':DELAY+'-live-balance-export',
          FRESH+'-live-balance-render3-export':FRESH+'-live-balance-export',
          DELAY+'-live-balance-render3-sgo-export':SERIAL_SGO}
def with_render3(base):
    return base.replace('-live-balance-','-live-balance-render3-')

DISPLACED_SHADOW=with_render3(SHADOW_SGO)
DISPLACED_TURN=with_render3(TWO_WAY)
DISPLACED_ATTN=with_render3(RESTORE_ATTN)
# Preserve the full-length model only for the one remaining live lane.
# Do not change the historical SDPA-shape control or the evaluator.
FULL_SINGLETON=DISPLACED_ATTN.removesuffix('-export')+'-b1full-export'
REDIRECT[FULL_SINGLETON]=RESTORE_ATTN
RESTORE_MODES={RESTORE_ATTN,DISPLACED_ATTN,FULL_SINGLETON}
WINDOWS.update((DISPLACED_ATTN,FULL_SINGLETON))
ACTIVE_FEEDBACK={TWO_WAY,DISPLACED_TURN}
ACTOR_FEEDBACK=(*ACTOR_FEEDBACK,DISPLACED_SHADOW,DISPLACED_TURN)
for _original,_control in tuple(INTERLEAVE.items()):
    REDIRECT[with_render3(_original)]=_original
    INTERLEAVE[with_render3(_original)]=_control
for _base in (PACE,GUARDED_PACE,SHADOW_SGO,TWO_WAY,RESTORE_ATTN,_BASE+'-a100i75-guard-export'):
    REDIRECT[with_render3(_base)]=_base
for _mode,_base in REDIRECT.items():
    EXPORT[_mode]=EXPERIMENTS[_mode]=EXPERIMENTS[_base]
    if _base in RESIDENT:RESIDENT[_mode]=with_render3(RESIDENT[_base])
    if _base in PACED:PACED.add(_mode)
    if _base in FORECAST:FORECAST.add(_mode)
    if _base in SHARE:SHARE[_mode]=SHARE[_base]
    if _base in GUARDED:GUARDED[_mode]=GUARDED[_base]
# Two banks keep their logical trajectory and optimizer keys. Register these
# after the render3 copies: they are explicitly for four healthy renderers.
PAIR_SERIAL=DELAY+'-live-balance-interleave-sgo-export'
INTERLEAVE[PAIR_SERIAL]=DELAY+'-live-balance'
RESIDENT[PAIR_SERIAL]=DELAY+'-live-balance-interleave-export'
EXPORT[PAIR_SERIAL]=EXPERIMENTS[PAIR_SERIAL]=EXPERIMENTS[RESIDENT[PAIR_SERIAL]]
_PAIR=_BASE+'-interleave'
PAIR_FULL=_PAIR+'-a100i100-export'
PAIR_STATIC=_PAIR+'-a100i100-sgo-export'
PAIR_SLACK=_PAIR+'-green-slack-export'
PAIR_SHADOW=_PAIR+'-green-slack-sgo-export'
PAIR_TURN=_PAIR+'-green-turn-sgo-export'
PAIR_RECLAIM=_PAIR+'-green-turn-reclaim-sgo-export'
PAIR_SKEW=_PAIR+'-green-turn-skew-sgo-export'
PRESSURE_MODES={PAIR_RECLAIM,PAIR_SKEW}
PAIR_MPS={PAIR_FULL,PAIR_STATIC,PAIR_SLACK,PAIR_SHADOW,PAIR_TURN,*PRESSURE_MODES}
for _name in sorted(PAIR_MPS):
    INTERLEAVE[_name]=_BASE
    EXPORT[_name]=EXPERIMENTS[_name]=EXPERIMENTS[_BASE]
    SHARE[_name]=(100,100)
_PAIRED_LANES=(PAIR_SHADOW,PAIR_TURN,PAIR_RECLAIM,PAIR_SKEW)
RESIDENT[PAIR_STATIC]=PAIR_FULL
RESIDENT.update(dict.fromkeys(_PAIRED_LANES,PAIR_SLACK))
PACED.update((PAIR_SLACK,*_PAIRED_LANES))
FORECAST.update((PAIR_SLACK,*_PAIRED_LANES))
ACTOR_FEEDBACK=(*ACTOR_FEEDBACK,*_PAIRED_LANES)
ACTIVE_FEEDBACK.update((PAIR_TURN,*PRESSURE_MODES))
# Phase-only control. The sampler never creates a Green stream. A8 uses
# the same 56-SM stream as TWO_WAY, releasing it after local D9 completion.
FIXED56=_BASE+'-fixed56-sgo-export'
SHARE[FIXED56]=(100,100)
RESIDENT[FIXED56]=STATIC_FULL
EXPORT[FIXED56]=EXPERIMENTS[FIXED56]=EXPERIMENTS[_BASE]
ACTOR_LANES={*ACTOR_FEEDBACK,FIXED56}
# Full rendering in all stages. Each span retains only the model and
# counter proofs at odd steps. No change to the older frame-only series.
FRAME_SERIES=frozenset(SERIES)
SPAN_STATIC=_PAIR+'-span-static-sgo-export'
SPAN_FRESH=FRESH+'-live-balance-interleave-span-sgo-export'
SPAN_SERIAL=DELAY+'-live-balance-interleave-span-sgo-export'
SPAN_REACTIVE=_PAIR+'-span-reactive-sgo-export'
SPAN_BUDGET=_PAIR+'-span-budget-sgo-export'
SPAN_REFRESH3=_PAIR+'-span-refresh3-sgo-export'
SPAN_ADAPTIVE=_PAIR+'-span-adaptive-sgo-export'
# Row diagnostics are opt-in in both the continuous and admission arms.
SPAN_ADAPTIVE_ROWS=_PAIR+'-span-adaptive-rows-sgo-export'
SPAN_REACTIVE_ROWS=_PAIR+'-span-reactive-rows-sgo-export'
SPAN_OBSERVED={SPAN_REACTIVE_ROWS,SPAN_ADAPTIVE_ROWS}
ADAPTIVE_SPANS={SPAN_ADAPTIVE,SPAN_ADAPTIVE_ROWS}
# GRPO group advantages, Gaussian importance surrogate. No change to the driver.
GIPO_REACTIVE=_PAIR+'-span-reactive-gipo05-sgo-export'
GIPO_ORIGINAL=_PAIR+'-span-reactive-gipo10-sgo-export'
GIPO_FRESH=FRESH+'-live-balance-interleave-span-gipo05-sgo-export'
GIPO_SFT_DELAY=SFT_DELAY+'-live-balance-interleave-span-gipo05-sgo-export'
GIPO={GIPO_REACTIVE:.5,GIPO_FRESH:.5,GIPO_SFT_DELAY:.5,GIPO_ORIGINAL:1.}
SPAN_DYNAMIC={SPAN_REACTIVE,SPAN_BUDGET,SPAN_REFRESH3,SPAN_ADAPTIVE,*SPAN_OBSERVED,GIPO_REACTIVE,GIPO_ORIGINAL}
SPAN_SHARED={SPAN_STATIC,*SPAN_DYNAMIC}
SPAN_SFT_FRESH=SFT_FRESH+'-live-balance-interleave-span-sgo-export'
SPAN_SFT_DELAY=SFT_DELAY+'-live-balance-interleave-span-sgo-export'
# Fixed-input diagnostics keep the two serial delay protocols and their Adam clocks.
SPAN_SFT_PROBE=SFT_DELAY+'-live-balance-interleave-span-probe-sgo-export'
SPAN_PROBE=DELAY+'-live-balance-interleave-span-probe-sgo-export'
FIXED_PROBES={SPAN_SFT_PROBE,SPAN_PROBE}
SFT_PAIR={SPAN_SFT_FRESH,SPAN_SFT_DELAY,GIPO_SFT_DELAY,SPAN_SFT_PROBE}
SPAN={SPAN_SERIAL,SPAN_FRESH,GIPO_FRESH,SPAN_PROBE,*SPAN_SHARED,*SFT_PAIR}
for _name in sorted(SPAN):
    _ref=(FRESH if _name in (SPAN_FRESH,SPAN_SFT_FRESH,GIPO_FRESH) else DELAY)+'-live-balance'
    if _name in SPAN_SHARED:
        _ref=_BASE
        SHARE[_name]=(100,100)
        PAIR_MPS.add(_name)
    RESIDENT[_name]=PAIR_FULL if _name in SPAN_SHARED else _ref+'-interleave-export'
    INTERLEAVE[_name]=_ref
    EXPORT[_name]=EXPERIMENTS[_name]=SERIES[_name]=EXPERIMENTS[_ref]
LAG = (FRESH, DELAY, PREFETCH, *EXPERIMENTS)
MPS = {name for name,(_,use,_,_) in EXPERIMENTS.items() if use}
LIVE = {name for name,(_,_,use,_) in EXPERIMENTS.items() if use}
BALANCE = {name for name,(_,_,_,use) in EXPERIMENTS.items() if use}
CALIBRATE = 'spatial10-profile-terminal4-frame-align'
BALANCE.add(CALIBRATE)
REPEAT = 'spatial10-profile-terminal4-backward-repeat'
STRICT = 'spatial10-profile-terminal4-strict-update'
REPLAYS = {REPEAT, STRICT}
END_FRAME = {CALIBRATE, *REPLAYS, *FRAME_SERIES}


def protocol(name):
    # The refresh variant keeps the same physical layout and export recipe.
    # Its driver and provenance checks must agree on the extra D11 barrier.
    if name==SPAN_SFT_FRESH:return SFT_FRESH
    if name in (SPAN_SFT_DELAY,GIPO_SFT_DELAY,SPAN_SFT_PROBE):return SFT_DELAY
    if name==SPAN_REFRESH3:return REFRESH3
    if name in ADAPTIVE_SPANS:return ADAPTIVE
    return EXPERIMENTS[name][0] if name in EXPERIMENTS else name


def origin(protocol_name):
    return 0 if protocol_name in SFT_PROTOCOLS else 7


def valid_end(start,end):
    return type(start) is int and type(end) is int and start in (0,7) and end-start in (2,4,6)


def sharding(name):
    return 'shard_grad_op' if name in RESIDENT else 'full_shard'
