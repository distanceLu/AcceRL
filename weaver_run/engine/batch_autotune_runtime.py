"""Opt-in model-free calibration adapters; never retry a partial CUDA update.

Only the driver changes the configuration, between full four-rank updates.
Critic inference yields between chunks; no extra Replay sampling or action RNG.
"""
from collections import deque
import asyncio
import math
import os
from pathlib import Path
import time


class DeviceMemoryMeter:
    """Process activation growth plus sampled whole-device use, including peers.

    This is a conservative estimate from allocator peaks and device snapshots,
    not a proof against OOM or a continuous NVML physical-memory trace.
    """
    def __init__(self, cuda):
        self.cuda = cuda
        self.total = self.peak_used = self.sampled_peak_used = self.activation = 0

    def begin_micro(self):
        self.base = int(self.cuda.memory_allocated())
        self.cuda.reset_peak_memory_stats()
        self._sample()

    def _sample(self):
        free, total = self.cuda.mem_get_info()
        # Account for our own peak reservations already released at this point.
        released = max(0, int(self.cuda.max_memory_reserved()) - int(self.cuda.memory_reserved()))
        self.total = int(total)
        used = int(total-free)
        self.sampled_peak_used = max(self.sampled_peak_used, used)
        self.peak_used = max(self.peak_used, used + released)

    def end_micro(self):
        self.activation = max(self.activation, int(self.cuda.max_memory_allocated()) - self.base)
        self._sample()

    def report(self):
        return dict(total_bytes=self.total, peak_used_bytes=self.peak_used,
                    activation_bytes=max(0,self.activation))


SUPPORTED_TRAIN_MICROS = (8, 16, 24, 36, 48)
SUPPORTED_JIT_TRAIN_MICROS = (16, 24, 36, 48)


def configure_training(owner, policy_step, micro, *, frozen=False):
    if (not getattr(owner, '_batch_autotune_enabled', False)
            or owner.training_role != 'policy' or owner.world_config.backend != 'model_free'):
        raise ValueError('Batch autotuning is restricted to opted-in model-free Policy owners')
    if owner._policy_joint_batch_mode.active is not None:
        raise RuntimeError('Cannot change a batch during an active update')
    if type(policy_step) is not int or policy_step != owner.global_step+1 or type(micro) is not int or micro not in SUPPORTED_TRAIN_MICROS:
        raise ValueError('Batch choice must name the next update and a supported micro')
    owner._autobatch_next = (policy_step,micro)
    owner._autobatch_train_report = None
    if frozen:
        owner._autobatch_frozen_micro = micro
    return dict(rank=owner.rank,policy_step=policy_step,micro=micro,frozen=bool(frozen))


def _skip_frozen_micro_meter(owner):
    return (
        getattr(owner, '_autobatch_frozen_micro', None) is not None
        and os.environ.get('ACCERL_FAST_JIT_BOUNDARIES') == '1'
        and not getattr(owner, '_autobatch_force_mem_sample', False)
    )


def begin_training_micro(owner, torch_module):
    if _skip_frozen_micro_meter(owner):
        return
    meter = getattr(owner,'_autobatch_train_meter',None)
    if meter is None:
        meter = owner._autobatch_train_meter = DeviceMemoryMeter(torch_module.cuda)
    meter.begin_micro()


def end_training_micro(owner):
    if _skip_frozen_micro_meter(owner):
        return
    meter = getattr(owner, '_autobatch_train_meter', None)
    if meter is not None:
        meter.end_micro()


def finish_training(owner, seconds):
    step,micro = owner._autobatch_next
    meter = getattr(owner, '_autobatch_train_meter', None)
    memory = meter.report() if meter is not None else dict(total_bytes=0, peak_used_bytes=0, activation_bytes=0)
    owner._autobatch_train_report = dict(rank=owner.rank,policy_step=step,micro=micro,
        train_seconds=float(seconds),memory=memory)
    owner._autobatch_train_meter = None


def training_report(owner, policy_step):
    report = getattr(owner,'_autobatch_train_report',None)
    if not report or report['policy_step'] != policy_step or owner.global_step != policy_step:
        raise RuntimeError('Autotune statistics requested before the complete training update')
    return report


def configure_inference(owner, policy_step, refresh_micro):
    if (type(policy_step) is not int or policy_step != owner.capture_model_version+1
            or type(refresh_micro) is not int or refresh_micro not in (2,4,8)):
        raise ValueError('Critic batch must name the next update and supported refresh batch')
    if owner._policy_dispatch is not None or getattr(owner,'_autobatch_refresh_active',False):
        raise RuntimeError('Autotuning requires the model-free idle refresh boundary')
    owner._autobatch_inference = dict(rank=int(owner.actor_id),policy_step=policy_step,
        refresh_micro=refresh_micro,refresh_seconds=0.,refresh_observations=0,
        meter=None)
    if not hasattr(owner,'_autobatch_action_latencies'):
        owner._autobatch_action_latencies = deque(maxlen=4096)
    return dict(rank=int(owner.actor_id),policy_step=policy_step,refresh_micro=refresh_micro)


def action_timer(owner, metadata):
    stats = getattr(owner,'_autobatch_inference',None)
    if stats is None or not isinstance(metadata,dict) or metadata.get('workflow') != 'real_rollout':
        return None
    submitted = metadata.get('submitted_ns')
    return owner, (int(submitted) if type(submitted) is int and submitted > 0 else time.time_ns())


def finish_action(token):
    if token is not None:
        owner,submitted = token
        # A completion belongs to the next report, even when its request began
        # before the previous report/configuration boundary. Do not lose tails.
        owner._autobatch_action_latencies.append(max(0., (time.time_ns()-submitted)/1e9))


async def refresh_values(owner, inputs, expected_version, *, batch_sizes=None, torch_module=None):
    owner._check_inference_health()
    stats = getattr(owner,'_autobatch_inference',None)
    if (stats is None or type(expected_version) is not int
            or expected_version != owner.capture_model_version
            or expected_version != stats['policy_step']-1
            or not isinstance(inputs,(list,tuple)) or not 1 <= len(inputs) <= 4096):
        raise ValueError('Autotuned refresh needs bounded observations and the exact published version')
    if getattr(owner,'_autobatch_refresh_active',False):
        raise RuntimeError('Only one critic cohort per replica may be refreshed')
    if torch_module is None:
        import torch as torch_module
    micro = stats['refresh_micro']
    from policy_service_dispatch import refresh_batch_sizes
    sizes = refresh_batch_sizes(len(inputs), micro, batch_sizes)
    meter = stats['meter']
    if meter is None:
        meter = stats['meter'] = DeviceMemoryMeter(torch_module.cuda)
    owner._autobatch_refresh_active = True
    started = time.perf_counter()
    values = []
    try:
        offset = 0
        for count in sizes:
            owner._check_inference_health()
            if owner.capture_model_version != expected_version:
                raise RuntimeError('Critic version changed during autotuned refresh')
            meter.begin_micro()
            with torch_module.inference_mode():
                prepared = owner.model.prepare_inputs_batch(list(inputs[offset:offset+count]))
                _,value = owner.model(prepared)
                current = value.detach().float().reshape(-1).cpu().tolist()
            meter.end_micro()
            if len(current) != count or any(not math.isfinite(v) for v in current):
                raise ValueError('Critic refresh must return finite ordered per-observation Values')
            values.extend(current)
            offset += count
            # 每批刷新完先释放张量，让同一副本有机会处理 rollout 动作请求。
            del prepared,value,_
            await asyncio.sleep(0)
        if owner.capture_model_version != expected_version:
            raise RuntimeError('Critic version changed before refresh completion')
        elapsed = time.perf_counter()-started
        stats['refresh_seconds'] += elapsed
        stats['refresh_observations'] += len(values)
        owner.telemetry.event('fresh_critic_refresh',actual_batch=len(values),model_version=expected_version,
            details=dict(action_sampling=False,maximum_micro_batch=micro,batch_autotune=True,
                         cooperatively_scheduled=True,refresh_seconds=elapsed,executed_batches=len(sizes)))
        return dict(policy_version=expected_version,values=values)
    finally:
        owner._autobatch_refresh_active = False


def inference_report(owner, policy_step):
    stats = getattr(owner,'_autobatch_inference',None)
    if stats is None or stats['policy_step'] != policy_step or getattr(owner,'_autobatch_refresh_active',False):
        raise RuntimeError('Critic report requested outside its completed update')
    latencies=list(owner._autobatch_action_latencies)
    owner._autobatch_action_latencies.clear()
    return {**{k:v for k,v in stats.items() if k != 'meter'},
            'action_latencies':latencies,
            'memory':None if stats['meter'] is None else stats['meter'].report()}


def aggregate_sample(policy_step, update_seconds, trainers, inference):
    for reports in (trainers,inference):
        if (len(reports) != 4 or sorted(x['rank'] for x in reports) != list(range(4))
                or any(x['policy_step'] != policy_step for x in reports)):
            raise ValueError('Autotune requires four complete same-update rank reports')
    if len({x['micro'] for x in trainers}) != 1 or len({x['refresh_micro'] for x in inference}) != 1:
        raise ValueError('Autotune ranks disagree on the measured configuration')
    infers = {x['rank']:x for x in inference}
    cards=[]
    for trainer in trainers:
        infer = infers[trainer['rank']]
        a,b = trainer['memory'],infer['memory']
        if a is None or b is None:
            cards=[];break  # Missing measurements refuse expansion in the controller.
        if a['total_bytes'] != b['total_bytes']:
            raise ValueError('Colocated trainer and inference device memory differs')
        cards.append(dict(rank=trainer['rank'],total_bytes=a['total_bytes'],
            peak_used_bytes=max(a['peak_used_bytes'],b['peak_used_bytes']),
            train_activation_bytes=a['activation_bytes'],refresh_activation_bytes=b['activation_bytes']))
    latencies=sorted(t for item in inference for t in item['action_latencies'])
    return dict(policy_step=policy_step,update_seconds=float(update_seconds),
        train_seconds=max(x['train_seconds'] for x in trainers),
        refresh_seconds=max(x['refresh_seconds'] for x in inference),
        refresh_observations=sum(x['refresh_observations'] for x in inference),
        action_p95_seconds=latencies[max(0,math.ceil(len(latencies)*.95)-1)] if latencies else None,
        cards=cards)


class BatchAutotuneRuntime:
    def __init__(self, *, ray, trainers, inference_pool, replay, writer, experiment, directory,
                 trajectory_jit=False, fixed_train_micro=None):
        from batch_autotune import BatchAutotuneConfig, BatchAutotuner
        self.trajectory_jit = trajectory_jit
        if trajectory_jit:
            jit_micro = 16 if fixed_train_micro is None else fixed_train_micro
            if type(jit_micro) is not int or jit_micro not in SUPPORTED_JIT_TRAIN_MICROS:
                raise ValueError('Trajectory JIT fixed training micro must be 16, 24, 36 or 48')
            self.fixed_train_micro = jit_micro
        else:
            if fixed_train_micro is not None:
                raise ValueError('Fixed training micro override requires trajectory JIT')
            self.fixed_train_micro = None
        self.controller = BatchAutotuner(BatchAutotuneConfig(enabled=True),
                                         fixed_train_micro=self.fixed_train_micro)
        self.ray,self.trainers,self.inference,self.replay = ray,trainers,inference_pool,replay
        self.writer,self.experiment,self.directory = writer,experiment,Path(directory)
        self.started = None
        self._frozen_persisted = False
        self._frozen_trainers_synced = False

    def _fast_frozen_enabled(self):
        return (
            self.trajectory_jit
            and self.controller.phase == 'frozen'
            and self._frozen_persisted
            and os.environ.get('ACCERL_FAST_JIT_BOUNDARIES') == '1'
        )

    def before_update(self, policy_step):
        chosen = self.controller.current
        if self._fast_frozen_enabled():
            if not self._frozen_trainers_synced:
                results = self.ray.get([actor.configure_batch_autotune.remote(policy_step, chosen['train_micro'], True)
                                       for actor in self.trainers], timeout=30)
                if (sorted(x['rank'] for x in results) != list(range(4))
                        or any((x['policy_step'], x['micro']) != (policy_step, chosen['train_micro']) for x in results)):
                    raise RuntimeError('Four training ranks failed to acknowledge frozen batch choice')
                self._frozen_trainers_synced = True
            self.started = time.perf_counter()
            return
        # Finish all configuration RPCs before any collective-producing epoch.
        results = self.ray.get([actor.configure_batch_autotune.remote(policy_step,chosen['train_micro'])
                               for actor in self.trainers],timeout=30)
        if (sorted(x['rank'] for x in results) != list(range(4))
                or any((x['policy_step'],x['micro']) != (policy_step,chosen['train_micro']) for x in results)):
            raise RuntimeError('Four training ranks failed to acknowledge one batch choice')
        results = self.ray.get([actor.configure_batch_autotune.remote(policy_step,chosen['refresh_micro'])
                               for actor in self.inference],timeout=30)
        if (sorted(x['rank'] for x in results) != list(range(4))
                or any((x['policy_step'],x['refresh_micro']) != (policy_step,chosen['refresh_micro']) for x in results)):
            raise RuntimeError('Four critic replicas failed to acknowledge one batch choice')
        self.ray.get(self.replay.configure_batch_autotune.remote(policy_step,chosen['refresh_micro']),timeout=30)
        self.experiment.event('batch_autotune_applied',details=dict(policy_step=policy_step,**chosen))
        self.started = time.perf_counter()

    def after_update(self, policy_step):
        seconds = time.perf_counter()-self.started
        if self._fast_frozen_enabled():
            self.writer.add_scalar('BatchAutotune/Update_Seconds', seconds, policy_step)
            self.started = None
            return dict(policy_step=policy_step, frozen_fast_path=True, update_seconds=float(seconds),
                        train_micro=self.controller.current['train_micro'])
        training = self.ray.get([x.get_batch_autotune_stats.remote(policy_step) for x in self.trainers],timeout=30)
        inference = self.ray.get([x.get_batch_autotune_stats.remote(policy_step) for x in self.inference],timeout=30)
        sample = aggregate_sample(policy_step,seconds,training,inference)
        if self.trajectory_jit:
            if sample['refresh_observations'] or any(t['micro'] != self.fixed_train_micro for t in training):
                raise RuntimeError(f'Trajectory JIT requires local GAE and a training microbatch of {self.fixed_train_micro}')
            sample['rollout_action_requests_by_rank'] = {
                str(x['rank']): len(x['action_latencies']) for x in inference}
        chosen = dict(self.controller.current)
        decision = self.controller.observe(sample)
        receipt = dict(policy_step=policy_step,sample=sample,decision=decision,
                       measurement_scope='post_admission_to_weight_publication; validation and supply wait excluded')
        self.experiment.event('batch_autotune_observation',details=receipt)
        from frozen_policy_eval import atomic_json
        atomic_json(self.directory/'batch_autotune.json',dict(receipt,calibration=self.controller.summary()))
        if self.trajectory_jit and decision.get('frozen'):
            self._frozen_persisted = True
        values = dict(Train_Micro=chosen['train_micro'],Gradient_Accumulation=144//chosen['train_micro'],
            Refresh_Micro=chosen['refresh_micro'],Update_Seconds=seconds,
            Train_Seconds=sample['train_seconds'],Refresh_Seconds=sample['refresh_seconds'],
            Refresh_Observations=sample['refresh_observations'],Action_P95_Seconds=sample['action_p95_seconds'],
            Sampled_Peak_Memory_GiB=max((x['peak_used_bytes'] for x in sample['cards']),default=0)/2**30,
            Frozen=int(decision['frozen']))
        if self.trajectory_jit:
            values['Sampled_Peak_Memory_GiB'] = max(t['memory']['peak_used_bytes'] for t in training)/2**30
        for name,value in values.items():
            if value is not None:self.writer.add_scalar('BatchAutotune/'+name,value,policy_step)
        self.writer.flush();self.experiment.flush()
        self.started = None
        return receipt
