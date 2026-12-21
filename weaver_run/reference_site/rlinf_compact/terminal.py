"""Contract only value-only dependencies for the pinned headless GRPO policy.

A terminal prediction is not a policy action. Its sole retained field is the
all-zero prev_values of the headless OFT. Preserve the terminal message, dtype,
device, shape and timing dependencies. The next actual action always has its
own keyed CUDA RNG. Do not activate on a generic unseeded rollout worker.
"""
from functools import wraps
import json
from pathlib import Path

INTERVAL=128
MODEL='rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model'
MODES={'spatial10-seed-terminal','spatial10-seed-terminal2','spatial10-seed-terminal4-dense',
       'spatial10-seed-fresh4','spatial10-seed-delay4','spatial10-seed-prefetch4',
       'spatial10-seed-terminal4','spatial10-seed-terminaladaptive'}


def applies(mode):
    # These stages differ in checkpoint retention and stream offset only.
    return (mode in ('spatial10-profile-interference','spatial10-profile-interference-mps100') or
            (mode or '').replace('-profile-','-seed-').replace('-follow-','-seed-') in MODES)


def _check(ok,message):
    if not ok:raise ValueError('terminal: '+message)


def eligible(w,seed):
    cfg=w.cfg
    m=w.model_cfg
    env=cfg.env.train
    return (w._weaver_rollout_seed==seed and not w.only_eval
            and cfg.algorithm.adv_type=='grpo' and cfg.algorithm.loss_type=='actor'
            and cfg.critic.use_critic_model is False and env.auto_reset is False
            and env.ignore_terminations is False and env.task_suite_name=='libero_spatial'
            and m.model_type=='openvla_oft' and m.implement_version=='rlinf'
            and m.add_value_head is False and m.action_dim==7 and m.num_action_chunks==8
            and type(w.hf_model).__name__=='OpenVLAOFTForRLActionPrediction'
            and type(w.hf_model).__module__==MODEL
            and not hasattr(w.hf_model,'value_head') and not w.hf_model.training
            and not (w.enable_prefix or w.enable_rlt or w.enable_dagger or w.enable_opd
                     or w.env_decoupled_mode
                     or w.value_only_bootstrap or w.batch_bootstrap_inference)
            and w.prefix_runtime is None and w.rlt_feature_model is None and w.expert_model is None)


def install(cls,seed):
    import torch
    _check(getattr(cls,'_weaver_rollout_seed',None)==seed and not hasattr(cls,'_weaver_terminal'),
           'keyed worker required')
    original=cls._predict_bootstrap

    @wraps(original)
    def predict(self,env_obs,policy_kwargs=None):
        trace=getattr(self,'_weaver_draws',None)
        if trace is None or not eligible(self,seed) or self._infer_env_batch_size(env_obs)!=16:
            return original(self,env_obs,policy_kwargs)
        state=trace.setdefault('terminal',dict(requests=0,probes=0,skipped=0))
        index=state['requests']
        state['requests']+=1
        # The first true terminal call in each round provides the exact tensor
        # contract. Re-check the real implementation regularly on later inputs.
        if index%INTERVAL==0:
            result=original(self,env_obs,policy_kwargs)
            v=result['prev_values']
            _check(torch.is_tensor(v) and v.dtype==torch.float32 and tuple(v.shape)==(16,1)
                   and not v.requires_grad and not bool(torch.count_nonzero(v)),
                   'nonzero or unsupported terminal output')
            signature=dict(shape=list(v.shape),dtype=str(v.dtype),device=str(v.device))
            _check(signature==state.setdefault('signature',signature),'terminal contract changed')
            self._weaver_zero_spec=v.detach().new_zeros(v.shape)
            state['probes']+=1
            return result
        state['skipped']+=1
        # Never return shared mutable storage to an asynchronous channel.
        return {'prev_values':torch.zeros_like(self._weaver_zero_spec)}

    cls._predict_bootstrap=predict
    cls._weaver_terminal=True


def verify(row):
    x=row['terminal']
    p=x['probes']
    _check(x['requests']==p+x['skipped'] and 0<p==row['unkeyed']
           and p==(x['requests']+INTERVAL-1)//INTERVAL and x['skipped']>0,
           'unaccounted inference')
    return x


def evidence(work,steps):
    data=[]
    for r in range(4):
        f=Path(work)/'seeded_rollout'/f'rank{r}.jsonl'
        raw=[json.loads(z)for z in f.read_bytes().splitlines()]
        _check([x['step']for x in raw]==[s['step']for s in steps] and all(x['rank']==r for x in raw),
               'wrong step sequence')
        data.append([verify(x)for x in raw])
    cycles=[]
    for i,step in enumerate(steps):
        ranks=[r[i]for r in data]
        cycles.append(dict(step=step['step'],ranks=ranks,**{k:sum(r[k]for r in ranks)
                           for k in ('requests','probes','skipped')}))
    return dict(valid=True,cycles=cycles)
