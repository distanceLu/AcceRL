"""Overlap one OFT request with a different, already assigned LIBERO vector.

Only for pinned single-stage Spatial 10 GRPO. Keep trajectory IDs, action
shape, RNG, behavior version and actor input order. No new model forward,
fusion, cross-rank transfers, doubled CPU stepping or missed environment steps.
"""
from collections import defaultdict
from functools import wraps
import hashlib
import json
from pathlib import Path
import time

ENV_WORKER=('rlinf/workers/env/env_worker.py','EnvWorker',
            '112a8cd5a5c6449ad741f22db5dd96890429f790d7d02d66758dbf51929f1a44')
WAVES,CHUNKS=16,64


def check(test,why):
    if not test:raise ValueError('interleave: '+why)


def plan():
    return [(e+b,k) for e in range(0,WAVES,2)for k in range(CHUNKS)for b in (0,1)]


def select(worker,index):
    worker.env_list[0]=worker._weaver_banks[index]


def init(worker):
    check(worker.enable_train and worker.stage_num==1 and worker.train_num_envs_per_stage==16
          and worker.rollout_epoch==WAVES and worker.n_train_chunk_steps==CHUNKS
          and worker.train_batch_size==64 and worker._world_size==4 and len(worker.env_list)==1
          and not (worker.train_enable_offload or worker.enable_online_lerobot or worker.enable_prefix
                   or worker.use_reward_model or worker.history_reward_assign or worker.use_training_pipeline
                   or worker.env_decoupled_mode or worker.smooth_intervene.enabled
                   or worker.cfg.env.get('delay_sampler')),
          'unsupported layout or auxiliary path')
    old=worker.env_list[0]
    check(type(old).__name__=='LiberoEnv'and old._weaver_group_trace and old.use_fixed_reset_state_ids
          and not old.is_eval and not old.auto_reset and not old.ignore_terminations
          and old.cfg.task_suite_name=='libero_spatial' and not old.cfg.video_cfg.save_video
          and old.seed_offset==worker._rank and old.total_num_processes==4,'only direct Spatial vectors')
    other,=worker._setup_env_and_wrappers(worker.train_assignment,num_envs_per_stage=16,insert_delay=False)
    check(type(other)==type(old)and other is not old and other.seed==old.seed
          and other.seed_offset==old.seed_offset and other.total_num_processes==old.total_num_processes
          and (other.reset_state_ids==old.reset_state_ids).all(),'second bank did not start on the same stream')
    # Both vectors already drew wave 0 during initialization. Start the
    # second at 1. Between pairs both skip exactly one reset ID draw.
    other.update_reset_state_ids()
    worker._weaver_banks=(old,other)
    worker._weaver_next_wave=0


async def interact(self,input_channel,rollout_channel,reward_channel,*,cooperative_yield):
    import torch
    origin=getattr(self,'_weaver_interleave_start',7)
    check(not cooperative_yield and reward_channel is None and self._prefetched_train_bootstrap is None
          and origin<=self._trajectory_step<getattr(self,'_weaver_interleave_end',9)
          and self._weaver_next_wave==(self._trajectory_step-origin)*WAVES
          and not self.smooth_intervene.is_active(0),'unexpected interaction or trajectory step')
    now=time.monotonic_ns
    step=int(self._trajectory_step)+1
    metrics=defaultdict(list)
    receipts=[]
    start=now()
    for first in range(0,WAVES,2):
        initial=[]
        for bank in (0,1):
            select(self,bank)
            self.env_list[0]._weaver_group_wave=self._weaver_next_wave
            self._weaver_next_wave+=1
            outputs=self._bootstrap_and_send_train(rollout_channel,self._trajectory_step,first+bank)
            initial.append(self._build_env_transition(outputs[0]))
        for chunk in range(CHUNKS):
            for bank in (0,1):
                select(self,bank)
                # Only action replies have split route keys. Policy inputs and
                # trajectory keys retain the original single logical stage.
                before=now()
                payload=await self._recv_actions(input_channel,bank)
                got=now()
                actions=self._consume_action_payload(payload,self.env_list[0])
                self.smooth_intervene.remember_actions(0,actions)
                sim=now()
                output,info,aux=self.env_interact_step(actions,0)
                done=now()
                self._publish_step(rollout_channel,output,initial[bank],None,aux,first+bank,chunk,0)
                if chunk==CHUNKS-1:
                    self.record_env_metrics(metrics,info)
                    self.store_last_obs_and_intervened_info([output])
                    self.finish_rollout()
                    self.env_list[0].update_reset_state_ids()
                receipts.append((first+bank,chunk,before,got,sim,done,now()))
    select(self,0)
    self._trajectory_step+=1
    end=now()
    folder=Path(self.cfg.runner.logger.log_path).parent/'interleave'
    folder.mkdir(exist_ok=True)
    path=folder/f'env-{self._rank}-{step}.json'
    check(path.resolve()==path,'redirected receipt')
    with path.open('x',encoding='ascii')as f:
        json.dump(dict(rank=self._rank,step=step,start_ns=start,end_ns=end,entries=receipts),f)
    for key,value in metrics.items():metrics[key]=torch.cat(value,dim=0).contiguous().cpu()
    return {**metrics,**self.train_assignment.scoped(metrics)}


def install_env(cls):
    setup=cls._init_env
    @wraps(setup)
    def setup_pair(self):
        result=setup(self)
        init(self)
        return result
    @wraps(cls._run_interact_once)
    async def paired(self,*args,**kwargs):
        return await interact(self,*args,**kwargs)
    cls._init_env=setup_pair
    cls._run_interact_once=cls.timer('run_interact_once')(paired)


def install_infer(cls):
    serve=cls._serve_policy_inputs
    send=cls._send_actions
    schedule=plan()

    @wraps(serve)
    def ordered(self,requests,output_channel,actor_channel,stage_id,*args,**kwargs):
        check(stage_id==0 and len(requests)==len(requests[0].sources)==1
              and requests[0].requires_inference and not hasattr(self,'_weaver_reply_bank'),
              'expected one action request')
        src=requests[0].sources[0]
        key=src.key
        index=len(self._weaver_draws['draws'])
        check(key.stage_id==0 and key.env_rank==self._rank and key.step_id==self.global_step
              and src.size==16 and index<len(schedule) and schedule[index]==(key.epoch_id,key.chunk_id),
              'interleaved request order or rank')
        self._weaver_reply_bank=key.epoch_id%2
        try:
            result=serve(self,requests,output_channel,actor_channel,stage_id,*args,**kwargs)
            check(self._weaver_reply_bank is None,'no action response')
            return result
        finally:del self._weaver_reply_bank

    @wraps(send)
    def reply(self,channel,actions,stage_id,*args,**kwargs):
        bank=self._weaver_reply_bank
        check(stage_id==0 and bank in (0,1),'unexpected or duplicate response')
        self._weaver_reply_bank=None
        return send(self,channel,actions,bank,*args,**kwargs)

    cls._serve_policy_inputs=ordered
    cls._send_actions=reply


def install_collector(cls):
    """Restore the contiguous logical order before adding to RLinf's accumulator."""
    emit=cls.emit
    @wraps(emit)
    def logical(self,chunk):
        k=chunk.key
        check(0<=k.epoch_id<WAVES and 0<=k.chunk_id<CHUNKS and k.stage_id==0
              and getattr(self,'_weaver_interleave_start',7)<=k.step_id<getattr(self,'_weaver_interleave_end',9)
              and 0<=k.env_rank<4,'chunk key')
        if not hasattr(self,'_weaver_queue'):self._weaver_queue={}
        state=self._weaver_queue.setdefault((k.step_id,k.env_rank),[0,{}])
        seq=k.epoch_id*CHUNKS+k.chunk_id
        pending=state[1]
        check(seq>=state[0] and seq not in pending,'duplicate chunk')
        pending[seq]=chunk
        while state[0]in pending:
            item=pending.pop(state[0])
            state[0]+=1
            yield from emit(self,item)
    cls.emit=logical


def install(key,cls,*,series=False,origin=7):
    check(origin==7 or (origin==0 and series),'unsupported interleave origin')
    check(not hasattr(cls,'_weaver_interleave'),'duplicate interleaving')
    {'coordinator':install_env,'worker':install_infer,'source':install_collector}[key](cls)
    cls._weaver_interleave=True
    cls._weaver_interleave_start=origin
    cls._weaver_interleave_end=origin+(6 if series else 2)


def analyze(env,trace):
    expected=plan()
    entries=env['entries']
    check(trace['complete'] and trace['rank']==env['rank'] and trace['step']==env['step']
          and [(x[0],x[1])for x in entries]==expected and
          [(z['epoch'],z['chunk'])for z in trace['draws']]==expected,'schedule')
    last=env['start_ns']
    predictions=[];physics=[]
    waiting=0
    for row,draw in zip(entries,trace['draws'],strict=True):
        epoch,k,begin,got,sim,done,finish=row
        live=draw['live']
        p=live['predict_start_ns'];q=p+live['predict_ns']
        bank=epoch%2
        check(live['bank']==bank and draw['source']==env['rank'] and last<=begin<=got<=sim<done<=finish<=env['end_ns']
              and env['start_ns']<=p<q<=got and (not predictions or predictions[-1][1]<=p),
              'invalid rank, bank, response timing or nonserial device calls')
        if k:
            check(entries[len(predictions)-2][5]<=p,'new action before its preceding simulation')
        waiting+=got-begin
        last=finish
        predictions.append((p,q,bank))
        physics.append((sim,done,bank))
    intersection=0;overlapped=0;j=0
    for a,b,bank in predictions:
        while j<len(physics)and physics[j][1]<=a:j+=1
        i=j
        while i<len(physics)and physics[i][0]<b:
            x,y,other=physics[i]
            check(other!=bank,'self-dependent overlap')
            overlap=min(y,b)-max(x,a)
            intersection+=overlap
            overlapped+=int(overlap>0)
            i+=1
    return dict(step=env['step'],rank=env['rank'],predict_s=sum(b-a for a,b,_ in predictions)/1e9,
                simulation_s=sum(b-a for a,b,_ in physics)/1e9,wait_s=waiting/1e9,
                calls=len(predictions),overlap_s=intersection/1e9,overlap_pairs=overlapped,
                elapsed_s=(env['end_ns']-env['start_ns'])/1e9)


def evidence(root,*,end=9,origin=7):
    from .variants import valid_end
    check(valid_end(origin,end),'unexpected horizon')
    from .live import _read
    out=[];files={}
    for r in range(4):
        traces=_read(root/'seeded_rollout'/f'rank{r}.jsonl')
        check(len(traces)==end-origin,'incomplete paired rollout history')
        for step in range(origin+1,end+1):
            path=root/'interleave'/f'env-{r}-{step}.json'
            check(path.resolve(strict=True)==path,'receipt')
            raw=path.read_bytes();env=json.loads(raw)
            check(env['step']==step and env['rank']==r,'wrong receipt')
            files[path.name]=hashlib.sha256(raw).hexdigest()
            row=analyze(env,traces[step-origin-1])
            check(row['overlap_pairs']>0 and row['overlap_s']>0,'no simulation overlap')
            out.append(row)
    return dict(valid=True,logical_stages=1,physical_banks=2,simultaneous_steps_per_rank=1,
                vector_size=16,records=out,sha256=files)
