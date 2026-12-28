"""Negative tests for process boundaries, replay and finite capture range."""
import json
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock,patch

from . import coexist as c, variants as v, static_probe as p


class ShareTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()/'train1'
        self.folder=self.root/'timeline'
        self.folder.mkdir(parents=True)
        guard=patch.dict(os.environ,{'WEAVER_SHARE_ROOT':str(self.folder),c.CAP:'100'})
        guard.start()
        self.addCleanup(guard.stop)

    def test_static_full_width_keeps_both_roles_on_parent_streams(self):
        base='spatial10-seed-prefetch4-mps-live-balance-a100i100'
        worker=S(_rank=0, cfg=S(runner=S(logger=S(log_path=str(self.root/'results')))))
        for tail,shard in (('-export','full_shard'),('-sgo-export','shard_grad_op')):
            mode=base+tail
            self.assertIn(mode, v.EXPORT)
            self.assertEqual(v.sharding(mode),shard)
            self.assertEqual(v.protocol(mode),v.PREFETCH)
            self.assertNotIn(mode,v.REDIRECT)
            self.assertNotIn(mode,v.FORECAST)
            for group,role in c.GROUPS.items():
                env={'RANK':'0','GROUP_NAME':group,'WORLD_SIZE':'4',c.CAP:'100'}
                self.assertEqual(c.allocate(env,0,'/bin/python',mode),'/bin/python')
                self.assertEqual(env[c.CAP],'100')
                rec=c.Recorder(worker,role,mode)
                self.assertIsNone(rec.control)
                self.assertIsNone(rec.actor_control)
                self.assertIsNone(rec.window)
                self.assertEqual(rec.output,self.folder/f'{role}0.jsonl')

    def test_allocate_before_cuda(self):
        for mode,caps in v.SHARE.items():
            self.assertIn(mode,v.EXPORT)
            self.assertEqual(mode in v.SERIES,mode in v.SPAN_SHARED)
            self.assertIn(mode,v.MPS & v.BALANCE & v.LIVE)
            self.assertEqual(v.protocol(mode),{v.SPAN_REFRESH3:v.REFRESH3,v.SPAN_ADAPTIVE:v.ADAPTIVE,
                                               v.SPAN_ADAPTIVE_ROWS:v.ADAPTIVE}.get(mode,v.PREFETCH))
            static=mode in (v.STATIC_FULL,v.STATIC_FULL.removesuffix('-export')+'-sgo-export',
                            v.PAIR_FULL,v.PAIR_STATIC,v.FIXED56,v.SPAN_STATIC)
            self.assertEqual(caps==(100,100),mode in v.PACED or mode in v.SPAN_DYNAMIC or static)
            self.assertFalse(static and mode in v.PACED)
            for rank in range(4):
                for group,role in c.GROUPS.items():
                    env={'RANK':str(rank),'GROUP_NAME':group,'WORLD_SIZE':'4',c.CAP:'100'}
                    exe=c.allocate(env,rank,'/bin/python',mode)
                    self.assertEqual(env[c.CAP],str(caps[role=='infer']))
                    if rank==0 and mode in v.TRACES:
                        parts=shlex.split(exe)
                        self.assertEqual(parts[:2],[c.NSYS,'profile'])
                        self.assertIn('--output='+str(self.folder/role),parts)
                        self.assertIn('--capture-range-end=stop',parts)
                        self.assertEqual(parts[-1],'/bin/python')
                    else:
                        self.assertEqual(exe,'/bin/python')
                        self.assertNotIn('NSYS_NVTX_PROFILER_REGISTER_ONLY',env)
        noop={'GROUP_NAME':'EnvGroup'}
        self.assertEqual(c.allocate(noop,0,'python',v.TRACE),'python')
        self.assertEqual(noop,{'GROUP_NAME':'EnvGroup'})
        self.assertEqual(os.environ[c.CAP],'100')
        with self.assertRaises(ValueError):
            c.allocate({'GROUP_NAME':'ActorGroup','WORLD_SIZE':'2'},0,'python',v.TRACE)

    def test_reject_false_caps_or_inconsistent_gpus(self):
        ready,owned,devices={}, {}, set()
        ids=[f'GPU-card{i}'for i in range(4)]
        for i,(role,r)in enumerate(p.PEERS):
            ready[role,r]=dict(role=role,rank=r,pid=i+2,device=ids[r],client_cap='75'if role=='actor'else'100',
                                sm_count=58 if role=='actor'else 78)
            owned[i+42]=(i+2,900+i,'pid:[4]')
            devices.add((i+42,i+2,ids[r]))
        rows=p._workers(ready,owned,devices,ids,(75,100))
        self.assertEqual([(x['sm_count'],x['client_cap_pct'])for x in rows if x['role']=='actor'],[(58,75)]*4)
        for caps in (None,(100,60),(90,100)):
            with self.assertRaises(ValueError):p._workers(ready,owned,devices,ids,caps)
        for sm in (56,78,29,59):
            ready['actor',0]['sm_count']=sm
            with self.assertRaises(ValueError):p._workers(ready,owned,devices,ids,(75,100))

    def test_nvtx_uses_common_steady_clock_once(self):
        d=self.root/'joint_clients'
        d.mkdir()
        w=c.Window(self.folder,'infer')
        self.assertFalse(w.begin(0))
        (d/'actor-0.ready').write_text('{"start_ns":1}')
        m=Mock()
        with patch.object(c.ctypes,'CDLL',return_value=m),patch.object(c.time,'monotonic_ns')as now:
            now.return_value=c.WINDOW_NS[0]
            self.assertFalse(w.begin(1))
            now.return_value+=1
            self.assertTrue(w.begin(2))
            w.end()
            self.assertEqual(m.nvtxRangePop.call_count,1)
            now.return_value=c.WINDOW_NS[1]+1
            self.assertFalse(w.begin(3))
            self.assertFalse(w.begin(4))
            self.assertEqual(m.nvtxRangePop.call_count,2)
            self.assertEqual(m.nvtxRangePushA.call_count,2)
            self.assertTrue(m.nvtxRangePushA.call_args.args[0].startswith(b'WVR|infer|2|'))

    def test_micro_and_inference_identity(self):
        class Actor:
            def train_micro_batch(self,batch,metrics,*,is_last,global_batch_rows=None):
                self._weaver_lag_batches[0]['micro'].append({'valid_actions':51})
                return metrics
        class Worker:
            def _predict_rollout_actions(self,request,**kw):
                if kw['mode']=='train':
                    self._weaver_draws['draws'].append(dict(source=0,epoch=15,chunk=63,
                        live=dict(physical=1,predict_ns=1,shadow_ns=1)))
                return kw
        mode=next(k for k,z in v.SHARE.items() if z==(75,100) and k not in v.TRACES)
        a,w=Actor(),Worker()
        a.cfg=w.cfg=S(runner=S(logger=S(log_path=str(self.root/'results'))))
        a._rank=w._rank=0
        a._weaver_lag_batches=[dict(index=0,step=8,micro=[])]
        w._weaver_draws=dict(draws=[])
        c.install(Actor,'actor',mode)
        c.install(Worker,'worker',mode)
        with self.assertRaises(ValueError):a.train_micro_batch({},3,is_last=True)
        with patch.dict(os.environ,{c.CAP:'75'}):
            self.assertEqual(a.train_micro_batch({},3,is_last=True,global_batch_rows=32),3)
        self.assertEqual(c._rows(self.folder/'actor0.jsonl')[0]['actions'],51)
        request=S(sources=[S(key=S(step_id=8))])
        self.assertEqual(w._predict_rollout_actions(request,mode='eval')['mode'],'eval')
        self.assertEqual(w._predict_rollout_actions(request,mode='train')['mode'],'train')
        row,=c._rows(self.folder/'infer0.jsonl')
        self.assertEqual((row['step'],row['chunk'],row['active']),(9,63,1))

    def test_audit_joins_all_requests(self):
        def write(path,rows):
            path.parent.mkdir(exist_ok=True)
            path.write_text(''.join(json.dumps(v)+'\n' for v in rows))
        def span(i,step,**v):
            return dict(seq=i,step=step,nvtx=False,start_ns=10*i+1,end_ns=10*i+8,**v)
        k=next(k for k in v.SHARE if k not in v.TRACES|v.PACED)
        for r in range(4):
            write(self.root/'lag'/f'actor{r}.jsonl',
                  [dict(event='update',step=8+i//4,index=i%4,micro=[dict(valid_actions=40)])for i in range(8)])
            write(self.folder/f'actor{r}.jsonl',
                  [span(i,8+i//4,micro=0,update=i%4,last=True,actions=40)for i in range(8)])
            draws=[dict(source=r,epoch=i//64,chunk=i%64,live=dict(physical=1,predict_ns=3))for i in range(1024)]
            write(self.root/'seeded_rollout'/f'rank{r}.jsonl',[dict(step=i,draws=draws)for i in (8,9)])
            events=[span(i,8+i//1024,source=r,wave=(i%1024)//64,chunk=i%64,active=1,predict_ns=3,shadow_ns=0)
                    for i in range(2048)]
            write(self.folder/f'infer{r}.jsonl',events)
        self.assertTrue(c.evidence(self.root,k)['valid'])
        events[-1]['active']=0
        write(self.folder/'infer3.jsonl',events)
        with self.assertRaises(ValueError):c.evidence(self.root,k)

    @unittest.skipUnless(os.getenv('RLINF_UPSTREAM_ROOT'),'server-only source verification')
    def test_built_twice(self):
        src=Path(os.environ['RLINF_UPSTREAM_ROOT'])
        for mode in v.SHARE:
            payload=c.prepare(src,mode)
            self.assertIn(b'python_interpreter_path = _weaver_role(',payload)
            self.assertEqual(payload,c.prepare(src,mode))
