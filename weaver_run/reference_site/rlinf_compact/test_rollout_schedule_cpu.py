"""Real Pipe traffic on CPU. No simulator, CUDA, Ray or queue access."""
from __future__ import annotations

import ast
from contextlib import ExitStack
from copy import deepcopy
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import rollout_schedule as rs


class ReconfigureSubprocEnvWorker:
    def __init__(self, remote):
        self.parent_remote = remote

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(['reconfigure',env_fn_param])
        return self.parent_remote.recv()


class Vector:
    def __init__(self, pipes):
        self.workers = [ReconfigureSubprocEnvWorker(pipe) for pipe in pipes]
        self.is_async = False
        self.closed = False
        self.original_calls = 0

    def _assert_is_not_closed(self):
        if self.closed:
            raise RuntimeError('closed')

    def _wrap_id(self,id):
        return list(range(16)) if id is None else id

    def reconfigure_env_fns(self,env_fns,id=None):
        self.original_calls += 1
        self._assert_is_not_closed()
        for j,i in enumerate(self._wrap_id(id)):
            self.workers[i].reconfigure_env_fn(env_fns[j])


def config(rank=0):
    return [dict(seed=40+rank,bddl_file_name=f'/mock/{i//8}.bddl', index=i) for i in range(16)]


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.ctx = ExitStack()
        self.addCleanup(self.ctx.close)
        self.path = Path(self.ctx.enter_context(TemporaryDirectory())).resolve()
        self.folder = self.path/'compact'
        self.parents, self.children = [], []
        for _ in range(16):
            a,b=mp.Pipe()
            self.ctx.callback(a.close)
            self.ctx.callback(b.close)
            self.parents.append(a)
            self.children.append(b)

    def vector(self,mode,timeout=5):
        class Local(Vector):
            pass
        rs.install(Local,mode,40,self.folder,timeout=timeout)
        return Local(self.parents)

    def records(self,rank=0):
        return [json.loads(line)for line in (self.folder/f'reset{rank}.jsonl').read_text().splitlines()]

    def respond(self, n, block_first=False):
        """Delay child zero until child two has completed, testing rolling refill."""
        seen=[]
        def server():
            for _ in range(n):
                ready=wait(self.children,timeout=3)
                if not ready:
                    return
                pipe=ready[0]
                i=self.children.index(pipe)
                command,cfg=pipe.recv()
                seen.append((i,command,cfg.copy()))
                cfg.pop('seed')
                if not block_first or i!=0:
                    pipe.send(None)
                if block_first and i==2:
                    self.children[0].send(None)
        thread=threading.Thread(target=server,daemon=True)
        thread.start()
        return seen,thread

    def test_two_complete_arms_and_rank_audit(self):
        hashes=[]
        for mode in rs.MODES:
            with self.subTest(mode=mode):
                v=self.vector(mode)
                source=random.getstate()
                seen,thread=self.respond(4*16*16)
                for rank in range(4):
                    cfg=config(rank)
                    untouched=deepcopy(cfg)
                    for _ in range(16):
                        self.assertIsNone(v.reconfigure_env_fns(cfg, list(range(16))))
                    self.assertEqual(cfg,untouched)
                thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(random.getstate(),source)
                self.assertEqual(v.original_calls, 64 if mode=='observe' else 0)
                expect=[(i,'reconfigure',config(rank)[i]) for rank in range(4)
                        for _ in range(16) for i in range(16)]
                self.assertEqual(sorted(seen,key=str),sorted(expect,key=str))
                result=rs.evidence(self.path,[{'step':8}],mode,40)
                self.assertTrue(result['valid'],result['issues'])
                self.assertEqual(result['rank_counts'],[16]*4)
                self.assertEqual(len(result['per_step']),1)
                self.assertEqual(result['per_step'][0]['step'],8)
                self.assertEqual(sum(result['widths'].values()),64)
                hashes.append(result['request_order_sha256'])
                for rank in range(4):
                    for row in self.records(rank):
                        intervals=row['workers']
                        peak=max(sum(w['issued_s']<=x['issued_s']<w['completed_s']
                                     for w in intervals)for x in intervals)
                        self.assertLessEqual(peak,row['width'])
                    (self.folder/f'reset{rank}.jsonl').unlink()
        self.assertTrue(all(hashes[0]==x for x in hashes))

    def test_sliding_refill_does_not_wait_for_slowest_child(self):
        v=self.vector('fixed2')
        seen,thread=self.respond(16,block_first=True)
        v.reconfigure_env_fns(config())
        thread.join(2)
        self.assertEqual(len(seen),16)
        events={x['worker']:x for x in self.records()[0]['workers']}
        self.assertLess(events[1]['completed_s'],events[2]['issued_s'])
        self.assertLess(events[2]['issued_s'],events[0]['completed_s'])

    def test_partial_reset_stays_stock_and_marks_evidence(self):
        v=self.vector('adaptive')
        seen,thread=self.respond(2)
        v.reconfigure_env_fns([config()[i]for i in (4,1)],[4,1])
        thread.join(2)
        self.assertEqual([i for i,_,_ in seen],[4,1])
        self.assertEqual(v.original_calls,1)
        self.assertFalse(self.records()[0]['eligible'])
        result=rs.evidence(self.path,[{'step':1}],'adaptive',40)
        self.assertFalse(result['valid'])
        self.assertEqual(result['rank_counts'],[1,0,0,0])

    def test_unexpected_response_or_eof_disables_reuse(self):
        v=self.vector('fixed2')
        def server():
            self.children[0].recv()
            self.children[0].send(7)
        t=threading.Thread(target=server,daemon=True)
        t.start()
        with self.assertRaisesRegex(RuntimeError,'unexpected'):
            v.reconfigure_env_fns(config())
        t.join(2)
        self.assertFalse(self.children[2].poll())
        self.assertEqual(self.records()[0]['error'],'RuntimeError')
        with self.assertRaisesRegex(RuntimeError,'incomplete'):
            v.reconfigure_env_fns(config())

    def test_ipc_timeout_before_refill(self):
        v=self.vector('fixed2',timeout=.2)
        with self.assertRaises(TimeoutError):
            v.reconfigure_env_fns(config())
        self.assertFalse(self.children[2].poll())
        with self.assertRaises(RuntimeError):
            v.reconfigure_env_fns(config())

    def test_stalled_send_is_bounded(self):
        v=self.vector('fixed4',timeout=.2)
        release=threading.Event()
        try:
            with patch.object(self.parents[0],'send',lambda msg:release.wait(4)):
                started=time.monotonic()
                with self.assertRaises(TimeoutError):
                    v.reconfigure_env_fns(config())
                self.assertLess(time.monotonic()-started,2)
        finally:
            release.set()
        self.assertFalse(self.children[1].poll())

    def test_aliased_or_stale_pipe_and_no_retry(self):
        v=self.vector('fixed4')
        v.workers[1]=v.workers[0]
        with self.assertRaises(ValueError):
            v.reconfigure_env_fns(config())
        self.assertFalse(self.children[0].poll())
        v=self.vector('adaptive')
        self.children[15].send(None)
        with self.assertRaisesRegex(RuntimeError,'nonempty'):
            v.reconfigure_env_fns(config())
        self.assertFalse(self.children[0].poll())

    def test_closed_vector_and_double_activation(self):
        v=self.vector('fixed4')
        v.closed=True
        with self.assertRaisesRegex(RuntimeError,'closed'):
            v.reconfigure_env_fns(config())
        with self.assertRaisesRegex(RuntimeError,'duplicate'):
            rs.install(type(v),'observe',40,self.folder)
        with self.assertRaises(ValueError):
            rs.install(Vector,'unknown',40,self.folder)

    @unittest.skipUnless(os.environ.get('RLINF_UPSTREAM_ROOT'),'requires pinned upstream checkout')
    def test_pinned_worker_wire_protocol(self):
        root=Path(os.environ['RLINF_UPSTREAM_ROOT'])
        rs.preflight(root)
        tree=ast.parse((root/rs.VENV).read_bytes())
        funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_worker']
        for cls,name in [('ReconfigureSubprocEnvWorker','reconfigure_env_fn'),
                         ('ReconfigureSubprocEnv','reconfigure_env_fns')]:
            cl=next(c for c in tree.body if isinstance(c,ast.ClassDef)and c.name==cls)
            funcs.append(next(f for f in cl.body if isinstance(f,ast.FunctionDef)and f.name==name))
        steps=[]
        class Stub:
            def __init__(self,index,**kw):
                self.index=index
                steps.append((index,'create'))
            def close(self):
                steps.append((self.index,'close'))
            def seed(self,value):
                steps.append((self.index,'seed',value))
        ns=dict(import_libero_module=lambda name:SimpleNamespace(OffScreenRenderEnv=Stub))
        exec(compile(ast.Module(funcs,[]),rs.VENV,'exec'),ns)
        worker=type('Worker',(ReconfigureSubprocEnvWorker,),{'reconfigure_env_fn':ns['reconfigure_env_fn']})
        ns['ReconfigureSubprocEnvWorker']=worker
        cls=type('Upstream',(Vector,),{'reconfigure_env_fns':ns['reconfigure_env_fns']})
        rs.install(cls,'fixed4',40,self.folder)
        v=cls(self.parents)
        v.workers=[worker(pipe)for pipe in self.parents]
        threads=[]
        fake_parent=SimpleNamespace(close=lambda:None)
        for j,pipe in enumerate(self.children):
            initial=SimpleNamespace(data=lambda j=j:Stub(j))
            t=threading.Thread(target=ns['_worker'],args=(fake_parent,pipe,initial),daemon=True)
            t.start()
            threads.append(t)
        v.reconfigure_env_fns(config())
        for i,p in enumerate(self.parents):
            self.assertEqual([x[1:]for x in steps if x[0]==i],
                             [('create',),('close',),('create',),('seed',40)])
            p.send(['close',None])
            self.assertIsNone(p.recv())
        for t in threads:
            t.join(1)
            self.assertFalse(t.is_alive())


class WindowTests(unittest.TestCase):
    def test_calibration_adaptation_and_periodic_check(self):
        w=rs.Window()
        self.assertEqual(w.width(),2)
        w.update(2,18)
        self.assertEqual(w.width(),4)
        for i in range(6):
            self.assertEqual(w.width(),4)
            w.update(4,9)
        self.assertEqual(w.width(),2)
        w.update(2,18)
        w.update(4,60)
        self.assertEqual(w.width(),2)
        with self.assertRaises(ValueError):
            w.update(4,float('inf'))

if __name__=='__main__':
    unittest.main()
