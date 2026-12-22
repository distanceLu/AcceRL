"""No GPUs, MPS commands or host credentials are used by this suite."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import static_probe as p


class StaticProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.uuids = ['GPU-%08d-2222-3333-4444-555555555555' % i for i in range(4)]
        self.ready = {}
        self.owned = {}
        self.devices = set()
        for i, (role, rank) in enumerate(p.PEERS):
            self.ready[role,rank] = dict(role=role, rank=rank, pid=i+31, sm_count=78,
                                         device=self.uuids[rank][4:], client_cap='100')
            self.owned[i+131] = (i+31, 1000+i, 'pid:[1234]')
            self.devices.add((i+131, i+31, self.uuids[rank]))

    def check_workers(self):
        return p._workers(self.ready, self.owned, self.devices, self.uuids)

    def test_same_device_and_unique_host_identity(self):
        self.ready['actor',0]['device'] = self.uuids[0].upper()
        rows = self.check_workers()
        self.assertEqual(len(rows),8)
        self.assertEqual({z['gpu_index'] for z in rows}, {4,5,6,7})
        self.assertEqual(len({z['host_pid'] for z in rows}),8)
        self.assertTrue(all(z['sm_count']==78 and z['client_cap_pct']==100 for z in rows))

    def test_mismatch_does_not_open_gate(self):
        for field, value in [('role','infer'), ('pid',32), ('rank',3), ('device',self.uuids[3]),
                             ('device','bad'), ('sm_count',70), ('client_cap','90')]:
            with self.subTest(field=field):
                old = self.ready['actor',0][field]
                self.ready['actor',0][field] = value
                with self.assertRaises(ValueError):
                    self.check_workers()
                self.ready['actor',0][field] = old
        self.devices.add((131,31,self.uuids[1]))
        with self.assertRaises(ValueError):
            self.check_workers()
        self.devices.remove((131,31,self.uuids[1]))
        self.devices.pop()
        with self.assertRaises(ValueError):
            self.check_workers()

    def test_foreign_namespace_or_pid_alias(self):
        self.owned[132] = (32,1001,'pid:[567]')
        with self.assertRaises(ValueError):
            self.check_workers()
        self.owned[132] = (31,1001,'pid:[1234]')
        with self.assertRaises(ValueError):
            self.check_workers()

    def test_only_authorized_pipe_inside_private_bwrap(self):
        prefix = ['bwrap','--unshare-pid','--tmpfs','/dev/shm','python','-Bu']
        env = dict(CUDA_VISIBLE_DEVICES='0,1,2,3',CUDA_DEVICE_ORDER='PCI_BUS_ID')
        pipe = '/dev/shm/leased/pipe'
        actual,inner = p._mount(prefix,env,pipe)
        self.assertEqual(actual[:-7],prefix[:-2])
        self.assertEqual(actual[-7:],['--dir','/dev/shm/leased','--bind',pipe,pipe,'python','-Bu'])
        self.assertEqual(inner['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'],'100')
        self.assertEqual(inner['CUDA_MPS_PIPE_DIRECTORY'],pipe)
        self.assertEqual(inner['WEAVER_STATIC_PROBE'],'1')
        self.assertEqual(len(env),2)
        for bad in [dict(env,CUDA_MPS_PIPE_DIRECTORY='xxx'),dict(env,CUDA_VISIBLE_DEVICES='4,5,6,7')]:
            with self.assertRaises(ValueError):
                p._mount(prefix,bad,pipe)
        with self.assertRaises(ValueError):
            p._mount(['bwrap','--bind','/dev/shm','/dev/shm','python','-Bu'],env,pipe)

    def test_read_only_control_whitelist_and_foreign_server(self):
        commands=[]
        def control(cmd,auth,retries):
            commands.append(cmd)
            return {'get_client_list 17':'131 132','get_server_list':'17',
                    'get_default_active_thread_percentage':'100',
                    'get_active_thread_percentage 17':'100'}[cmd]
        auth={'server':{'pid':17}}
        short=SimpleNamespace(MPS_AUTH=None,control=control,
                              mps_agent=SimpleNamespace(mps_authorization=lambda _:auth))
        self.assertEqual(p._clients(short,auth,[]),{131,132})
        self.assertEqual(len(commands),4)
        for bad in ['get_server_list','get_default_active_thread_percentage','get_active_thread_percentage 17']:
            short.control=lambda cmd,*a:'91' if cmd==bad else control(cmd,*a)
            with self.assertRaises(ValueError):p._clients(short,auth,[])
        short.mps_agent.mps_authorization=lambda _:{}
        with self.assertRaises(ValueError):p._clients(short,auth,[])

    def test_overlap_must_actually_contain_snapshot(self):
        snapshots={}
        for phase in p.CONCURRENT:
            snapshots[phase] = dict(start_ns=101,end_ns=199,workers=self.check_workers())
            for role,rank in p.PEERS:
                (self.root/f'{phase}-{role}-{rank}.json').write_text(json.dumps(
                    dict(role=role,rank=rank,phase=phase,device=self.uuids[rank],start_ns=90,end_ns=210,
                         actor=dict(train_begin_ns=100,train_end_ns=200),
                         infer=[dict(begin_ns=100,finish_ns=200)])))
        p._overlap(self.root,snapshots)
        snapshots[p.CONCURRENT[0]]['end_ns']=201
        with self.assertRaises(ValueError):p._overlap(self.root,snapshots)

    def test_idle_guard_rejects_direct_cuda_or_existing_client(self):
        with patch.object(p,'_clients',return_value={18}):
            with self.assertRaises(ValueError):p._idle(None,{'server':{'pid':17}},[])
        with patch.object(p,'_clients',return_value=set()),patch.object(p,'_apps',return_value={17,18}):
            with self.assertRaises(ValueError):p._idle(None,{'server':{'pid':17}},[])

    def test_query_timeout_rechecks_server_and_requires_fresh_evidence(self):
        expired=p.subprocess.TimeoutExpired(['nvidia-smi'],8)
        retries=[]
        with patch.object(p,'_clients',return_value=set()) as clients,patch.object(
                p,'_apps',side_effect=[expired,{17}]),patch.object(p.time,'sleep'):
            p._idle(None,{'server':{'pid':17}},retries)
            self.assertEqual(clients.call_count,2)
            self.assertEqual(len(retries),1)
        with patch.object(p,'_clients',side_effect=[set(),{18}]),patch.object(
                p,'_apps',side_effect=[expired,{17}]),patch.object(p.time,'sleep'):
            with self.assertRaises(ValueError):p._idle(None,{'server':{'pid':17}},[])
        with patch.object(p,'_clients',return_value=set()),patch.object(
                p,'_apps',side_effect=expired),patch.object(p.time,'sleep'):
            with self.assertRaises(p.subprocess.TimeoutExpired):p._idle(None,{'server':{'pid':17}},[])

    def test_failed_gate_or_missing_probe_is_not_a_measurement(self):
        proc=SimpleNamespace(poll=lambda:0,returncode=0)
        with self.assertRaises(ValueError):
            p._monitor(proc,self.root,None,None,[],1e20)
        self.assertFalse((self.root/'static-approved.flag').exists())

    def test_three_witness_handshake(self):
        # A fake bwrap child cannot start any timed work until the first
        # host receipt exists. No command is executed, even during the gate.
        root=self.root
        for tag in ('warm_train',*p.CONCURRENT):
            for (role,r),row in self.ready.items():
                (root/f'{tag}-{role}-{r}.ready').write_text(json.dumps(row))
        phases=iter((*p.CONCURRENT,None))
        proc=SimpleNamespace(pid=100,returncode=None)
        proc.poll=lambda:proc.returncode
        def wait(timeout):
            self.assertTrue((root/'static-approved.flag').is_file())
            t=next(phases)
            if t:
                (root/(t+'.start')).write_text(json.dumps(dict(start=1)))
                return
            for phase in p.CONCURRENT:
                for (role,r),row in self.ready.items():
                    receipt=dict(row,phase=phase,start_ns=90,end_ns=210,
                                 actor=dict(train_begin_ns=100,train_end_ns=200),
                                 infer=[dict(begin_ns=100,finish_ns=200)])
                    (root/f'{phase}-{role}-{r}.json').write_text(json.dumps(receipt))
            proc.returncode=0
        proc.wait=wait
        with patch.object(p,'_snapshot',side_effect=ValueError('foreign owner')):
            with self.assertRaises(ValueError):p._monitor(proc,root,None,None,[],1e20)
        self.assertFalse((root/'static-approved.flag').exists())
        z=dict(start_ns=101,end_ns=199,workers=self.check_workers())
        with patch.object(p,'_snapshot',return_value=z)as snap,patch.object(p.time,'monotonic_ns',return_value=10**10):
            seen=p._monitor(proc,root,None,None,[],1e20)
        self.assertEqual(snap.call_count,3)
        self.assertEqual(set(seen),{'warm_train',*p.CONCURRENT})

    def test_snapshot_requires_unchanged_pid_birth_and_zero_other_contexts(self):
        auth={'server':{'pid':17}}
        short=SimpleNamespace(mps_agent=SimpleNamespace(GPUS=self.uuids),
                              control=lambda *args:'host clients',
                              clients_by_device=lambda *args:self.devices)
        with patch.object(p,'_clients',return_value=set(self.owned)), \
             patch.object(p,'_birth',side_effect=lambda _,pid,leader:self.owned[pid]) as birth, \
             patch.object(p,'_apps',return_value={17}) as apps:
            self.assertEqual(len(p._snapshot(short,auth,[],7,self.ready)['workers']),8)
            apps.return_value={17,2000}
            with self.assertRaises(ValueError):p._snapshot(short,auth,[],7,self.ready)
            apps.return_value={17}
            birth.side_effect=[self.owned[v] for v in set(self.owned)]+[(31,9999,'pid:[1234]')]
            with self.assertRaises(ValueError):p._snapshot(short,auth,[],7,self.ready)

    def test_drain_waits_for_exact_witnesses_and_two_empty_reads(self):
        import subprocess
        auth={'server':{'pid':17}}
        proof={'a':dict(workers=self.check_workers())}
        short=SimpleNamespace(mps_agent=SimpleNamespace(identity=lambda pid:dict(uid=1004,birth_ticks=1000)))
        retries=[]
        with patch.object(p,'_clients',side_effect=[{131},set(),set(),set(),set()]),patch.object(
                p,'_apps',side_effect=[{17,131},subprocess.TimeoutExpired('apps',8),{17,131},{17},{17}]),patch.object(
                p.time,'sleep'),patch.object(p.os,'getuid',return_value=1004,create=True):
            result=p._drain(short,auth,retries,proof,1e20)
        self.assertEqual((result['reads'],result['quiet']),(5,2))
        self.assertTrue(any(x['reason']=='query_timeout' for x in retries))

    def test_drain_rejects_foreign_reused_or_lingering(self):
        short=SimpleNamespace(mps_agent=SimpleNamespace(identity=lambda pid:dict(uid=1004,birth_ticks=222)))
        auth={'server':{'pid':17}}
        proof={'a':dict(workers=self.check_workers())}
        for clients,apps in [({722},{17}),(set(),{722}),({131},{17})]:
            with patch.object(p,'_clients',return_value=clients),patch.object(p,'_apps',return_value=apps),patch.object(
                    p.os,'getuid',return_value=1004,create=True),self.assertRaises(ValueError):
                p._drain(short,auth,[],proof,1e20)
        short.mps_agent.identity=lambda pid:None
        with patch.object(p,'_clients',return_value={131}),patch.object(p,'_apps',return_value={17}),patch.object(
                p.time,'sleep'),patch.object(p.time,'monotonic',side_effect=[0,1,2,151,152]),self.assertRaises(TimeoutError):
            p._drain(short,auth,[],proof,120)

    def test_no_physical_gpu_zero_to_three_query(self):
        def query(argv):
            self.assertIn('--id='+','.join(self.uuids),argv)
            return '100, '+self.uuids[0]+'\n'
        short=SimpleNamespace(mps_agent=SimpleNamespace(query=query,GPUS=self.uuids))
        self.assertEqual(p._apps(short),{100})
        short.mps_agent.query=lambda argv:'200, GPU-other\n'
        with self.assertRaises(ValueError):p._apps(short)
