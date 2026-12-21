"""Check overlap, physical placement and immutable work across both ABBA blocks."""
from pathlib import Path
import unittest, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from . import interference as m

def rows():
    result=[]
    for p,(tag,a,b)in enumerate(m.PLAN):
        for role in ['actor','infer']:
            for rank in range(4):
                start=(p+1)*10**11+rank*100
                duration=(7 if a and b else 5)*10**9
                item=dict(role=role,rank=rank,phase=tag,device='gpu'+str(rank),start_ns=start,end_ns=start+duration,
                          peak_allocated=9_000_000,peak_reserved=10_000_000,free=1_000_000,total=14_000_000)
                if role=='actor' and a:
                    item['actor']=dict(input_sha256='a'*64,micro_s=[1.0]*a,finite=True)
                if role=='infer' and b:
                    item['infer']=[dict(input_sha256=str(i%4)*64,source_key=str(i%4),seconds=.1,
                            tokens_sha256='b'*64,logp_sha256='c'*64,tokens_match=True,logp_match=True)for i in range(b)]
                result.append(item)
    return result

class TestCalibration(unittest.TestCase):
    def test_raw_job_uses_only_temporary_outputs(self):
        from weaver_run.reference_site import rlinf_compact_control as c
        from weaver_run.reference_site import rlinf_spatial10_queue as q
        from . import terminal
        self.assertEqual(c.INTERFERENCE,m.MODE)
        self.assertEqual(c.MODES[m.MODE],('compact','full_shard'))
        self.assertEqual(c.PROFILE[m.MODE],'fixed4')
        self.assertTrue(terminal.applies(m.MODE))
        self.assertTrue(c.valid_cycles(m.MODE,1))
        self.assertFalse(c.valid_cycles(m.MODE,2))
        self.assertFalse(q.accepts_checkpoint('official-spatial-checkpoint',m.MODE))
        self.assertFalse(c.can_follow(m.MODE))

    def test_eight_peers_share_exact_windows(self):
        def worker(root,role,r):
            def probe(n):
                if role=='actor':
                    time.sleep(.06)
                    return dict(input_sha256='d'*64,finite=True,micro_s=[.01]*n)
                time.sleep(.001)
                return dict(input_sha256='a'*64,source_key=str(n%4),seconds=.001,tokens_match=True,logp_match=True)
            def finish():return dict(peak_allocated=1,peak_reserved=2,free=2,total=5)
            for pause in m._protocol(root,role,r,'gpu'+str(3-r if role=='infer'else r),probe,lambda:None,finish):
                time.sleep(pause)
        with tempfile.TemporaryDirectory()as tmp,ThreadPoolExecutor(max_workers=8)as ex:
            root=Path(tmp).resolve()
            futures=[ex.submit(worker,root/'interference',role,r)for role,r in m.PARTIES]
            errors=[f.exception(timeout=30) for f in futures]
            self.assertFalse(any(errors),repr(errors))
            self.assertEqual(m.evidence(root)['timed_requests'],704)

    def test_report(self):
        report=m.analyze(rows())
        self.assertTrue(report['valid'])
        self.assertAlmostEqual(report['overlap_speedup'],10/7,places=5)
        self.assertEqual(report['token_mismatches'],0)
        self.assertEqual(report['timed_requests'],4*4*44)

    def test_mismatch_recorded(self):
        r=rows()
        next(z for z in r if z['phase']=='E2a' and z['role']=='infer')['infer'][2]['tokens_match']=False
        self.assertEqual(m.analyze(r)['token_mismatches'],1)

    def test_drift_rejected(self):
        for kind in ('device','input','nan','source','finite','time','missing'):
            r=rows()
            a=next(z for z in r if z['phase']=='E2a' and z['role']=='actor')
            i=next(z for z in r if z['phase']=='E2a' and z['role']=='infer')
            if kind=='device':a['device']='other'
            if kind=='input':a['actor']['input_sha256']='c'*64
            if kind=='nan':i['infer'][0]['seconds']=float('nan')
            if kind=='source':i['infer'][3]['source_key']='diff'
            if kind=='finite':a['actor']['finite']=False
            if kind=='time':a['start_ns']+=8*10**9
            if kind=='missing':r.pop()
            with self.assertRaises(ValueError):m.analyze(r)

    def test_runner_patch_anchored(self):
        self.assertEqual(m.patch_runner(m.ANCHOR+m.SINK).count('rollout_handle.wait()'),1)
        with self.assertRaises(ValueError):m.patch_runner(m.ANCHOR*2+m.SINK)
        with self.assertRaises(ValueError):m.patch_runner(m.ANCHOR+'pass')
