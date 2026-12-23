"""Only CPU logic and synthetic clocks. No CUDA driver or service required."""
import ctypes
from pathlib import Path
from types import SimpleNamespace as S
from unittest import TestCase
from unittest.mock import patch

from . import pace as p, variants


class Policy(TestCase):
    def test_margins(self):
        self.assertEqual(p.choose(0,.5,.5,35),78)
        self.assertEqual(p.choose(3,.5,.5,0),78)
        self.assertEqual(p.choose(3,-.1,0,35),78)
        self.assertEqual(p.choose(3,-.1,.02,35),24)
        self.assertEqual(p.choose(4,-.1,.01,35),78)
        self.assertEqual(p.choose(4,-.1,.02,35),48)
        self.assertEqual(p.choose(16,.02,.0,35),48)
        with self.assertRaises(ValueError):p.choose(17,0,0,35)
        self.assertEqual(variants.SHARE[variants.PACE],(100,100))
        self.assertIn(variants.PACE,variants.EXPORT)
        self.assertNotIn(variants.PACE,variants.SERIES)

    def test_descriptor(self):
        def ctx(st,ptr):
            ctypes.cast(ptr,ctypes.POINTER(ctypes.c_void_p))[0]=ctypes.c_void_p(123)
            return 0
        def desc(gr,ptr,kind):
            x=ctypes.cast(ptr,ctypes.POINTER(p.Resource))[0]
            x.kind=kind.value
            x.count=24
            return 0
        driver=S(cuStreamGetGreenCtx=ctx,cuGreenCtxGetDevResource=desc)
        self.assertEqual(p.bound_sms(driver,S(cuda_stream=55)),24)
        with self.assertRaises(ValueError):p.bound_sms(driver,S(cuda_stream=0))
        driver.cuStreamGetGreenCtx=lambda *a:0
        with self.assertRaises(ValueError):p.bound_sms(driver,S(cuda_stream=55))

    def test_d8_curve(self):
        price=p.prices(list(range(1024)))
        self.assertEqual(price,[i/64 for i in range(65)])
        self.assertEqual([p.fraction(price,i)for i in (0,63,64,1024)],[0,63/1024,1/16,1])
        with self.assertRaises(ValueError):p.prices(list(range(1023)))
        with self.assertRaises(ValueError):p.prices([1]*1024)

    def test_replay(self):
        def value():return 91
        class Lanes:
            def run(self,sm,f):return f(),sm
        files={};stamps={}
        root=Path('/cpu-only')
        def write(root,role,r,item):stamps[role,r]=item
        def read(root,role,r):return stamps.get((role,r))
        def events(path):return files[path.name]
        def clock():
            nonlocal now
            now+=100
            return now
        now=0
        workers=[p.Feedback(root,r)for r in range(4)]
        recs=[S(output=root/'output',index=0,rank=r)for r in range(4)]
        for r in range(4):
            files[f'actor{r}.jsonl']=[]
            data=files[f'infer{r}.jsonl']=[]
            for j in range(1024):
                row=dict(step=8,wave=j//64,chunk=j%64,seq=j,end_ns=j+1)
                workers[r].finish(row)
                data.append(row)
        with (patch.object(p,'Streams',Lanes),patch.object(p,'_get',read),
              patch.object(p,'_emit',write),patch.object(p.time,'monotonic_ns',clock)):
            now=10_000
            # Actor falls behind first, then overtakes. Both the cap
            # decisions and the return to the ordinary stream must occur.
            begins=list(range(0,672,42))+list(range(672,864,12))
            for i in range(1024):
                if i in begins:
                    j=begins.index(i)
                    for r in range(4):
                        recs[r].index=j
                        obs=p.actor(recs[r],j//8,j%8,8)
                        files[f'actor{r}.jsonl'].append(dict(step=8,seq=j,update=j//8,micro=j%8,
                                                              publish=obs,start_ns=clock()))
                if i==864:
                    for rec in recs:
                        rec.index=32
                        p.actor(rec,3,8,8)
                for r,w in enumerate(workers):
                    start=clock()
                    active=2 if i%2 else 12
                    result,gate=w.run(i//64,i%64,active,value)
                    self.assertEqual(result,91)
                    end=clock()
                    item=dict(step=9,seq=i+1024,wave=i//64,chunk=i%64,active=active,source=r,
                              gate=gate,start_ns=start,end_ns=end,predict_ns=end-start)
                    files[f'infer{r}.jsonl'].append(item)
                    workers[r].finish(item)
                    if i>=864:self.assertEqual(gate['selected'],78)
            # Stale observations must never keep a stream throttled.
            now+=p.MAX_AGE+1
            _,record=workers[0].run(15,63,1,value)
            self.assertIsNone(record['actor'])
            self.assertEqual(record['selected'],78)
        report=p.verify(root,events)
        self.assertTrue(report['valid'])
        self.assertTrue(all(set(x['decisions'])=={'24','48','78'}for x in report['ranks']))
        row=files['infer3.jsonl'][1222]['gate']
        old=row['bound']
        row['bound']=0
        with self.assertRaises(ValueError):p.verify(root,events)
        row['bound']=old
        row['peers'][0]=dict(row['peers'][0],stamp=row['stamp']+1)
        with self.assertRaises(ValueError):p.verify(root,events)
