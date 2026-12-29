"""Long-run resource adaptation uses past measurements and today's actual update size."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import variants as v,slack,pace
from . import horizon as h


class HorizonTests(unittest.TestCase):
    def test_aligned_windows_and_programs(self):
        self.assertEqual(v.SPAN_DYNAMIC,{v.SPAN_REACTIVE,v.SPAN_BUDGET,v.SPAN_REFRESH3,v.SPAN_ADAPTIVE,v.SPAN_ADAPTIVE_ROWS,v.SPAN_REACTIVE_ROWS,v.GIPO_REACTIVE,v.GIPO_ORIGINAL})
        for mode in sorted(v.SPAN_DYNAMIC):
            self.assertIn(mode,v.SPAN_SHARED & v.PAIR_MPS & v.SPAN)
            self.assertIn(mode,v.SERIES)
            self.assertIn(mode,v.EXPORT)
            self.assertEqual(v.sharding(mode),'shard_grad_op')
            self.assertEqual(v.protocol(mode),{v.SPAN_REFRESH3:v.REFRESH3,v.SPAN_ADAPTIVE:v.ADAPTIVE,
                                               v.SPAN_ADAPTIVE_ROWS:v.ADAPTIVE}.get(mode,v.PREFETCH))
            self.assertNotIn(mode,v.PACED|v.END_FRAME|set(v.REDIRECT))
            self.assertEqual(v.SHARE[mode],(100,100))
        for n in range(9,14):
            p=h.plan(401,n)
            self.assertEqual([len(a)for a in p],[64]*4)
            if n==9:self.assertEqual(p,slack.route(401))
            if n>9:
                for a,b in zip(prev,p):
                    self.assertEqual(a[32:],b[:32])
            prev=p
        for step in (8,14):
            with self.assertRaises(ValueError):h.plan(401,step)

    def test_heavy_training_yields_less_and_can_reverse(self):
        observation=dict(micros=140,eligible=132,limited=40.,actor_s=1800.,rollout_s=1800.,
                         cost78_s=10.,cost56_s=17.,reference_s=1000.)
        z=h.budget(observation,1000.,[35])
        self.assertEqual(z['estimated_micros'],140)
        self.assertAlmostEqual(z['fraction'],40/132)
        self.assertLess(h.budget(observation,1000.,[40])['fraction'],z['fraction'])
        self.assertGreater(h.budget(observation,1000.,[30])['fraction'],z['fraction'])
        self.assertEqual(h.budget(observation,650.,[40])['fraction'],0.)
        self.assertEqual(h.budget(observation,2000.,[30])['fraction'],1.)
        self.assertEqual(h.budget(observation,1000.,[40,28])['estimated_micros'],124)
        self.assertEqual(h.budget(observation,1000.,[35,33,30,33])['estimated_micros'],131)
        self.assertIsNone(h.budget(None,1000.,[35]))
        self.assertIsNone(h.budget(dict(observation,cost56_s=None),1000.,[35]))
        self.assertIsNone(h.budget(dict(observation,cost78_s=17.),1000.,[35]))
        self.assertIsNone(h.budget(observation,1000.,[1]))
        with self.assertRaises(ValueError):h.budget(observation,1000.,[20]*5)

    def test_causal_credit_hysteresis_and_hard_release(self):
        base=dict(inner=True,remaining_s=300.,ahead_micro=.2,selected=78,request=False)
        self.assertEqual(h.allocate(base,None,False,0),base)
        self.assertTrue(h.allocate(base,.50,False,2)['request'])
        self.assertTrue(h.allocate(base,.50,True,0)['request'])
        self.assertFalse(h.allocate(base,.50,True,-2)['request'])
        self.assertFalse(h.allocate(dict(base,ahead_micro=-4.),.90,True,30)['request'])
        self.assertTrue(h.allocate(dict(base,request=True,selected=56,ahead_micro=4.),.1,False,-30)['request'])
        for row in (dict(base,inner=False),dict(base,remaining_s=None,ahead_micro=None),
                    dict(base,remaining_s=0.,ahead_micro=0.)):
            self.assertFalse(h.allocate(row,.9,True,30)['request'])
        self.assertFalse(base['request'])

    def test_isolated_folder_and_no_signal_crossing(self):
        with TemporaryDirectory()as tmp:
            root=Path(tmp).resolve()
            a=h.window(root,9);b=h.window(root,10)
            self.assertNotEqual(a,b)
            pace._emit(a,'infer',0,dict(seq=1024,stamp=100))
            self.assertIsNone(pace._get(b,'infer',0))
            self.assertEqual(pace._get(a,'infer',0)['seq'],1024)
            with self.assertRaises(ValueError):h.window(root,14)

    def test_per_update_credit_and_no_plan_on_first_or_drain(self):
        model=dict(micros=140,eligible=132,limited=40.,actor_s=1800.,rollout_s=1800.,
                   cost78_s=10.,cost56_s=17.,reference_s=1000.)
        curves=[[1024-i for i in range(1025)]]*4
        for enabled in (False,True):
            control=h.Rules(0,curves,model,enabled)
            found=0
            for u,n in enumerate((35,34,36,32)):
                for i in range(n):
                    stamp=1000+(u*100+i)*10
                    inner=0<i<n-1
                    seq=round((u+i/n)*256)
                    peer=dict(seq=max(1,seq),stamp=stamp-1)if inner else None
                    rule=control.choose(u,i,n,peer,stamp)
                    self.assertEqual(rule['inner'],inner)
                    if not inner:self.assertEqual(rule['selected'],78)
                    if inner and enabled:self.assertIn('credit',rule)
                    if not enabled:self.assertNotIn('credit',rule)
                    found+=int(rule['selected']==56)
            self.assertEqual(len(control.estimates),4)
            self.assertEqual(found>0,enabled)
            self.assertEqual(control.lent,found)
            self.assertEqual(control.seen,129)
            self.assertFalse(control.prior)
        with self.assertRaises(ValueError):h.Rules(0,curves,None,True).choose(2,0,32,None,16)
        self.assertFalse(h.drain(3,31,32,999)['request'])

    def test_step_scoped_infer_progress(self):
        with TemporaryDirectory()as tmp:
            root=Path(tmp).resolve()
            with patch.object(pace,'Streams',return_value=type('Probe',(),{'streams':{24:None,48:None}})()):
                fb=h.Rollout(root,0,401,13)
            for i in range(1024):
                a=(i//128)*2+i%2
                fb.finish(dict(step=8,seq=i,wave=a,chunk=(i//2)%64,end_ns=1000+i*10))
            self.assertEqual(len(fb.price),129)
            for s in (9,10):
                for i in range(1024):
                    fb.finish(dict(step=s,seq=(s-8)*1024+i,wave=(i//128)*2+i%2,
                                   chunk=(i//2)%64,end_ns=1000+((s-8)*1024+i)*10))
                self.assertEqual(pace._get(h.window(root,s),'infer',0)['seq'],1024)
            with self.assertRaises(ValueError):
                fb.finish(dict(step=10,seq=3072,wave=0,chunk=0,end_ns=52000))
