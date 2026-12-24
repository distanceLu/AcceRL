"""Physical progress must not alter the logical GRPO data schedule."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import interleave, pace, slack, variants


class BankControl(TestCase):
    def test_pair_and_plain_request_position(self):
        # Bank 0, chunk 0, bank 1, chunk 0, then bank 0, chunk 1.
        self.assertTrue(hasattr(pace, 'position'))
        for i,(wave,chunk) in enumerate(interleave.plan()):
            self.assertEqual(pace.position(wave, chunk, paired=True), i)
            self.assertEqual(pace.position(wave, chunk), wave*64+chunk)
        for wave,chunk in ((16,0), (1,64), (0,-1), (-1,4)):
            with self.assertRaises(ValueError):
                pace.position(wave,chunk,paired=True)

    def test_progress_with_two_banks_is_monotonic(self):
        self.assertTrue(hasattr(pace, 'position'))
        with TemporaryDirectory() as tmp:
            feedback=pace.Feedback(Path(tmp),0,paired=True)
            now=0
            for i,(wave,chunk) in enumerate(interleave.plan()):
                now+=1 if wave%2==0 else 3
                feedback.finish(dict(wave=wave,chunk=chunk,step=8,seq=i,end_ns=now))
            self.assertEqual(len(feedback.price),129)
            self.assertAlmostEqual(pace.fraction(feedback.price,1),1/2048)
            self.assertAlmostEqual(pace.fraction(feedback.price,2),1/512)
            self.assertAlmostEqual(pace.fraction(feedback.price,128),1/8)
            self.assertEqual(pace.fraction(feedback.price,1024),1.)
            with self.assertRaises(ValueError):
                feedback.finish(dict(wave=1,chunk=0,step=9,seq=1024,end_ns=now+1))
            for i,(wave,chunk) in enumerate(interleave.plan()[:4]):
                val,gate=feedback.run(wave,chunk,7,lambda:42)
                self.assertEqual(val,42)
                self.assertEqual(gate['selected'],78)
                self.assertEqual(gate['own'],pace.fraction(feedback.price,i))
                feedback.finish(dict(wave=wave,chunk=chunk,step=9,seq=1024+i,end_ns=now+i+1))
            self.assertEqual(pace._get(Path(tmp),'infer',0)['seq'],4)

    def test_predicted_cost_follows_physical_request_order(self):
        self.assertTrue(hasattr(pace,'position'))
        plan=slack.route(401)
        earlier=[[[8*(1+(i+r)%9)]*8 for i in range(32)]for r in range(4)]
        plain,rows=slack.fit(earlier,plan,0.3,0.1)
        pair,other=slack.fit(earlier,plan,0.3,0.1,paired=True)
        self.assertEqual(rows,other)
        for r in range(4):
            self.assertAlmostEqual(plain[r][0],pair[r][0])
            self.assertEqual(pair[r][-1],0.)
            for i,(w,c) in enumerate(interleave.plan()):
                j=64*w+c
                self.assertAlmostEqual(plain[r][j]-plain[r][j+1],pair[r][i]-pair[r][i+1])

    def test_controls_have_equal_actor_semantics(self):
        base='spatial10-seed-prefetch4-mps-live-balance-interleave-'
        for suffix in ('a100i100','green-slack','green-turn'):
            mode=base+suffix+'-sgo-export'
            self.assertIn(mode,variants.EXPORT)
            self.assertIn(mode,variants.INTERLEAVE)
            self.assertIn(mode,variants.MPS)
            self.assertEqual(variants.protocol(mode),variants.PREFETCH)
            self.assertEqual(variants.SHARE[mode],(100,100))
            self.assertEqual(variants.sharding(mode),'shard_grad_op')
            self.assertNotIn(mode,variants.REDIRECT)
            self.assertEqual(mode in variants.PACED,suffix!='a100i100')
            self.assertEqual(mode in variants.ACTIVE_FEEDBACK,suffix=='green-turn')
            self.assertNotIn(mode,variants.SERIES)
        serial='spatial10-seed-delay4-live-balance-interleave-sgo-export'
        self.assertIn(serial,variants.INTERLEAVE)
        self.assertEqual(variants.protocol(serial),variants.DELAY)
        self.assertEqual(variants.sharding(serial),'shard_grad_op')
        self.assertNotIn(serial,variants.MPS)
