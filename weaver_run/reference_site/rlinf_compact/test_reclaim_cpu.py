"""Pressure relief is only allowed at a real two-bank A8 stream transition."""
from unittest import TestCase
from . import actor_lane as lane, variants as v
GIB=1<<30


class Guard(TestCase):
    def test_shared_eligible_geometry_and_parent_stream(self):
        mode='spatial10-seed-prefetch4-mps-live-balance-interleave-green-turn-reclaim-sgo-export'
        self.assertIn(mode,v.EXPORT)
        self.assertIn(mode,v.INTERLEAVE)
        self.assertIn(mode,v.ACTIVE_FEEDBACK)
        self.assertNotIn(mode,v.REDIRECT)
        self.assertEqual(v.SHARE[mode],(100,100))
        self.assertEqual(v.protocol(mode),v.PREFETCH)
        self.assertEqual(v.sharding(mode),'shard_grad_op')
        self.assertEqual(v.EXPORT[mode],v.EXPORT[v.PAIR_TURN])

    def test_never_release_on_steady_width_or_outside_the_overlap(self):
        # In the 401 trace, entering 56 SM first grew reserved memory from
        # 65 to 90 GiB, whereas recorded live allocation stayed near 39.
        self.assertTrue(hasattr(lane,'should_reclaim'))
        for a,b in ((78,56),(56,78)):
            self.assertTrue(lane.should_reclaim(8,a,b,65*GIB,39*GIB,27*GIB))
            self.assertTrue(lane.should_reclaim(8,a,b,94*GIB,39*GIB,2*GIB))
            self.assertFalse(lane.should_reclaim(8,a,b,65*GIB,39*GIB,42*GIB))
            self.assertFalse(lane.should_reclaim(8,a,b,50*GIB,39*GIB,0))
            self.assertFalse(lane.should_reclaim(9,a,b,94*GIB,39*GIB,0))
            self.assertFalse(lane.should_reclaim(8,a,a,94*GIB,39*GIB,0))
        with self.assertRaises(ValueError):lane.should_reclaim(8,56,78,5,6,7)
        with self.assertRaises(ValueError):lane.should_reclaim(8,56,24,50,4,7)

    def test_switch_releases_only_idle_blocks_and_respects_capture(self):
        # A deterministic stand-in for the CUDA allocator, including a
        # non-releasable split block. No GPU is needed for this test.
        class Allocator:
            held=65*GIB
            live=39*GIB
            capturing=False
            def current_device(self):return 3
            def is_current_stream_capturing(self):return self.capturing
            def memory_allocated(self,device):return self.live
            def memory_reserved(self,device):return self.held
            def mem_get_info(self,device):return 20*GIB,140*GIB
            def empty_cache(self):self.held=self.live+6*GIB
        device=Allocator()
        self.assertIsNone(lane.transition(device,3,8,56,56))
        self.assertIsNone(lane.transition(device,3,9,56,78))
        device.capturing=True
        with self.assertRaises(ValueError):lane.transition(device,3,8,56,78)
        device.capturing=False
        with self.assertRaises(ValueError):lane.transition(device,2,8,56,78)
        log=lane.transition(device,3,8,56,78)
        self.assertEqual(lane.check_reclaim(log,8,56,78,10**9),20*GIB)
        unchanged=lane.transition(device,3,8,78,56)
        self.assertFalse(unchanged['reclaimed'])
        self.assertEqual(lane.check_reclaim(unchanged,8,78,56,10**9),0)

    def test_replay_rejects_release_during_wrong_phase_or_live_bytes_change(self):
        self.assertTrue(hasattr(lane,'check_reclaim'))
        event=dict(previous=78,selected=56,reserved=65*GIB,allocated=39*GIB,free=20*GIB,
                   after_reserved=45*GIB,after_allocated=39*GIB,reclaimed=True,elapsed_ns=25)
        self.assertEqual(lane.check_reclaim(event,8,78,56,40),20*GIB)
        for bad in (dict(previous=56),dict(reclaimed=False),dict(elapsed_ns=45),
                    dict(after_allocated=34*GIB),dict(free=60*GIB),dict(after_reserved=20*GIB)):
            with self.assertRaises(ValueError):
                lane.check_reclaim(dict(event,**bad),8,78,56,40)
        with self.assertRaises(ValueError):lane.check_reclaim(event,9,78,56,40)
        with self.assertRaises(ValueError):lane.check_reclaim(None,8,78,56,40)
        self.assertEqual(lane.check_reclaim(None,8,78,78,40),0)
