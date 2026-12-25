"""FSDP peer progress must be causal, auditable and advisory, never a barrier."""
from pathlib import Path
import unittest
from unittest.mock import patch
from . import actor_lane as lane,pace,variants as v


def peer(idx,stamp=900,u=1,n=32):
    return dict(stamp=stamp,seq=u*n+idx,progress=(u+idx/n)/4,n=n,actor_sms=78)


def local(flag=True,remaining=3.):
    return dict(inner=True,stamp=1000,request=flag,selected=56 if flag else 78,
                peer=dict(seq=10,stamp=900),remaining_s=remaining,ahead_micro=3. if flag else -1.)


class Team(unittest.TestCase):
    def test_admission(self):
        name='spatial10-seed-prefetch4-mps-live-balance-interleave-green-turn-skew-sgo-export'
        self.assertEqual(v.PAIR_SKEW,name)
        self.assertEqual(v.SHARE[name],(100,100))
        self.assertIn(name,v.PAIR_MPS&v.ACTOR_LANES&v.PACED&v.ACTIVE_FEEDBACK&v.FORECAST&v.LIVE&v.BALANCE)
        self.assertIn(name,v.EXPORT);self.assertIn(name,v.INTERLEAVE)
        self.assertNotIn(name,v.TRACES|set(v.REDIRECT))
        self.assertEqual(v.sharding(name),'shard_grad_op')
        self.assertEqual(v.protocol(name),v.PREFETCH)
        self.assertEqual(v.PRESSURE_MODES,{v.PAIR_RECLAIM,name})
        for kw in (dict(apply=False),dict(apply=True,paired=True),dict(apply=True,reclaim=True)):
            with self.assertRaises(ValueError):lane.Control(None,None,0,skew=True,**kw)

    def test_two_other_ranks_and_two_micros(self):
        for pos,expected in [([2,3,0],78),([1,1,1],56),([7,-1,-2],56),([0,2,2],78)]:
            proposal=local()
            y=lane.coordinate(proposal,1,9,32,[peer(9+d)for d in pos])
            self.assertEqual(y['selected'],expected)
            self.assertTrue(proposal['request'])
            self.assertEqual(y['team']['gaps'],pos)
            self.assertEqual(y['request'],expected==56)
        others=[peer(7),peer(6),None]
        y=lane.coordinate(local(False),1,9,32,others)
        self.assertTrue(y['request'])
        self.assertFalse(y['team']['base'])
        self.assertEqual(y['selected'],56)
        self.assertFalse(lane.coordinate(local(False),1,9,32,[peer(8),peer(7),None])['request'])

    def test_ignore_old_or_unrelated_snapshots_and_protect_boundaries(self):
        for x in [None,peer(14,stamp=1000-pace.MAX_AGE-1),peer(14,u=0),peer(14,n=31),
                  dict(n=0,progress=1.,seq=12,stamp=980)]:
            a=lane.coordinate(local(),1,9,32,[peer(16),x,None])
            self.assertTrue(a['request']);self.assertIsNone(a['team']['gaps'][1])
        for t in (None,0.):
            self.assertFalse(lane.coordinate(local(False,t),1,9,32,[peer(2)]*3)['request'])
        for r,u,i,n,snap in [(dict(local(),inner=False),1,1,32,[None]*3),(local(),1,0,32,[None]*3),
                           (local(),1,31,32,[None]*3),(local(),0,7,32,[None]*2),
                           (local(),1,9,32,[peer(9,stamp=1001),None,None])]:
            with self.assertRaises(ValueError):lane.coordinate(r,u,i,n,snap)

    def test_only_inner_uses_remote_progress_no_wait(self):
        c=object.__new__(lane.Control)
        c.root=Path('.');c.rank=1;c.fixed=False;c.skew=True;c.apply=True;c.prior=False
        c.curves=[[1024.-i for i in range(1025)]]*4;c.model_key='mock';c.preparation_ns=15
        calls=[]
        def read(_,role,r):
            calls.append((role,r))
            return peer(15)if role=='actor'else dict(seq=1,stamp=990)
        with patch.object(pace,'_get',side_effect=read),patch.object(lane.time,'monotonic_ns',return_value=1000):
            for s,m in ((8,0),(8,31),(9,5)):
                z=c.choose(s,1,m,32)['rule']
                self.assertNotIn('team',z);self.assertEqual(z['selected'],78)
            self.assertFalse(calls)
            decision=c.choose(8,1,9,32)['rule']
            self.assertEqual(calls,[('infer',1),('actor',0),('actor',2),('actor',3)])
            self.assertEqual(decision['selected'],78)
            self.assertTrue(decision['team']['base'])
            self.assertFalse(c.prior)

    def test_replay_requires_authentic_other_rank_publications(self):
        published=[{peer(r)['seq']:peer(r)}for r in range(4)]
        peers=[peer(0),peer(2),peer(3)]
        lane.check_team(peers,published,1,1000)
        for invalid in ([peers[2],peers[1],peers[0]],peers[:-1],
                        [dict(peers[0],progress=.125),None,None],[peer(1),None,None],
                        [None,peer(2,stamp=1001),None]):
            with self.assertRaises(ValueError):lane.check_team(invalid,published,1,1000)
