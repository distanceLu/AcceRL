"""Exercise admission fences and transport with CPU data, never a GPU."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import freshness as g, horizon, joint_mps as m, lag_runner as run, variants as v
from .test_lag_runner_cpu import scenario


def history(*items):
    return [dict(step=i,stale=stale,first=dict(clip_fraction=a),last=dict(clip_fraction=b))
            for i,(stale,a,b) in enumerate(items,8)]


def mark(root, windows):
    (root/'admission').mkdir()
    for d in range(9,14):
        g._marker(root,d).write_text(json.dumps(dict(rule=g.RULE,data_step=d,admit=d in windows)))


def put_updates(work, plan, end=11):
    (work/'lag').mkdir()
    for r in range(4):
        with (work/'lag'/f'actor{r}.jsonl').open('w') as f:
            for s in range(8,end+1):
                for i in range(4):
                    a=4*(s-1)+i
                    x=dict(event='update',mode=v.ADAPTIVE,role='actor',rank=r,step=s,index=i,
                           actor_version=s-1,behavior_version=s-1-int(plan.get(str(s),False)),
                           adam_before=a,adam_after=a+1,
                           micro=[dict(valid_actions=r+1,approx_kl=.01*i,clip_fraction=.1*r),
                                  dict(valid_actions=0,approx_kl=1.,clip_fraction=1.)])
                    f.write(json.dumps(x)+'\n')
            # Cold reads of any data after the seal must fail.
            f.write('{"event":"update","invalid":')


class Decisions(unittest.TestCase):
    def test_proxy_and_direction(self):
        self.assertTrue(g.decide(9,False,[],100,100)['admit'])
        h=history((False,0,.055),(True,.04,.06),(True,.055,.07))
        x=g.decide(12,True,h,100,100)
        self.assertAlmostEqual(x['threshold'],.1)
        self.assertAlmostEqual(x['predicted_clip'],.085)
        self.assertTrue(x['admit'])
        # Exactly the same quality history, but little overlap to recover.
        self.assertFalse(g.decide(12,True,h,10,100)['admit'])
        self.assertFalse(g.decide(12,True,h,100,10)['admit'])
        self.assertFalse(g.decide(12,True,h,100,100,recoverable=0)['admit'])
        self.assertEqual(g.decide(12,False,h,100,100)['predicted_clip'],.055)
        h[-1]['first']['clip_fraction']=.7
        self.assertEqual(g.decide(12,True,h,100,100)['predicted_clip'],1.)
        self.assertFalse(g.decide(12,True,h,100,100)['admit'])
        h[-1]['first']['clip_fraction']=.01
        self.assertAlmostEqual(g.decide(12,True,h,100,100)['predicted_clip'],.07)
        for bad in (h[:2],h+[h[-1]],h[::-1]):
            with self.assertRaises(ValueError):g.decide(12,True,bad,100,100)
        for cost in (-1,float('nan'),float('inf'),0):
            with self.assertRaises(ValueError):g.decide(12,True,h,cost,100)
        for bad in (None,{},dict(a=True),{'9':1},{'9':False}):
            with self.assertRaises(ValueError):run.fresh(v.ADAPTIVE,9,bad)

    def test_feedback_uses_only_prior_shared_span(self):
        h=history((False,0,.06),(True,.08,.09))
        for elapsed,credit in ((100,.20),(180,.20),(190,.10),(200,0.),(240,0.)):
            got=g.measured_credit(100,100,elapsed)
            self.assertAlmostEqual(got,credit)
            self.assertEqual(g.decide(11,True,h,100,100,recoverable=got)['admit'],elapsed<=180)
        for bad in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):g.measured_credit(100,100,bad)
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            folder=root/'lag_runner';folder.mkdir()
            for role,s in (('actor',8),('worker',9)):
                for r in range(4):
                    data=dict(step=s,rank=r,role=role,mode=v.ADAPTIVE,version=7,
                              start_ns=1_000_000_000+r,end_ns=191_000_000_000-r)
                    (folder/f'{role}-{r}-{s}.json').write_text(json.dumps(data))
            with patch.object(g,'_load_cost',return_value=(123,'fixed',100,100)) as probe:
                z=g._previous(root,401,10,v.ADAPTIVE)
                probe.assert_called_once_with(root,401,9)
                self.assertEqual((z['elapsed_s'],z['credit']),(190.,.10))
                data['version']=8
                (folder/'worker-3-9.json').write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'unsealed peer'):
                    g._previous(root,401,10,v.ADAPTIVE)

    def test_partial_history_not_consumed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            plan={'9':True,'10':False,'11':True,'12':True}
            put_updates(root,plan)
            # rank-weighted .15 would be wrong. Padded rows are never tokens.
            data,key=g._signals(root,13,plan,v.ADAPTIVE)
            self.assertEqual([x['stale'] for x in data],[False,True,False,True])
            self.assertAlmostEqual(data[-1]['first']['clip_fraction'],.20)
            self.assertEqual(data[-1]['last']['valid_tokens'],70)
            p=root/'lag/actor2.jsonl'
            rows=p.read_text().splitlines()
            x=json.loads(rows[-2])
            x['adam_after']+=1
            p.write_text('\n'.join(rows[:-2]+[json.dumps(x)])+'\n')
            with self.assertRaisesRegex(ValueError,'unsealed'):g._signals(root,13,plan,v.ADAPTIVE)
            self.assertEqual(len(g._signals(root,12,plan,v.ADAPTIVE)[0]),3)
            p.write_text('\n'.join(rows[:-2])+'\n')
            with self.assertRaisesRegex(ValueError,'incomplete'):g._signals(root,13,plan,v.ADAPTIVE)
            self.assertEqual(len(key),64)

    def test_every_bounded_driver_pattern(self):
        for flags in product((False,True),repeat=4):
            windows={9}|{i for i,flag in enumerate(flags,10) if flag}
            def fake(work,seed,d,prior):
                self.assertEqual(set(prior),set(map(str,range(9,d))))
                return dict(rule=g.RULE,seed=seed,data_step=d,admit=d in windows)
            with self.subTest(windows=windows),TemporaryDirectory() as tmp, \
                    ThreadPoolExecutor(max_workers=12) as pool,patch.object(g,'forecast',fake):
                root=Path(tmp).resolve()
                r=scenario(root,pool,v.ADAPTIVE,end=13,series=True,actor_first=flags[0],windows=windows)
                r.run()
                rep=run.evidence(root,v.ADAPTIVE,series_end=13,seed=401)
                self.assertTrue(rep['valid'],rep['errors'])
                versions=[d-1-int(d in windows) for d in range(8,14)]
                self.assertEqual(r.received,[[a]*4 for a in versions])
                self.assertEqual(r.saves,[9,11,13])
                self.assertEqual(r.syncs,sorted(set(versions)))
                self.assertEqual([w['rollout_step'] for w in rep['windows']
                                  if w['all_peers_overlap_s']>0],sorted(windows))
                self.assertFalse(run.evidence(root,v.ADAPTIVE,series_end=13,seed=402)['valid'])
                with self.assertRaises(FileExistsError):g.publish(root,401,9,{})
                p=root/'lag_runner.json'
                a=json.loads(p.read_bytes())
                a['cycles'][2]['decision_end_ns']=a['cycles'][2]['train_ns']+1
                original=p.read_bytes()
                p.write_text(json.dumps(a))
                self.assertFalse(run.evidence(root,v.ADAPTIVE,series_end=13)['valid'])
                p.write_bytes(original)
                z=g.read(root,11)
                z['admit']=not z['admit']
                g._marker(root,11).write_text(json.dumps(z))
                self.assertFalse(run.evidence(root,v.ADAPTIVE,series_end=13)['valid'])

    def test_mps_does_not_wait_for_a_denied_window(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            folder=root/'joint_clients';folder.mkdir()
            wanted={9,12}
            q=m._windows(13)
            self.assertEqual(m._next(folder,q,0,13,True),14)
            mark(root,wanted)
            self.assertEqual(m._next(folder,q,0,13,True),9)
            self.assertEqual(m._next(folder,q,1,13,True),12)
            self.assertEqual(m._next(folder,q,2,13,True),14)
            proof={}
            for i in wanted:
                for role,r in m.PARTIES:
                    (folder/f'{m._prefix(i)}{role}-{r}.ready').touch()
                for phase in ('early','late'):
                    proof[m._prefix(i)+phase]=dict(start_ns=2*i,end_ns=2*i+1,workers=[0])
            with patch.object(m,'_verify_window') as verify:
                m._verify(folder,proof,13,adaptive=True)
                self.assertEqual([c.args[1] for c in verify.call_args_list],[9,12])
                (folder/'d10-actor-3.ready').touch()
                with self.assertRaisesRegex(ValueError,'unexpected overlap'):
                    m._verify(folder,proof,13,adaptive=True)

    @unittest.skipUnless(os.getenv('WEAVER_SPAN_REPLAY')=='1','bounded original-site replay')
    def test_token_transport_actual_adam_clocks(self):
        import torch
        from .test_lag_trace_cpu import fixture
        from . import lag_trace
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        for windows in ({9,10,11,13},{9,12}):
            with TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()
                mark(root,windows)
                steps=asyncio.run(fixture(root,v.ADAPTIVE,13,windows=windows))
                z=lag_trace.evidence(root,steps,v.ADAPTIVE,series_end=13)
                self.assertTrue(z['valid'],z['errors'])
                for i,cycle in enumerate(z['cycles'],8):
                    self.assertEqual(cycle['lags'],list(range(4,8) if i in windows else range(4)))
                g._marker(root,10).unlink()
                self.assertFalse(lag_trace.evidence(root,steps,v.ADAPTIVE,series_end=13)['valid'])

    @unittest.skipUnless(os.getenv('WEAVER_SPAN_REPLAY')=='1','bounded original-site replay')
    def test_real_interleave_and_prefix_replay(self):
        from .test_horizon_replay_cpu import simulate
        from .group_trace import _group
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            windows={9,10,13}
            mark(root,windows)
            log=simulate(root,False,windows=windows)
            def reader(path):
                if path.parent==root/'timeline':return log[path.name]
                return [json.loads(b) for b in path.read_bytes().splitlines()]
            def verify():
                return horizon.evidence(root/'timeline',reader,False,adaptive=True)
            h=verify()
            self.assertEqual([w['data_step'] for w in h['windows']],[9,10,13])
            self.assertEqual(set(h['admission_drains']),{'11','12'})
            self.assertIsNone(h['windows'][-1]['history'])
            self.assertEqual(sum(x['limited'] for a in h['admission_drains'].values() for x in a),0)
            # An accidental progress signal during a drain must be rejected.
            log['infer1.jsonl'][3072]['gate']={}
            with self.assertRaisesRegex(ValueError,'short timeline'):verify()
            del log['infer1.jsonl'][3072]['gate']
            for r in range(4):
                path=root/'groups'/f'env{r}.jsonl'
                rows=reader(path)
                for row in rows:
                    row.update(event='group',**_group(row['first_success']))
                path.write_text(''.join(json.dumps(x)+'\n' for x in rows[:128])+'invalid future data')
            plan={'9':True,'10':True,'11':False}
            put_updates(root,plan,end=10)
            x=g.forecast(root,401,12,plan)
            self.assertEqual((x['newest_actor_step'],x['newest_data_step']),(10,11))
            self.assertEqual(x['predictor'],'reset')
            self.assertGreater(x['row_count'],0)
            with self.assertRaisesRegex(ValueError,'future decision'):
                g.forecast(root,401,12,dict(plan,**{'12':True}))
            path=root/'groups/env0.jsonl'
            path.write_text(path.read_text().replace('"live_rows": ','"live_rows": 1,"old": '))
            with self.assertRaisesRegex(ValueError,'inconsistent live-row'):
                g.forecast(root,401,12,plan)
