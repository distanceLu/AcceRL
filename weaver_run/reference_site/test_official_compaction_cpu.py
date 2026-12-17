"""The original CLI and CPU/evidence reader stay isolated from the experimental arms."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_spatial10_queue as queue
from weaver_run.reference_site import rlinf_official_checkpoint_eval as evaluator
from weaver_run.reference_site.test_official_train_cpu import config
from weaver_run.reference_site.test_rlinf_spatial10_cpu import FakeCli

ALIGN = 'spatial10-align'
COMPACT = 'spatial10-compact'
SHARD = 'spatial10-compact-shardgrad'


class CompactChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.work = self.base / 'work'
        self.work.mkdir()
        self.label = 'source6'
        self.source = self.base / 'experiments' / self.label
        r.directory(self.source, 6).mkdir(parents=True)
        self.parent = dict(root=self.source, target_step=6, job_id='sourcejob',
                           git_commit='a'*40, needs_recheck=False, mode=r.MODE)

    def test_native_stays_native(self):
        native = r.plan(self.label, 7, self.parent)
        self.assertNotIn('experiment', native)
        self.assertFalse(any('sharding' in arg for arg in r.arguments(self.work,'model',native)))
        for mode in [ALIGN, COMPACT, SHARD, 'spatial10-groups', 'spatial10-dense-shardgrad']:
            p = r.plan(self.label, 7, self.parent, mode=mode)
            self.assertEqual(p['env_seed'],24)
            self.assertEqual(p['experiment'],mode)
            self.assertEqual(r.checks(p)['sharding'], 'shard_grad_op' if mode.endswith('shardgrad') else 'full_shard')
            diff = set(r.arguments(self.work,'model',p))-set(r.arguments(self.work,'model',native))
            self.assertEqual(diff, {'actor.fsdp_config.sharding_strategy=shard_grad_op'} if mode.endswith('shardgrad') else set())
            self.assertEqual(evaluator.saved_step(dict(self.parent,mode=mode,source_step=5,
                report={'per_step':[dict(step=6,checkpoint='checked')]}),6), 'checked')
        with self.assertRaises(ValueError):
            r.plan(self.label,8,self.parent,mode=ALIGN)
        with self.assertRaises(ValueError):
            r.plan(r.COLD,1,mode=ALIGN)
        with self.assertRaises(ValueError):
            r.plan(self.label,7,self.parent,mode='invalid')

    def test_strict_sharding(self):
        cfg = config(self.work, 'model')
        cfg.actor.fsdp_config['sharding_strategy'] = 'shard_grad_op'
        with self.assertRaises(ValueError):
            r.t.recipe(cfg,self.work,'model')
        r.t.recipe(cfg,self.work,'model',sharding='shard_grad_op')
        cfg.actor.fsdp_config['sharding_strategy'] = 'no_shard'
        with self.assertRaises(ValueError):
            r.t.recipe(cfg,self.work,'model',sharding='no_shard')

    def test_series_checks_each_round_in_order(self):
        mode = 'spatial10-compact-series'
        p = r.plan(self.label,10,self.parent,mode=mode)
        self.assertEqual(r.checks(p)['sharding'],'full_shard')
        self.assertEqual(r.arguments(self.work,'model',p),
                         r.arguments(self.work,'model',r.plan(self.label,10,self.parent)))
        for n in [7,11]:
            with self.assertRaises(ValueError):
                r.plan(self.label,n,self.parent,mode=mode)
        with self.assertRaises(ValueError):
            r.plan(self.label,10,self.parent,mode=COMPACT)
        folder=self.work/'compact'
        folder.mkdir()
        expected = [16*(9000+i) for i in range(4)]
        for rank in range(4):
            rows = [dict(event='batch',index=k,rank=rank,original_rows=4096,mode='compact',
                         training_round=i+1,experiment_variant='compact',sharding='full_shard',
                         valid_actions=9000+i,live_rows=1280,physical_rows=1312,micro_batches=41)
                    for i in range(4) for k in range(4)]
            (folder/f'rank{rank}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
        out=r.control.evidence(self.work,mode,expected)
        self.assertEqual([x['valid_actions']for x in out['cycles']],expected)
        self.assertEqual(out['physical_rows'],4*16*1312)
        for values in [expected[:3],list(reversed(expected)),[sum(expected)]]:
            with self.assertRaises(ValueError):
                r.control.evidence(self.work,mode,values)
        with self.assertRaises(ValueError):
            r.control.evidence(self.work,COMPACT,expected)
        path=folder/'rank2.jsonl'
        path.write_text(path.read_text().replace('"training_round": 2','"training_round": 1'))
        with self.assertRaises(ValueError):
            r.control.evidence(self.work,mode,expected)

    def test_receipts(self):
        for i in range(4):
            rows = [dict(event='batch',index=k,rank=i,original_rows=4096,mode='align',
                         valid_actions=10900, live_rows=1400, physical_rows=1440, micro_batches=45)
                    for k in range(4)]
            rows.insert(0,dict(event='alignment',rank=i,passed=True))
            rows.append(dict(event='alignment_actual',rank=i,passed=True))
            for row in rows:
                row.update(experiment_variant='align', sharding='full_shard')
            folder=self.work/'compact'
            folder.mkdir(exist_ok=True)
            (folder/f'rank{i}.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
        result=r.control.evidence(self.work,ALIGN,174400)
        self.assertEqual(result['physical_rows'],23040)
        self.assertEqual(result['original_rows'],65536)
        self.assertEqual(result['live_rows'],22400)
        self.assertTrue(result['diagnostic'])
        for mode,n in [(COMPACT,174400),(ALIGN,174399)]:
            with self.assertRaises(ValueError):
                r.control.evidence(self.work,mode,n)
        original = (folder/'rank3.jsonl').read_text()
        for s in [original.replace('true','false'),original.replace('1440','1472'),
                  original.replace('10900','-10900'),original.replace('4096','4080'),original+original]:
            (folder/'rank3.jsonl').write_text(s)
            with self.assertRaises(ValueError):
                r.control.evidence(self.work,ALIGN,174400)

    def test_queued_explicitly_and_source_labels_separate(self):
        cli=FakeCli(self.base,commit='a'*40,active_ids=['ahead'])
        commit=evaluator.ev.COMMIT
        meta=self.source/'experiment.json'
        def submit(mode,label):
            check = dict(valid=True,cuda_initialized=False,mode=mode,source_label=self.label,
                         target_step=7,rlinf_git_commit=commit)
            with patch.object(cli,'cpu',return_value=json.dumps(check)):
                return queue.submit(cli,label,mode=mode,rlinf_commit=commit,
                                    official_source=self.label,official_step=7)
        def change_source(mode):
            meta.write_text(json.dumps(dict(label=self.label,mode=mode,rlinf_git_commit=commit)))
        change_source(r.MODE)
        submit(ALIGN,'probe')
        self.assertEqual(cli.created[-1]['argv'][-8::2],['--mode','--output','--source','--step'])
        self.assertIn('rlinf_official_resume.py', cli.created[-1]['argv'][3])
        change_source(COMPACT)
        submit(evaluator.MODE,'eval7')
        with self.assertRaises(ValueError):
            submit(r.MODE,'pretends_clean')
        change_source('not-supported')
        with self.assertRaises(ValueError):
            submit(COMPACT,'no')

if __name__=='__main__':
    unittest.main()
