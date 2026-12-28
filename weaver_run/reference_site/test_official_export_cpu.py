"""Frozen evaluation exports must preserve all counters without a resumable DCP."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from weaver_run.reference_site import rlinf_official_train as t
from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_official_checkpoint_eval as ev
from weaver_run.reference_site import rlinf_spatial10_queue as q


class FrozenOnly(TestCase):
    def test_bounds(self):
        with tempfile.TemporaryDirectory()as d:
            parent=Path(d).resolve()/'261217_official_s7'
            r.directory(parent,7).mkdir(parents=True)
            row=dict(target_step=7,root=parent,job_id='source',git_commit='a'*40,mode=r.MODE,needs_recheck=False)
            for mode in r.control.variants.EXPORT:
                if mode in r.control.variants.SFT_PAIR:
                    with self.assertRaises(ValueError):
                        r.plan(parent.name,9,row,mode=mode,training_seed=401)
                    a=r.plan(r.COLD,2,mode=mode,training_seed=401)
                    self.assertTrue(a['evaluation_only'] and a['save_endpoint_only'])
                    self.assertFalse(r.control.can_follow(mode))
                    self.assertTrue(q.accepts_checkpoint('official-spatial-checkpoint',mode))
                    self.assertEqual(r.checks(a)['sharding'],'shard_grad_op')
                    self.assertNotIn(mode,r.control.PROFILE)
                    self.assertEqual(r.save_points(a),{2})
                    self.assertIn('actor.fsdp_config.sharding_strategy=shard_grad_op',
                                  r.arguments(parent,'model',a))
                    continue
                spec=r.plan(parent.name,9,row,mode=mode,training_seed=401)
                self.assertTrue(spec['evaluation_only'])
                self.assertTrue(spec['save_endpoint_only'])
                self.assertFalse(r.control.can_follow(mode))
                self.assertNotIn(mode,r.control.PROFILE)
                self.assertTrue(q.accepts_checkpoint('official-spatial-checkpoint',mode))
                with self.assertRaises(ValueError):r.plan(parent.name,8,row,mode=mode,training_seed=401)
                base=mode.removesuffix('-export')
                if mode in r.control.variants.RESIDENT:
                    self.assertNotIn(base,r.control.MODES)
                    ref=r.control.variants.RESIDENT[mode]
                    paired=r.plan(parent.name,9,row,mode=ref,training_seed=401)
                    self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPORT[ref])
                    self.assertEqual(r.control.variants.SHARE.get(mode),r.control.variants.SHARE.get(ref))
                    self.assertEqual(mode in r.control.variants.TRACES,ref in r.control.variants.TRACES)
                    self.assertEqual(mode in r.control.variants.PACED,ref in r.control.variants.PACED)
                    self.assertEqual(r.checks(spec)['sharding'],'shard_grad_op')
                    self.assertEqual(r.checks(paired)['sharding'],'full_shard')
                    args=r.arguments(parent,'model',spec)
                    self.assertEqual(args.count('actor.fsdp_config.sharding_strategy=shard_grad_op'),1)
                    args.remove('actor.fsdp_config.sharding_strategy=shard_grad_op')
                    self.assertEqual(args,r.arguments(parent,'model',paired))
                    continue
                if mode in r.control.variants.SHARE:
                    # The two-cycle caps are frozen-only. Compare to the
                    # original balanced runner with identical training arguments.
                    self.assertNotIn(base,r.control.MODES)
                    base='spatial10-seed-prefetch4-mps-live-balance'
                    self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPERIMENTS[base])
                if mode in r.control.variants.REDIRECT and mode not in (
                        *r.control.variants.SHARE,*r.control.variants.WINDOWS,*r.control.variants.INTERLEAVE):
                    self.assertNotIn(base,r.control.MODES)
                    self.assertNotIn(mode,r.control.variants.MPS)
                    base=r.control.variants.REDIRECT[mode].removesuffix('-export')
                    self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPERIMENTS[base])
                if mode in r.control.variants.INTERLEAVE:
                    self.assertNotIn(mode.removesuffix('-export'),r.control.MODES)
                    self.assertEqual(mode in r.control.variants.MPS,mode in r.control.variants.PAIR_MPS)
                    if mode in r.control.variants.REDIRECT:
                        old=r.control.variants.REDIRECT[mode]
                        self.assertIn(old,r.control.variants.INTERLEAVE)
                        self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPORT[old])
                    base=r.control.variants.INTERLEAVE[mode]
                    self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPERIMENTS[base])
                if mode in r.control.variants.WINDOWS:
                    self.assertNotIn(base,r.control.MODES)
                    base='spatial10-seed-delay4-live-balance'
                    self.assertEqual(r.control.variants.EXPORT[mode],r.control.variants.EXPERIMENTS[base])
                native=r.plan(parent.name,9,row,mode=base,training_seed=401)
                self.assertNotIn('evaluation_only',native)
                self.assertEqual(r.arguments(parent,'model',spec),r.arguments(parent,'model',native))

    def test_scalar_archive_and_tamper(self):
        import torch
        from collections import namedtuple
        Index=namedtuple('Index','fqn')
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()
            folder=root/'evaluation_proof'
            folder.mkdir()
            entries={}
            for i in range(4):
                f=root/f'__{i}_0.distcp'
                buf=io.BytesIO()
                torch.save(torch.tensor(36.),buf)
                raw=buf.getvalue()
                f.write_bytes(b'PREFIX'+raw)
                entries[Index('fsdp_checkpoint.optimizers.state.layer'+str(i)+'.step')]=NS(
                    relative_path=f.name,offset=6,length=len(raw))
            md=NS(storage_data=dict(reversed(list(entries.items()))))
            keys={f'layer{i}'for i in range(4)}
            proof=t.optimizer_steps(root,md,keys,export=True)
            self.assertEqual(proof['optimizer_step_histogram'],{'36':4})
            ranges=proof.pop('_counter_ranges')
            content=b''.join((root/name).read_bytes()[off:off+length] for name,off,length in ranges)
            path=folder/'adam_steps.bin'
            path.write_bytes(content)
            self.assertEqual(t.optimizer_steps(folder,md,keys,proof=proof),proof)
            with self.assertRaises(ValueError):t.optimizer_steps(folder,md,keys)
            for bad in (content+b'x',content[:-1]):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):t.optimizer_steps(folder,md,keys,proof=proof)
            path.write_bytes(content)
            with self.assertRaises(ValueError):t.optimizer_steps(folder,md,keys,proof=dict(proof,counter_sha256='b'*64))

    def test_publish_once_and_no_dcp_aliases(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d).resolve()
            tmp=root/'.profile-1'
            actor=tmp/'global_step_9'/'actor'
            dcp=actor/'dcp_checkpoint'
            dcp.mkdir(parents=True)
            (actor/'model_state_dict').mkdir()
            source=actor/'model_state_dict/full_weights.pt'
            source.write_bytes(b'weights')
            (dcp/'.metadata').write_bytes(b'meta')
            final=r.directory(root,9)/'actor'
            names=[f'__{i}_0.distcp' for i in range(4)]
            for name in names:(dcp/name).write_bytes(b'x'*982)
            save=dict(full_weights=str(final/'model_state_dict/full_weights.pt'),size=7,
                      optimizer_step_histogram={'36':982},tensor_count=982,
                      metadata_sha256=hashlib.sha256(b'meta').hexdigest(),
                      dcp_shards={s:982 for s in names},_counter_ranges=[[names[0],i,1]for i in range(982)],
                      counter_sha256=hashlib.sha256(b'x'*982).hexdigest())
            result=dict(checkpoint=save,per_step=[dict(checkpoint=None),dict(checkpoint=dict(save))])
            r.retain_endpoint(root,tmp,result)
            self.assertEqual((final/'model_state_dict/full_weights.pt').read_bytes(),b'weights')
            self.assertEqual((final/'evaluation_proof/adam_steps.bin').read_bytes(),b'x'*982)
            self.assertFalse((final/'dcp_checkpoint').exists())
            self.assertNotIn('_counter_ranges',result['checkpoint'])
            self.assertEqual(result['checkpoint'],result['per_step'][1]['checkpoint'])
            with self.assertRaises(ValueError):r.retain_endpoint(root,tmp,result)

    @skipUnless(os.getenv('WEAVER_EXPORT_REPLAY')=='1','original site only')
    def test_real_frozen_endpoint(self):
        """Use CoW copies in a fresh on-data temporary tree, never the original files."""
        import torch
        source=ev.ev.HOME/'experiments/261221_g401_delay4'
        report=r.read(source/'official_results.json')
        assert report['state']=='completed' and report['training_seed']==401
        model=ev.ev.model_dir(t.SFT)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            assert root.is_relative_to(ev.ev.HOME/'operations/261222_overlap')
            work=r.directory(root,9)
            with tempfile.TemporaryDirectory(dir=root,prefix='.profile-') as scratch:
                tmp=Path(scratch)
                clone=tmp/'global_step_9'
                subprocess.run(['cp','-a','--reflink=always',str(r.directory(source,9)),str(clone)],check=True)
                saved=r.inspect_step(clone,model,9,full=True,export=True)
                saved['full_weights']=str(work/'actor/model_state_dict/full_weights.pt')
                record=dict(checkpoint=saved,per_step=[dict(checkpoint=None),dict(checkpoint=dict(saved))])
                r.retain_endpoint(root,tmp,record)
            kept=record['checkpoint']
            self.assertFalse((work/'actor/dcp_checkpoint').exists())
            proof={k:kept[k]for k in ('dcp_shards','metadata_sha256','counter_sha256')}
            reread=r.inspect_step(work,model,9,full=True,proof=proof)
            ev.check_weights(reread,kept,9)
            self.assertEqual(reread,kept)
            for key in ('sha256','metadata_sha256','dcp_shards','optimizer_step_histogram','tensor_count','size'):
                self.assertEqual(reread[key],report['checkpoint'][key])
            with self.assertRaises((FileNotFoundError,ValueError)):r.inspect_step(work,model,9,full=True)
            assert not torch.cuda.is_initialized()
            print('Verified original-site independent frozen endpoint',kept['size'],kept['tensor_count'],
                  kept['optimizer_step_histogram'],sum(kept['dcp_shards'].values()),flush=True)
