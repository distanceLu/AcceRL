"""Check full-render paired continuation, occupancy windows and frozen milestone isolation."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from types import SimpleNamespace as Obj

from weaver_run.reference_site import rlinf_official_resume as r
from weaver_run.reference_site import rlinf_spatial10_queue as q
from . import variants as v,interleave,lag_runner


class Span(TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()
        self.parent=self.root/'261217_official_s7'
        r.directory(self.parent,7).mkdir(parents=True)
        self.prior=dict(target_step=7,root=self.parent,job_id='prior',
                        git_commit='a'*40,mode=r.MODE,needs_recheck=False)

    def test_registered_modes_keep_original_render_and_weights(self):
        self.assertTrue({v.SPAN_STATIC,v.SPAN_FRESH,v.SPAN_SERIAL}.issubset(v.SPAN))
        self.assertEqual(v.protocol(v.SPAN_STATIC),v.PREFETCH)
        self.assertEqual(v.protocol(v.SPAN_SERIAL),v.DELAY)
        self.assertEqual(v.protocol(v.SPAN_FRESH),v.FRESH)
        self.assertEqual(v.SHARE[v.SPAN_STATIC],(100,100))
        for m in v.SPAN:
            self.assertIn(m,set(v.EXPORT)&set(v.SERIES)&v.LIVE&v.BALANCE&set(v.INTERLEAVE))
            self.assertEqual(m in v.MPS,v.protocol(m)in (v.PREFETCH,v.REFRESH3,v.ADAPTIVE))
            self.assertNotIn(m,set(v.REDIRECT)|v.END_FRAME)
            self.assertEqual(q.TIMEOUT_BY_MODE[m],36000)
            self.assertEqual(r.control.MODES[m],('compact','shard_grad_op'))
            if m in v.SFT_PAIR:
                for t in (9,11,13):
                    with self.assertRaises(ValueError):
                        r.plan(self.parent.name,t,self.prior,mode=m,training_seed=503)
                continue
            for t in (9,11,13):
                x=r.plan(self.parent.name,t,self.prior,mode=m,training_seed=503)
                self.assertTrue(x['evaluation_only'])
                self.assertEqual(r.save_points(x),set(range(9,t+1,2)))
                self.assertEqual(r.checks(x)['interval'],9 if t==9 else 2)
                self.assertFalse(r.checks(x).get('end_frame'))
                self.assertEqual(x['source_step'],7)
                self.assertFalse(r.control.can_follow(m))
                self.assertTrue(q.accepts_checkpoint('official-spatial-checkpoint',m))
                for changed in ({'evaluation_only':False},{'save_steps':[10]},{'transient_checkpoint':True}):
                    with self.assertRaises(ValueError):r.save_points(dict(x,**changed))
            for bad in (8,10,12,14):
                with self.assertRaises(ValueError):r.plan(self.parent.name,bad,self.prior,mode=m,training_seed=503)
        for mode in v.FRAME_SERIES:
            z=r.plan(self.parent.name,13,self.prior,mode=mode,training_seed=503)
            self.assertTrue(r.checks(z)['end_frame'])
            self.assertFalse(z.get('evaluation_only'))
        with self.assertRaises(ValueError):
            r.plan(self.parent.name,13,self.prior,mode=v.PAIR_STATIC,training_seed=503)

    def test_collector_dimension_is_scoped(self):
        class Col:
            def emit(self,c):yield c.key.chunk_id
        for is_series in (True,False):
            cls=type('SpanCol',(Col,),{})
            interleave.install('source',cls,series=is_series)
            client=cls()
            def get(step):
                k=Obj(stage_id=0,epoch_id=0,chunk_id=0,step_id=step,env_rank=0)
                return list(client.emit(Obj(key=k)))
            self.assertEqual(get(7),[0])
            if is_series:self.assertEqual(get(12),[0])
            else:
                with self.assertRaises(ValueError):get(9)
            with self.assertRaises(ValueError):get(13)

    def synthetic(self,end=13,*,origin=7):
        tmp=self.root/'.profile-new';tmp.mkdir()
        steps=[]
        for s in range(origin+1,end+1):
            z=None
            if (s-origin)%2==0:
                path=tmp/f'global_step_{s}'/'actor'
                d=path/'dcp_checkpoint';d.mkdir(parents=True)
                (path/'model_state_dict').mkdir()
                (path/'model_state_dict/full_weights.pt').write_bytes(bytes([s])*7)
                (d/'.metadata').write_bytes(b'm')
                names=[f'__{j}_0.distcp'for j in range(4)]
                for n in names:(d/n).write_bytes(bytes([s])*982)
                target=r.directory(self.root,s)/'actor/model_state_dict/full_weights.pt'
                z=dict(full_weights=str(target),size=7,optimizer_step_histogram={str(4*s):982},tensor_count=982,
                       metadata_sha256=hashlib.sha256(b'm').hexdigest(),dcp_shards={k:982 for k in names},
                       _counter_ranges=[[names[0],i,1]for i in range(982)],
                       counter_sha256=hashlib.sha256(bytes([s])*982).hexdigest())
            steps.append(dict(step=s,checkpoint=z))
        return tmp,dict(per_step=steps,checkpoint=dict(steps[-1]['checkpoint']))

    def test_public_sft_export_keeps_actual_step_names_and_counters(self):
        tmp,x=self.synthetic(6,origin=0)
        with self.assertRaises(ValueError):r.retain_span(self.root,tmp,x,6)
        r.retain_span(self.root,tmp,x,6,origin=0)
        for s in range(1,7):
            t=r.directory(self.root,s)
            self.assertEqual(t.is_dir(),s%2==0)
            if s%2:continue
            point=x['per_step'][s-1]['checkpoint']
            self.assertEqual(point['optimizer_step_histogram'],{str(4*s):982})
            self.assertNotIn('_counter_ranges',point)
            self.assertEqual((t/'actor/model_state_dict/full_weights.pt').read_bytes(),bytes([s])*7)
            self.assertEqual((t/'actor/evaluation_proof/adam_steps.bin').read_bytes(),bytes([s])*982)
            self.assertFalse((t/'actor/dcp_checkpoint').exists())

    def test_publish_every_validated_milestone_once(self):
        tmp,x=self.synthetic()
        r.retain_span(self.root,tmp,x,13)
        for s in range(8,14):
            t=r.directory(self.root,s)
            self.assertEqual(t.is_dir(),s%2==1)
            if s%2==0:continue
            self.assertNotIn('_counter_ranges',x['per_step'][s-8]['checkpoint'])
            self.assertEqual((t/'actor/model_state_dict/full_weights.pt').read_bytes(),bytes([s])*7)
            self.assertEqual((t/'actor/evaluation_proof/adam_steps.bin').read_bytes(),bytes([s])*982)
            self.assertFalse((t/'actor/dcp_checkpoint').exists())
        self.assertEqual(x['checkpoint'],x['per_step'][-1]['checkpoint'])
        with self.assertRaises(ValueError):r.retain_span(self.root,tmp,x,13)

    def test_no_partial_publication_if_late_proof_is_invalid(self):
        tmp,x=self.synthetic()
        x['per_step'][3]['checkpoint']['counter_sha256']='a'*64
        with self.assertRaises(ValueError):r.retain_span(self.root,tmp,x,13)
        for s in (9,11,13):
            self.assertFalse(r.directory(self.root,s).exists())
            self.assertTrue((tmp/f'global_step_{s}/actor/model_state_dict/full_weights.pt').is_file())

    def test_span_stale_and_fresh_have_distinct_training_ages(self):
        self.assertEqual([lag_runner._version(v.protocol(v.SPAN_STATIC),s)for s in range(8,14)],[7,7,8,9,10,11])
        self.assertEqual([lag_runner._version(v.protocol(v.SPAN_FRESH),s)for s in range(8,14)],[7,8,9,10,11,12])
