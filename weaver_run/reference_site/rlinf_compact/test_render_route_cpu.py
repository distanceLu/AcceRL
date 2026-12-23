import json,os,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from . import render_route as rr,variants

class Renderer(unittest.TestCase):
    def test_layout(self):
        for size,expect in [(16,[0,22,21,21]),(25,[0,34,33,33])]:
            assignments=[rr.destination(r,i,size)for r in range(4)for i in range(size)]
            self.assertEqual([assignments.count(q)for q in range(4)],expect)
        for d in ((-1,0,16),(4,0,16),(0,16,16),(0,0,12),(0,-1,25)):
            with self.assertRaises(ValueError):rr.destination(*d)
        for mode,source in variants.REDIRECT.items():
            self.assertEqual(variants.protocol(mode),variants.protocol(source))
            self.assertEqual(variants.sharding(mode),variants.sharding(source))
            self.assertIn(mode,variants.EXPORT)
            self.assertIn(mode,variants.LIVE)
            self.assertIn(mode,variants.BALANCE)
            for pool in (variants.MPS,variants.SHARE,variants.PACED,variants.FORECAST,variants.WINDOWS,
                         variants.ACTOR_FEEDBACK,variants.GUARDED,variants.ACTIVE_FEEDBACK,variants.RESTORE_MODES):
                self.assertEqual(mode in pool,source in pool)
            self.assertEqual(variants.SHARE.get(mode),variants.SHARE.get(source))
            self.assertNotIn(mode,variants.TRACES)
        self.assertEqual(len(variants.REDIRECT),9)

    def test_scoped_child_and_ledger(self):
        with tempfile.TemporaryDirectory()as tmp:
            work=Path(tmp).resolve()
            for r in range(4):
                for index in range(16):
                    folder=work/'render_lanes'
                    env={k:str(r)for k in rr.FIELDS}
                    with patch.dict(os.environ,{**env,'MUJOCO_GL':'egl'}):
                        entry=rr.route(index,16,folder)
                        self.assertEqual([os.environ[x]for x in rr.FIELDS],[str(entry['destination'])]*3)
            self.assertEqual(rr.evidence(work,16)['simulators_by_device'],[0,22,21,21])
            file=next(folder.glob('*.json'))
            obj=json.loads(file.read_bytes())
            obj['destination']=0
            file.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):rr.evidence(work,16)
            file.unlink()
            with self.assertRaises(ValueError):rr.evidence(work,16)
            with patch.dict(os.environ,{'MUJOCO_EGL_DEVICE_ID':'0','CUDA_VISIBLE_DEVICES':'1','EGL_DEVICE_ID':'0','MUJOCO_GL':'egl'}):
                with self.assertRaises(ValueError):rr.route(0,16,folder)
    def test_source_pin(self):
        with self.assertRaises(ValueError):rr.patch(b'other',16)
