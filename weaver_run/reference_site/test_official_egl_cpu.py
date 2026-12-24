"""The isolated EGL diagnostic must identify the actual device and stop on errors."""
import unittest
from weaver_run.reference_site import rlinf_egl_probe as e


class RenderProbe(unittest.TestCase):
    def test_wide_stages_reject_missing_or_changed_renderers(self):
        mode='spatial10-profile-egl-wide'
        self.assertIn(mode,e.PLANS)
        for width in (25,32):
            rows=[dict(slot=i,gpu=4,ready_ns=5,end_ns=44,frames=34,digest='a'*64,
                       matched=True,elapsed_s=1.) for i in range(width)]
            self.assertEqual(e.verify(rows,4,width,'a'*64)['frames'],width*34)
            with self.assertRaises(ValueError):e.verify(rows[:-1],4,width,'a'*64)
            rows[-1]['digest']='b'*64
            with self.assertRaises(ValueError):e.verify(rows,4,width,'a'*64)

    def test_cuda_receipt_requires_real_overlap_and_correct_answers(self):
        self.assertTrue(hasattr(e,'check_compute'))
        window=[dict(start_ns=40,end_ns=90),dict(start_ns=50,end_ns=100)]
        r=dict(gpu=4,start_ns=42,end_ns=82,calls=24,errors=0,uuid_verified=True)
        self.assertEqual(e.check_compute(r,window),32)
        for change in (dict(start_ns=90),dict(end_ns=50),dict(gpu=5),dict(uuid_verified=False),
                       dict(calls=0),dict(errors=1)):
            with self.assertRaises(ValueError):e.check_compute(dict(r,**change),window)

    def test_cuda_input_has_independent_exact_reference(self):
        self.assertTrue(hasattr(e,'gemm_case'))
        import numpy as np
        a,b,ref=e.gemm_case(16,32,48)
        np.testing.assert_array_equal(a.astype('int64')@b.astype('int64'),ref)
        self.assertGreater(np.unique(ref).size,8)
        self.assertLessEqual(np.max(np.abs(ref)),256)

    def test_pixel_and_physics_comparisons_are_independent(self):
        import numpy as np
        x=np.zeros((34,2,3,3,3),dtype='uint8')
        original=dict(pixels=x,q=np.zeros((34,7)),geo=np.zeros((34,8)),
                      repeat=np.stack([x[0],x[0]]),appearance=np.array(['a']))
        other={k:v.copy()for k,v in original.items()}
        diff=e.difference(original,other)
        self.assertTrue(diff['equal'])
        other['pixels'][3,0,1,1]=[1,9,0]
        other['q'][3,0]=.012
        diff=e.difference(original,other)
        self.assertEqual((diff['different_pixels'],diff['different_channels'],diff['max_abs']),(1,2,9))
        self.assertEqual(diff['first_frame'],3)
        self.assertFalse(diff['equal'])
        self.assertEqual(diff['max_state_error'],.012)
        self.assertTrue(diff['stable_static'])
        other['repeat'][1,0,0,0,0]=2
        self.assertFalse(e.difference(original,other)['stable_static'])
        other['q'][0,0]=np.nan
        with self.assertRaises(ValueError):e.difference(original,other)

    def test_no_scale_up_on_unequal_controls(self):
        ok=[dict(equal=True,stable_static=True)]*6
        self.assertTrue(e.may_scale(ok))
        self.assertFalse(e.may_scale(ok[:5]))
        self.assertFalse(e.may_scale(ok[:5]+[dict(equal=False,stable_static=True)]))
        self.assertFalse(e.may_scale(ok[:5]+[dict(equal=True,stable_static=False)]))

    def test_kernel_filter(self):
        lines=['[    1.0] boot','[ 2.000000] NVRM: Xid (PCI:0001:09:00): 31, pid=45, name=python,',
               '[3.0] NVRM: Xid (PCI:0001:7F:00): 109, pid=81, errorString CTX SWITCH TIMEOUT',
               '[ 4.0] NVRM: Xid (PCI:0002:09:00): 31, pid=80','[4.1] debug']
        end,rows=e.parse_kernel('\n'.join(lines),2.)
        self.assertEqual(end,4.1)
        self.assertEqual(rows,[dict(time=3.,gpu=5,xid=109)])
        self.assertEqual(e.parse_kernel('\n'.join(lines),0.)[1][0]['gpu'],4)
        with self.assertRaises(ValueError):e.parse_kernel('',0.)
        with self.assertRaises(ValueError):e.parse_kernel('[ 2.00] lost',8.)

    def test_gl_uuid_and_drm(self):
        e.confirm(6,'GPU-1234-abcd','1234abcd','0001:a3:00.0')
        e.confirm(7,'GPU-1234-abcd','1234abcd','0001:c7:00.0')
        self.assertEqual(e.CONTROLS,((5,1),(6,1),(7,1),(7,1),(6,1),(5,1)))
        for gpu in (5,6,7):
            row=dict(slot=0,gpu=gpu,ready_ns=1,end_ns=2,frames=34,digest='a'*64,matched=True,elapsed_s=1.)
            self.assertEqual(e.verify([row],gpu,1,row['digest'])['gpu'],gpu)
            if gpu!=5:
                with self.assertRaises(ValueError):e.verify([row],gpu,1,None)
        e.confirm(4,'GPU-1234-abcd','1234abcd','0001:09:00.0')
        e.confirm(5,'GPU-1234-abcd',None,'0001:7f:00.0')
        e.confirm(4,'GPU-1234-abcd','1234abcd',None)
        for uuid,pci in [(None,None),('1234abcd','0001:7f:00.0'),('87654321','0001:09:00.0')]:
            with self.assertRaises(ValueError):e.confirm(4,'GPU-1234-abcd',uuid,pci)
        with self.assertRaises(ValueError):e.confirm(0,'GPU-1234-abcd','1234abcd',None)

    def test_records_require_simultaneous_healthy_contexts(self):
        rows=[dict(slot=i,gpu=4,ready_ns=i+1,end_ns=20+i,frames=34,digest='a'*64,
                   matched=True,elapsed_s=1.0)for i in range(4)]
        self.assertEqual(e.verify(rows,4,4,'a'*64)['count'],4)
        for change in [dict(slot=2),dict(gpu=5),dict(matched=False),dict(frames=1),dict(digest='b'*64),
                       dict(ready_ns=30)]:
            with self.assertRaises(ValueError):e.verify([dict(rows[0],**change)]+rows[1:],4,4,'a'*64)
        with self.assertRaises(ValueError):e.verify(rows[:-1],4,4,'a'*64)
        with self.assertRaises(ValueError):e.verify(rows,4,4,None)
