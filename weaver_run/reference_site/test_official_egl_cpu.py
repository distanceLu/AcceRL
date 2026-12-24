"""The isolated EGL diagnostic must identify the actual device and stop on errors."""
import unittest
from weaver_run.reference_site import rlinf_egl_probe as e


class RenderProbe(unittest.TestCase):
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
