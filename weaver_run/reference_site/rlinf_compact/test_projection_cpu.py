"""Layout math, classification and registration checks without a CUDA context."""
import unittest
import importlib.util
from . import projection as p


class Projection(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(p.lanes(60,'infer'),(46,))
        self.assertEqual(p.lanes(75,'infer'),(58,))
        self.assertEqual(p.lanes(60,'actor'),(78,24,48))
        self.assertEqual(p.lanes(75,'actor'),(56,))
        for bad in ((70,'infer'),(60,'other')):
            with self.assertRaises(ValueError):p.lanes(*bad)
        for lane in (46,58,78,24,48,56):
            plan=p.plan(lane)
            self.assertEqual(len(set(plan)),len(plan))
            self.assertTrue(('fc1',4096,2176,8704,'linear',0)in plan)
            self.assertTrue(('fc1',4096,2176,8704,'linear',1)in plan)
            self.assertTrue(('fc1',4096,2176,8704,'split',0)in plan)
            self.assertTrue(('fc1',4096,2176,8704,'out',0)in plan)
            self.assertTrue(any(x[0]=='up'and x[1]==14080 for x in plan))

    @unittest.skipUnless(importlib.util.find_spec('torch'),'Torch required on the reference site')
    def test_expected_values_and_faults(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        for method in ('linear','out','split','mm','dx','dw','fp32','tiled'):
            for pattern in (0,1):
                with self.subTest(method=method,pattern=pattern):
                    y,reference,unused=p.operation(32,64,128,method,pattern,'cpu')
                    self.assertEqual(tuple(y.shape),(32,128))
                    self.assertEqual(y.dtype,torch.bfloat16)
                    self.assertEqual(p.compare(y,reference)['bad'],0)
                    y[0,1]=float('nan')
                    y[1,0]=p.MARK
                    y[2,2]=0
                    counts=p.compare(y,reference)
                    self.assertEqual((counts['bad'],counts['nonfinite'],counts['sentinel'],counts['first']),(3,1,1,1))
        self.assertFalse(torch.cuda.is_initialized())

    def test_incomplete_and_misordered(self):
        from copy import deepcopy
        role='infer'
        ok=[]
        for key in p.plan(46):
            ok.append(dict(case=list(key),sm=46,total=key[1]*key[3],bad=0,nonfinite=0,sentinel=0,first=None))
        record=dict(rank=0,role=role,client_cap=60,sm_count=46,pid=22,results=ok)
        self.assertEqual(p.validate(record,60,role,0)['failed_cases'],0)
        copy=deepcopy(record)
        copy['results'][0].update(bad=2,sentinel=1,first=0)
        self.assertEqual(p.validate(copy,60,role,0)['failed_cases'],1)
        for bad in (dict(record,results=ok[1:]),dict(record,results=ok[::-1]),dict(record,sm_count=78),
                    dict(record,client_cap=100),dict(record,results=[dict(ok[0],bad=1,sentinel=2),*ok[1:]])):
            with self.assertRaises(ValueError):p.validate(bad,60,role,0)
