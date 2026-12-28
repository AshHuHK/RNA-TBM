"""Exact schedule, native failure cancellation, interrupted output and publication."""
import os, time, sys, tempfile, subprocess, unittest
from pathlib import Path
from unittest.mock import patch
from ultra_rtbm import RTBMEngine
from ultra_rtbm import rfam_dynamic_adapter as adapter
from ultra_rtbm import _infernal
from ultra_rtbm.assets import Assets

class DynamicTests(unittest.TestCase):
    def test_plan_and_ties(self):
        self.assertEqual(adapter.plan([100,90,100,130,120,110,100,10]),
                         [(3,),(4,),(5,),(0,),(6,),(2,),(1,7)])
        self.assertEqual(adapter.plan([20]*10),[tuple(range(8)),(8,9)])
        self.assertEqual(adapter.plan([200,99]),[(0,),(1,)])
        self.assertRaises(ValueError,adapter.plan,[])
        self.assertRaises(ValueError,adapter.plan,[-1])
    def test_both_panels(self):
        for name,long,n in [('dev240',44,69),('dev60',16,22)]:
            _,s=_infernal.panel(Assets(),name)
            lengths=list(map(len,s.values()))
            p=adapter.plan(lengths)
            self.assertEqual(len(p),n)
            self.assertEqual(sorted(i for b in p for i in b),list(range(len(s))))
            order=sorted(range(len(s)),key=lambda i:-lengths[i])
            self.assertEqual([t[0]for t in p[:long]],order[:4]+order[4:long][::-1])
            self.assertTrue(all(len(t)==1 and lengths[t[0]]>=100 for t in p[:long]))
            self.assertTrue(all(1<=len(t)<=8 for t in p[long:]))
            self.assertEqual([i for t in p[long:] for i in t],order[long:])
    def test_invalid(self):
        with tempfile.TemporaryDirectory() as d, RTBMEngine(out_dir=d) as e:
            self.assertRaises(ValueError,e.rfam,'dev60',schedule='approx')
            self.assertFalse(list(Path(d).glob('*/run_manifest.json')))
    def exercise(self,script,pattern):
        popen=subprocess.Popen
        children=[]
        def stub(args,**kw):
            self.assertEqual(Path(args[0]).name,'cmscan')
            command=script if not children else 'import time; time.sleep(60)'
            p=popen([sys.executable,'-B','-c',command],**kw)
            children.append(p)
            return p
        with tempfile.TemporaryDirectory() as d,RTBMEngine(out_dir=d,workers=4) as e:
            start=time.perf_counter()
            with patch.object(adapter.subprocess,'Popen',side_effect=stub):
                with self.assertRaisesRegex(RuntimeError,pattern):
                    e.rfam('dev60',schedule='dynamic')
            self.assertLess(time.perf_counter()-start,25.)
            self.assertEqual(len(children),4)
            self.assertTrue(all(p.poll() is not None for p in children))
            self.assertTrue(all(p.returncode<0 for p in children[1:]))
            self.assertIsNone(e.last_manifest)
            self.assertFalse(list(Path(d).rglob('run_manifest.json')))
    def test_nonzero(self):
        self.exercise("raise SystemExit(9)",'exit=9')
    def test_missing_ok(self):
        self.exercise("print('truncated')",'missing')
    def test_wrong_query(self):
        self.exercise("print('Query:   wrong'); print('[ok]')",'incomplete')
if __name__=='__main__':unittest.main()
