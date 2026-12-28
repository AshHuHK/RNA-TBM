"""Run unittest discover against the installed distribution from an empty directory."""
import contextlib, fcntl, io, json, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import ultra_rtbm
from ultra_rtbm import RTBMEngine, Config, full_files
from ultra_rtbm.assets import Assets,digest,save,load
from ultra_rtbm.cli import main

def cpu_only():
    assert "torch" not in sys.modules
    assert not any(k in Path("/proc/self/maps").read_text() for k in ("libcuda.so","libcudart","libtorch","librigid_gpu.so"))

class Contracts(unittest.TestCase):
    def setUp(self):
        cpu_only()
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
    def tearDown(self):cpu_only()
    def rejected(self,*args):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                result=main([*args,"--out-dir",str(self.d)])
            except SystemExit as exc:
                result=exc.code
        self.assertNotEqual(result,0)
        self.assertEqual(list(self.d.glob("*/run_manifest.json")),[])
    def test_missing_contract(self):self.rejected("search")
    def test_bad_contract(self):self.rejected("search","--contract","full")
    def test_no_option_abbreviation(self):self.rejected("search","--contr","full_evidence")
    def test_backend(self):self.rejected("search","--contract","full_evidence","--backend","cuda")
    def test_mode(self):self.rejected("search","--contract","std_only","--mode","approx")
    def test_rfam_mode(self):self.rejected("rfam","--panel","dev60","--mode","deterministic")
    def test_rfam_panel(self):self.rejected("rfam","--panel","dev2171")
    def test_bad_workers(self):self.assertRaises(ValueError,RTBMEngine,workers=6)
    def test_geometry_mode(self):self.rejected("search3d","--mode","exact","--panel","empty")
    def test_missing_geometry(self):self.rejected("search3d")
    def test_missing_priors(self):
        p=self.d/"bad.json"
        save(p,{"queries":[{"seq":"ACU"}]})
        self.rejected("search","--manifest",str(p),"--contract","std_only")
    def test_fasta_only(self):self.rejected("search","--contract","full_evidence","--fasta","empty.fa")
    def test_missing_cache(self):self.rejected("inspect","--verify-cache")
    def test_reject_wrong_type(self):self.assertRaises(TypeError,full_files,object())
    def test_closed(self):
        e=RTBMEngine(out_dir=self.d)
        e.close()
        e.close()
        self.assertRaises(RuntimeError,e.search_std)
    def test_invalid_api(self):
        with RTBMEngine(out_dir=self.d) as e:
            self.assertRaises(ValueError,e.search_full,mode="deterministic")
            self.assertRaises(ValueError,e.search_std,backend="cpu4")
            self.assertRaises(ValueError,e.rfam,"dev60",backend="cuda")
            self.assertRaises(ValueError,e.search3d,None,mode="exact")

@unittest.skipUnless(os.environ.get('ULTRA_RTBM_MANIFEST'),"requires the pinned dev panel")
class Development(unittest.TestCase):
    def setUp(self):
        cpu_only()
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
    def tearDown(self):cpu_only()
    def test_reference_contracts(self):
        a=Assets()
        q=load(a.PROJ/"dev60_manifest.json")['queries'][4]
        with RTBMEngine(out_dir=self.d,workers=1) as e:
            x=e.search_full([q['key']],backend='cpu-ref')
            y=e.search_std([q['key']],backend='cpu-ref',export=True)
            self.assertIsInstance(x,ultra_rtbm.FullEvidenceV1)
            self.assertIsInstance(y,ultra_rtbm.StandardV1)
            self.assertNotEqual(x.run_id,y.run_id)
            self.assertEqual(len(full_files(x)),1)
            self.assertRaises(TypeError,full_files,y)
            self.assertRaises(ValueError,e.search_std,[],backend='cpu-ref')
            self.assertRaises(ValueError,e.search_full,['unknown'],backend='cpu-ref')
            self.assertRaises(ValueError,e.search_std,[q['key']]*2,backend='cpu-ref')
            for obj,ref,n in ((x,'A',3),(y,'S',1)):
                files=[p for p in obj.directory.iterdir() if p.name!='run_manifest.json']
                self.assertEqual(len(files),n)
                for p in files:
                    self.assertEqual(digest(p),digest(a.p1/'track1_cpu_exact/runs/1'/ref/p.name))
            self.assertTrue(y.arrays[q['key']]['scores'].flags.writeable)
    def test_single_writer_lock(self):
        from ultra_rtbm import cache
        p=self.d/'cache'
        with (self.d/'.cache.lock').open('w') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError,'concurrent'):
                cache.build(Assets(),p)
        self.assertFalse(p.exists())
        p.mkdir()
        save(p/'manifest.json',{})
        self.assertRaises(FileExistsError,cache.build,Assets(),p)
    @unittest.skipUnless(os.environ.get("ULTRA_RTBM_TEST_CACHE"),"real mmap required")
    def test_cache_damage(self):
        from ultra_rtbm import reference,cache
        a=Assets()
        a.search()
        e=reference.engine(a)
        source=Path(os.environ['ULTRA_RTBM_TEST_CACHE'])
        b,meta=cache.read(e,source)
        self.assertEqual(meta['rows'],7695)
        self.assertTrue(all(not v.flags.writeable for v in b.values()))
        self.assertRaises(ValueError,b['geom'].__setitem__,0,1)
        for name in ('geom_offsets','unit_offsets','blocks_offsets','pairs_offsets'):
            bad=b.copy()
            bad[name]=b[name].copy()
            bad[name][-1]+=1
            self.assertRaises(ValueError,cache.checked_index,e,bad)
        bad=b.copy()
        bad['pairs']=b['pairs'].copy()
        bad['pairs'][0]=9999999
        self.assertRaises(ValueError,cache.checked_index,e,bad)
        path=self.d/'bad'
        path.mkdir()
        manifest=load(source/'manifest.json')
        save(path/'manifest.json',dict(manifest,schema='old'))
        self.assertRaisesRegex(ValueError,"stale",cache.read,e,path)
        save(path/'manifest.json',manifest)
        self.assertRaisesRegex(ValueError,"missing",cache.read,e,path)
        for name in cache.TYPES:(path/(name+'.bin')).touch()
        self.assertRaisesRegex(ValueError,'size',cache.read,e,path)
        key=next(iter(manifest["files"]))
        with (path/(key+'.bin')).open('wb') as f:f.truncate(manifest["files"][key]["bytes"])
        self.assertRaisesRegex(ValueError,'checksum',cache.read,e,path)
    @unittest.skipUnless(os.environ.get('ULTRA_RTBM_GEOM3D_ADAPTER'),"3A adapter required")
    def test_real_cpu_only_lease(self):
        from ultra_rtbm.geom3d_engine import GeometryLeaseError
        x=np.arange(36,dtype='f4').reshape(12,3)%7
        batch=dict(q_coords=x[:6],q_off=np.array([0,3,6]),q_rows=np.array([12,8]),
                   tpl_coords=x[6:],tpl_off=np.array([0,3,6]),tpl_rows=np.array([3,5]),
                   q_scales=np.array([.5,.4],'f4'))
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"),"")
        with RTBMEngine(out_dir=self.d) as e:
            self.assertRaises(RuntimeError,e.search3d,batch,backend="cuda")
            self.assertRaises(ValueError,e.search3d,{},backend="cpu4")
            with e.search3d_borrowed(batch,backend="cpu4") as view:
                generation=view.generation
                paths=view["paths"]
                self.assertFalse(paths.flags.writeable)
                self.assertRaises(GeometryLeaseError,e.search3d,batch,backend='cpu4')
                self.assertRaises(GeometryLeaseError,e.close)
                owned=view.copy()
            self.assertRaises(GeometryLeaseError,len,view)
            self.assertRaises(GeometryLeaseError,np.asarray,paths)
            with e.search3d_borrowed(batch,backend="cpu4") as view2:
                self.assertGreater(view2.generation,generation)
                self.assertRaises(GeometryLeaseError,len,paths)
            fresh=e.search3d(batch,backend="auto",export=True)
            self.assertEqual(e.last_manifest['resolved_backend'],'cpu4')
            self.assertTrue(e.last_manifest['fallback_reason'])
            for name in ('result','paths','cuts','best_tm','order'):
                self.assertEqual(fresh[name].tobytes(),owned[name].tobytes())
                self.assertTrue(fresh[name].flags.owndata)
            self.assertEqual(len(list(self.d.glob("*/run_manifest.json"))),3)
if __name__=='__main__':unittest.main()

