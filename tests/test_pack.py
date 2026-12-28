"""Adversarial tests for exact, query-local pack options."""
import unittest
from unittest.mock import patch
import numpy as np
import tempfile
from pathlib import Path
from ultra_rtbm import RTBMEngine
from ultra_rtbm.pack_opt_adapter import PARTS, PackAdapter, parse

class PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=RTBMEngine(workers=1,pack_options='all')
        cls.s=cls.engine._prepare('cpu-exact')
        cls.e=cls.s.e
        cls.opt=cls.s.packer
    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
    def test_parse(self):
        self.assertEqual(parse('off'),())
        self.assertEqual(parse('all'),PARTS)
        self.assertEqual(parse('fill,uid'),('uid','fill'))
        for flag in ('',',','x','UID','uid,uid','medoid,all','off,fill',5):
            self.assertRaises(ValueError,parse,flag)
        with tempfile.TemporaryDirectory() as d,RTBMEngine(workers=1,out_dir=d,pack_options="uid") as obj:
            self.assertRaises(ValueError,obj.search_std)
            self.assertRaises(ValueError,obj.search_full,backend='cpu-ref')
            self.assertFalse(list(Path(d).iterdir()))
    def test_query_isolation(self):
        e,opt=self.e,self.opt
        before=[e.pre_u,e.nominate,e.medoid,e.features,e.fill]
        q1,q2=object(),object()
        h=object()
        with patch.object(e,'pre_u',side_effect=lambda *args:object()) as raw:
            with self.assertRaisesRegex(RuntimeError,'already active'):
                with opt.query(PARTS,prepared=(q1,{7:h})):
                    self.assertIs(e.pre_u(q1,7),h)
                    self.assertIsNot(e.pre_u(q2,7),h)
                    self.assertEqual(raw.call_count,1)
                    with opt.query(('uid',)):pass
            self.assertIsNone(opt._q)
            self.assertEqual(opt._h,{})
            self.assertFalse(opt.active)
            with opt.query(('uid',)):
                self.assertIsNot(e.pre_u(q1,7),h)
                self.assertEqual(opt.misses,1)
        self.assertEqual(before,[e.pre_u,e.nominate,e.medoid,e.features,e.fill])
    def test_rank_still_rejects_corrupt_map(self):
        e,opt=self.e,self.opt
        a=e.Q[0]
        with self.assertRaises(AssertionError):
            with opt.query(PARTS):
                q,z=e.alignall(a)
                z['decision']=np.ones(len(z['tier']),'u1')
                z['retrieval_rank']=np.zeros(len(z['tier']),'i4')
                i,j=e.nominate(z,1,set())[0]
                z['pair_map'][i,:]=-2
                e.counts.fill(0)
                e.finish(a,z,q)
        self.assertEqual(e.counts[0],1)
        self.assertEqual(opt._h,{})
        self.assertIsNone(opt._order)
    def test_two_tiers(self):
        e,opt=self.e,self.opt
        # Construct ties, repeated units, repeated structures, used PDB and overflow.
        keep=[]
        units=set()
        pdbs=set()
        for j in e.rows:
            row=e.A[j]
            if row['pdb'] not in pdbs and int(e.units[j]) not in units:
                keep.append(j)
                pdbs.add(row['pdb'])
                units.add(int(e.units[j]))
            if len(keep)==32:break
        self.assertEqual(len(keep),32)
        synthetic=e.units.copy()
        synthetic[keep[6]]=synthetic[keep[3]]
        with patch.object(e,"units",synthetic):
            self.check_nomination(keep)
    def check_nomination(self,keep):
        e,opt=self.e,self.opt
        for indices in ([],keep[:1],keep+[keep[3]]+keep):
            n=len(indices)
            def args():
                return dict(eligible_rows=np.array(indices,'i4'),n_usable=np.where(np.arange(n)==1,1,4),
                            retrieval=np.zeros(n,'f'),tier=np.where(np.arange(n)>=33,2,1),
                            decision=np.ones(n,'u1'),retrieval_rank=np.zeros(n,'i4'))
            used={e.A[keep[2]]['pdb']}
            a,b=args(),args()
            ref=[e.nominate(a,tier,used) for tier in (1,2)]
            with opt.query(('nominate',)):
                out=[e.nominate(b,tier,used) for tier in (1,2)]
            self.assertEqual(out,ref)
            if n>32:
                self.assertEqual([len(o)for o in out],[20,20])
                self.assertTrue({2,3,4,5,6,7}<=set(b['decision']))
            for k in a:self.assertEqual(a[k].tobytes(),b[k].tobytes())
    def test_svd_and_block_boundary(self):
        rng=np.random.default_rng(935)
        for n in (1,2,14,15,20):
            x=rng.normal(size=(n,23,3,3))
            x[:,::5,2]=np.nan
            x[0,:,2]=np.nan
            orig=self.e.medoid(x)
            with self.opt.query(('medoid',)):
                new=self.e.medoid(x)
            self.assertEqual(orig.dtype,new.dtype)
            self.assertEqual(orig.tobytes(),new.tobytes())
if __name__=='__main__':unittest.main()
