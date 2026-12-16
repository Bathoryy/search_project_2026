import unittest
import numpy as np
from src.ann.flat import Flat
from src.ann.ivf import IVF
from src.ann.pq import PQ
from src.ann.ivfpq import IVFPQ
from src.embeddings import normalize

class TestANN(unittest.TestCase):
    def setUp(self):
        self.x=normalize(np.random.default_rng(42).normal(size=(80,16))); self.ids=[str(i) for i in range(len(self.x))]; self.q=self.x[2]
    def test_ivf_exhaustive(self):
        exact=Flat().fit(self.ids,self.x).search(self.q,10)
        approx=IVF(4,4).fit(self.ids,self.x).search(self.q,10)
        self.assertEqual([d for d,_ in exact],[d for d,_ in approx])
    def test_pq_adc(self):
        p=PQ(4,8).fit(self.ids,self.x); decoded=p.quantizer.decode(p.codes)
        expected=((decoded-self.q)**2).sum(1)
        np.testing.assert_allclose(p.quantizer.distances(self.q,p.codes),expected,atol=1e-6)
        self.assertLess(p.memory_bytes,self.x.nbytes)
        self.assertEqual(len(p.search(self.q,10)),10)
    def test_ivfpq_residual(self):
        p=IVFPQ(4,4,4,8).fit(self.ids,self.x); decoded=p.quantizer.decode(p.codes)
        for i,idx in enumerate(p.lists): decoded[idx]+=p.centers[i]
        expected=((decoded-self.q)**2).sum(1)
        ranking=p.search(self.q,10); self.assertEqual(p.work,len(self.x))
        self.assertEqual([d for d,_ in ranking],[self.ids[i] for i in np.argsort(expected)[:10]])
        for d,score in ranking: self.assertAlmostEqual(-score,float(expected[int(d)]),places=5)
        self.assertFalse(hasattr(p,'vectors'))
    def test_invalid(self):
        with self.assertRaises(ValueError): PQ(3,8).fit(self.ids,self.x)
