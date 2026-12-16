import unittest
from src.fusion import rrf,convex
from src.pipeline import Pipeline

class Static:
    def __init__(self,items): self.items=items
    def search(self,q,k): return self.items[:k]

class Reverse:
    def rerank(self,q,candidates,docs,k): return candidates[::-1][:k]

class TestFusion(unittest.TestCase):
    def test_rrf(self):
        self.assertEqual(rrf([[('a',1),('b',0)],[('b',1)]])[0][0],'b')
    def test_convex(self):
        x=convex([[('a',2),('b',1)],[('b',7),('c',1)]],alpha=.25)
        self.assertEqual(x[0],('b',.75))
    def test_rerank_preserves_tail(self):
        model=Pipeline([Static([('a',3),('b',2),('c',1)])],{},Reverse(),depth=2)
        self.assertEqual([d for d,_ in model.search('q',3)],['b','a','c'])
