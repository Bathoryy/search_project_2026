import math
import unittest
from src.bm25 import BM25

class TestBM25(unittest.TestCase):
    def test_formula(self):
        b=BM25().fit({'a':'x x','b':'y y'})
        self.assertAlmostEqual(b.search('x')[0][1],math.log(2)*2*2.2/3.2)
        self.assertEqual(b.search('x x'),b.search('x'))
        self.assertEqual(b.search('notfound'),[])
    def test_ties(self):
        self.assertEqual([d for d,_ in BM25().fit({'z':'x','a':'x'}).search('x')],['a','z'])
