import math
import unittest
from src.metrics import metrics
from src.statistics import paired_test

class TestMetrics(unittest.TestCase):
    def test_graded(self):
        m=metrics([('b',1),('a',0)],{'a':2,'b':1,'c':0},2)
        self.assertAlmostEqual(m['ndcg@2'],(1+3/math.log2(3))/(3+1/math.log2(3)))
        self.assertEqual(m['ap'],1); self.assertEqual(m['rr'],1)
    def test_duplicates_unknown(self):
        m=metrics([('u',1),('a',0),('a',0)],{'a':2,'b':1},2)
        self.assertEqual(m['ap'],.25); self.assertEqual(m['recall@2'],.5); self.assertEqual(m['judged@2'],.5)
    def test_empty(self):
        self.assertEqual(metrics([],{'x':0})['ndcg@10'],0)
    def test_stats(self):
        a={'q':{'ndcg@10':1}}
        self.assertEqual(paired_test(a,a)['p_value'],1)
        with self.assertRaises(ValueError): paired_test({}, {})
