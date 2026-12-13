import unittest

from experiments.ablations import compare
from experiments.error_analysis import lowest_queries
from src.pipeline import build_retriever, load_config
from src.statistics import paired_permutation_test


class ExperimentTest(unittest.TestCase):
    def test_default_config(self):
        config = load_config()
        self.assertEqual((config["retrieval_depth"], config["pool_depth"]), (100, 10))
        model = build_retriever([{"doc_id": "d", "title": "cat", "abstract": "dog"}], config)
        self.assertEqual((model.k1, model.b), (1.5, 0.75))
        self.assertEqual(model.search("cat")[0][0], "d")

    def test_comparison(self):
        same = {"q01": 0.5, "q02": 0.25}
        self.assertEqual(paired_permutation_test(same, same, trials=100),
                         {"mean_delta": 0, "p_value": 1})
        with self.assertRaises(ValueError):
            paired_permutation_test(same, {"q01": 0.5})
        report = {"bm25": {"per_query": {"q01": {"nDCG@10": .5}, "q02": {"nDCG@10": .25}}},
                  "title3": {"per_query": {"q02": {"nDCG@10": .75}, "q01": {"nDCG@10": .5}}}}
        self.assertEqual(compare(report), {"mean_delta": .25, "p_value": 1})
        self.assertEqual(lowest_queries(report, k=1), ["q02"])
