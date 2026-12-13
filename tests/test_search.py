import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.bm25 import BM25
from src.inverted_index import InvertedIndex, tokenize
from src.evaluation import evaluate
from src.metrics import average_precision, ndcg_at_k, reciprocal_rank
from scripts.annotation import load_qrels
from scripts.pooling import pool


def doc(did, abstract, title=""):
    return {"doc_id": did, "abstract": abstract, "title": title, "url": ""}


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.docs = [doc("b", "cat cat dog"), doc("a", "cat"), doc("c", "bird fish")]

    def test_tokens(self):
        self.assertEqual(tokenize("C++ / BERT-base,_ML 25 ПрИвеТ!"),
                         ["c", "bert", "base", "ml", "25", "привет"])

    def test_index(self):
        idx = InvertedIndex(self.docs)
        self.assertEqual(idx.postings["cat"], {"b": 2, "a": 1})
        self.assertEqual(idx.lengths, {"a": 1, "b": 3, "c": 2})
        self.assertEqual(idx.avgdl, 2)

    def test_bm25_by_hand(self):
        # N=3, df=2, avgdl=2. Independent calculation for both cat postings.
        model = BM25().fit(self.docs)
        scores = dict(model.search("cat"))
        self.assertEqual(set(scores), {"a", "b"})
        self.assertAlmostEqual(scores["a"], math.log(1.6) * 2.5 / (1 + 0.9375))
        self.assertAlmostEqual(scores["b"], math.log(1.6) * 5 / (2 + 2.0625))
        # 2.5/1.9375 > 5/4.0625. Length normalization outweighs the repeated word.
        self.assertEqual(model.search("cat", 1), [("a", scores["a"])])
        self.assertAlmostEqual(dict(model.search("cat cat"))["a"], 2 * scores["a"])

    def test_length_penalty(self):
        docs = [doc("a", "cat dog bird fish"), doc("b", "cat")]
        self.assertEqual(BM25().fit(docs).search("cat")[0][0], "b")
        self.assertEqual(BM25(b=0).fit(docs).search("cat")[0][0], "a")

    def test_ties_and_refit(self):
        model = BM25().fit([doc("z", "a"), doc("b", "a")])
        self.assertEqual([x[0] for x in model.search("a")], ["b", "z"])
        self.assertEqual(model.fit(self.docs).search("a"), [])

    def test_no_hits(self):
        for docs in [[], [doc("empty", "")], self.docs]:
            model = BM25().fit(docs)
            for q in ["", "...", "missing"]:
                self.assertEqual(model.search(q), [])
            self.assertEqual(model.search("cat", k=0), [])

    def test_title_variant(self):
        docs = [doc("a", "dog", "cat")]
        self.assertEqual(BM25(title_weight=3).fit(docs).index.lengths["a"], 4)
        self.assertEqual(BM25(title_weight=0).fit(docs).search("cat"), [])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            BM25().fit(self.docs * 2)
        with self.assertRaises(ValueError):
            BM25(b=1.1)
        with self.assertRaises(RuntimeError):
            BM25().search("cat")


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_unretrieved_hits(self):
        rels = {"a": 2, "b": 1, "c": 1, "d": 0}
        ranked = ["x", "b", "a"]
        ideal = 3 + 1 / math.log2(3) + .5
        self.assertAlmostEqual(ndcg_at_k(ranked, rels), (1 / math.log2(3) + 1.5) / ideal)
        self.assertEqual(ndcg_at_k(ranked, rels, 1), 0)
        self.assertAlmostEqual(average_precision(ranked, rels), (.5 + 2/3) / 3)
        self.assertEqual(reciprocal_rank(ranked, rels), .5)

    def test_zero_positive(self):
        for fn in [ndcg_at_k, average_precision, reciprocal_rank]:
            self.assertEqual(fn(["a"], {"a": 0}), 0)
            self.assertEqual(fn([], {"a": 2}), 0)

    def test_pool_and_evaluation(self):
        queries = [{"query_id": "q", "query": "cat", "intent": "cats"}]
        docs = [doc("a", "cat"), doc("b", "dog"), doc("c", "bird")]
        first = {"q": [("a", 9), ("b", 6), ("c", 1)]}
        other = {"q": [("b", 8), ("a", 4)]}
        rows = pool(queries, docs, first, other, depth=2)
        self.assertEqual(rows, pool(queries, docs, other, first, depth=2))
        self.assertEqual(sorted(r["doc_id"] for r in rows), ["a", "b"])
        self.assertTrue(all("score" not in r and "rank" not in r for r in rows))
        header = "query_id\tdoc_id\trelevance\tsignature\n"
        lines = [f"q\t{r['doc_id']}\t{int(r['doc_id']=='a')}\t{r['signature']}\n" for r in rows]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "qrels.tsv"
            path.write_text(header + "".join(lines))
            labels = load_qrels(path, rows)
            got = evaluate(BM25().fit(docs), queries, labels)
            self.assertEqual(got["summary"], {"nDCG@10": 1, "MAP": 1, "MRR": 1})
            sig = next(r["signature"] for r in rows if r["doc_id"] == "a")
            for bad in [lines[:1], lines * 2, ["q\tx\t1\tunknown\n"],
                        ["q\ta\t2\twrong\n"], [f"q\ta\t4\t{sig}\n"]]:
                path.write_text(header + "".join(bad))
                with self.assertRaises(ValueError):
                    load_qrels(path, rows)


if __name__ == "__main__":
    unittest.main()
