"""Integration test on a tiny controlled fixture, isolated from project data."""
import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data import read_jsonl
from src.download import sha256


class ReproduceTest(unittest.TestCase):
    def test_scored_pipeline(self):
        script = Path(__file__).resolve().parents[1] / "reproduce.py"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            corpus = data / "corpus.jsonl"
            docs = [{"doc_id": key, "title": title, "abstract": "paper", "url": ""}
                    for key, title in [("a", "cat"), ("b", "dog")]]
            corpus.write_text("\n".join(map(json.dumps, docs)), encoding="utf-8")
            (data / "manifest.json").write_text(json.dumps({"sha256": sha256(corpus)}))
            (data / "queries.jsonl").write_text(json.dumps(
                {"query_id": "q", "query": "cat paper", "intent": "cat"}))

            def run():
                subprocess.run([sys.executable, str(script)], cwd=root, check=True, capture_output=True)

            run()
            pool = read_jsonl(root / "results/pool.jsonl")
            self.assertEqual(len(pool), 2)
            result_file = root / "results/metrics.json"
            self.assertFalse(result_file.exists())
            with (data / "qrels.tsv").open("w", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(["query_id", "doc_id", "relevance", "signature"])
                for r in pool:
                    grade = 2 if r["doc_id"] == "a" else 0
                    writer.writerow(["q", r["doc_id"], grade, r["signature"]])
            run()
            report = json.loads(result_file.read_text())
            for name in ["bm25", "title3"]:
                self.assertEqual(report[name]["summary"], {"nDCG@10": 1, "MAP": 1, "MRR": 1})
