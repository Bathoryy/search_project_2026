"""Locate low-scoring BM25 queries for manual inspection after judging."""
import csv
import json
from pathlib import Path

from src.data import load_queries


def lowest_queries(report, k=5):
    rows = report["bm25"]["per_query"]
    return sorted(rows, key=lambda qid: (rows[qid]["nDCG@10"], qid))[:k]


if __name__ == "__main__":
    path = Path("results/metrics.json")
    if not path.exists():
        raise SystemExit("Сначала запустите python reproduce.py с полной разметкой.")
    report = json.loads(path.read_text(encoding="utf-8"))
    queries = {q["query_id"]: q["query"] for q in load_queries()}
    with open("results/bm25.tsv", encoding="utf-8") as f:
        top = {r["query_id"]: r["doc_id"] for r in csv.DictReader(f, delimiter="\t")
               if r["rank"] == "1"}
    for qid in lowest_queries(report):
        row = report["bm25"]["per_query"][qid]
        url = f"https://arxiv.org/abs/{top[qid]}" if qid in top else "Нет совпадений"
        print(qid, queries[qid], "· nDCG@10", row["nDCG@10"], "·", url)
