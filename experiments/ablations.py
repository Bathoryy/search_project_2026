"""Compare BM25 and title3 on the same judged queries."""
import json
from pathlib import Path

from src.statistics import paired_permutation_test


def compare(report, candidate="title3"):
    def scores(system):
        return {qid: row["nDCG@10"] for qid, row in report[system]["per_query"].items()}

    return paired_permutation_test(scores("bm25"), scores(candidate))


if __name__ == "__main__":
    path = Path("results/metrics.json")
    if not path.exists():
        raise SystemExit("Сначала запустите python reproduce.py с полной разметкой.")
    print("title3 vs BM25 · nDCG@10", compare(json.loads(path.read_text(encoding="utf-8"))))
