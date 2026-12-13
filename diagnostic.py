"""Known-item check: can a title retrieve its own abstract? No human qrels."""
import csv
from pathlib import Path
from statistics import mean

from prepare_data import sample_key
from src.bm25 import BM25
from src.data import load_corpus
from src.metrics import reciprocal_rank


def check(documents, n=200):
    # A separate hash namespace avoids reusing the ordering of corpus sampling.
    items = sorted(documents, key=lambda d: sample_key("diag:" + d["doc_id"]))[:n]
    model = BM25(title_weight=0).fit(documents)
    rows = []
    for doc in items:
        target = doc["doc_id"]
        hits = [doc_id for doc_id, _ in model.search(doc["title"], k=100)]
        rank = hits.index(target) + 1 if target in hits else None
        rows.append({"doc_id": target, "rank_at_100": rank, "hit1": int(rank == 1),
                     "hit10": int(target in hits[:10]), "rr100": reciprocal_rank(hits, {target: 1})})
    return rows


if __name__ == "__main__":
    results = check(load_corpus())
    Path("results").mkdir(exist_ok=True)
    with open("results/diagnostic.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print({k: mean(r[k] for r in results) for k in ["hit1", "hit10", "rr100"]})
