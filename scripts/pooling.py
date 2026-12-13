"""Combine independent top-k lists, hide rank, and shuffle candidates."""
import json
from hashlib import sha256
from pathlib import Path
from random import Random

SEED = 20260605


def pool(queries, documents, *runs, depth=10, seed=SEED):
    by_id = {d["doc_id"]: d for d in documents}
    rng = Random(seed)
    rows = []
    for q in queries:
        qid = q["query_id"]
        candidates = sorted({doc for run in runs for doc, _ in run[qid][:depth]})
        rng.shuffle(candidates)
        for doc_id in candidates:
            doc = by_id[doc_id]
            # Detect judgments imported after a query or a document has changed.
            key = [qid, q["query"], q["intent"], doc_id, doc["title"], doc["abstract"]]
            signature = sha256(json.dumps(key).encode()).hexdigest()[:16]
            rows.append({**q, "doc_id": doc_id, "title": doc["title"],
                         "abstract": doc["abstract"], "url": doc["url"],
                         "signature": signature})
    return rows


def write_pool(rows, path=Path("results/pool.jsonl")):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
