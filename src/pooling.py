"""Combine independent top-k lists, hide rank, shuffle and validate labels."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from random import Random

SEED = 20260605


def pool(queries, documents, *runs, depth=10):
    by_id = {d["doc_id"]: d for d in documents}
    rng = Random(SEED)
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


def load_qrels(path, rows):
    expected = {(r["query_id"], r["doc_id"]): r["signature"] for r in rows}
    labels = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for r in reader:
            pair = r["query_id"], r["doc_id"]
            if pair in labels or pair not in expected:
                raise ValueError(f"Дубль или неизвестная пара: {pair}")
            if r.get("signature") != expected[pair]:
                raise ValueError(f"Изменились текст, запрос или идентификатор: {pair}")
            if r.get("relevance") not in {"0", "1", "2"}:
                raise ValueError(f"Нужна оценка 0, 1 или 2 для {pair}")
            labels[pair] = int(r["relevance"])
    if len(labels) != len(expected):
        raise ValueError(f"Не хватает {len(expected) - len(labels)} оценок для пула")
    qrels = {}
    for (qid, did), grade in labels.items():
        qrels.setdefault(qid, {})[did] = grade
    return qrels
