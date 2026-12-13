"""Validate graded judgments exported from the blind annotation form."""
import argparse
import csv
from pathlib import Path

from src.data import read_jsonl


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qrels", type=Path, nargs="?", default=Path("data/qrels.tsv"))
    parser.add_argument("--pool", type=Path, default=Path("results/pool.jsonl"))
    args = parser.parse_args()
    labels = load_qrels(args.qrels, read_jsonl(args.pool))
    print("Запросов", len(labels), "· оценок", sum(map(len, labels.values())))
