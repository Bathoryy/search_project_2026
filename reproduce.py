"""Rebuild the index, retrieval runs and blind judging pool, then score if labeled."""
import argparse
import json
from pathlib import Path

from prepare_data import prepare
from src.bm25 import BM25
from src.data import CORPUS, load_corpus, load_queries
from src.metrics import evaluate
from src.pooling import load_qrels, pool, write_pool

OUT = Path("results")


def rank(model, queries, name):
    runs = {q["query_id"]: model.search(q["query"], k=100) for q in queries}
    with (OUT / f"{name}.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("query_id\tdoc_id\trank\tscore\n")
        for qid, hits in runs.items():
            for i, (doc, score) in enumerate(hits, 1):
                f.write(f"{qid}\t{doc}\t{i}\t{score:.10f}\n")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true", help="Собрать корпус из Parquet")
    parser.add_argument("--qrels", type=Path, default=Path("data/qrels.tsv"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.from_source or not CORPUS.exists():
        prepare()
    docs, queries = load_corpus(), load_queries()
    print(f"{len(docs)} документов, {len(queries)} запросов", flush=True)
    title3 = BM25(title_weight=3).fit(docs)
    other = rank(title3, queries, "title3")
    del title3
    model = BM25().fit(docs)
    base = rank(model, queries, "bm25")
    rows = pool(queries, docs, base, other)
    write_pool(rows)
    print(f"BM25 и title3: выдачи в {OUT}. Пар для разметки: {len(rows)}.")
    if not args.qrels.exists():
        if args.qrels != Path("data/qrels.tsv"):
            raise FileNotFoundError(args.qrels)
        print("Разметки пока нет. Для разметки запустите python app.py")
        return
    qrels = load_qrels(args.qrels, rows)
    results = evaluate(model, queries, qrels, depth=len(docs))
    del model
    comparison = evaluate(BM25(title_weight=3).fit(docs), queries, qrels, depth=len(docs))
    report = {"bm25": results, "title3": comparison}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: row["summary"] for name, row in report.items()})


if __name__ == "__main__":
    main()
