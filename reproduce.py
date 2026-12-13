"""Rebuild the index, retrieval runs and blind judging pool, then score if labeled."""
import argparse
import json
from pathlib import Path

from experiments.baseline import rank
from scripts.annotation import load_qrels
from scripts.pooling import pool, write_pool
from scripts.prepare_data import prepare
from scripts.prepare_queries import prepare_queries
from src.data import CORPUS, load_corpus
from src.evaluation import evaluate
from src.pipeline import DEFAULT_CONFIG, build_retriever, load_config

OUT = Path("results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-source", action="store_true", help="Собрать корпус из Parquet")
    parser.add_argument("--qrels", type=Path, default=Path("data/qrels.tsv"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    OUT.mkdir(exist_ok=True)
    if args.from_source or not CORPUS.exists():
        prepare()
    docs, queries = load_corpus(), prepare_queries()
    print(f"{len(docs)} документов, {len(queries)} запросов", flush=True)
    title3 = build_retriever(docs, config, title_weight=3)
    other = rank(title3, queries, "title3", config["retrieval_depth"], OUT)
    del title3
    model = build_retriever(docs, config)
    base = rank(model, queries, "bm25", config["retrieval_depth"], OUT)
    rows = pool(queries, docs, base, other, depth=config["pool_depth"], seed=config["seed"])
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
    comparison = evaluate(build_retriever(docs, config, title_weight=3), queries, qrels, depth=len(docs))
    report = {"bm25": results, "title3": comparison}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: row["summary"] for name, row in report.items()})


if __name__ == "__main__":
    main()
