"""Metrics on a fixed set of judgments. Grade 1 or 2 counts as relevant."""
from math import log2
from statistics import mean


def ndcg_at_k(ranking, rels, k=10):
    def dcg(grades):
        return sum((2**grade - 1) / log2(i + 1)
                   for i, grade in enumerate(grades, start=1))

    ideal = dcg(sorted(rels.values(), reverse=True)[:k])
    return dcg([rels.get(doc, 0) for doc in ranking[:k]]) / ideal if ideal else 0.0


def average_precision(ranking, rels):
    total = sum(g >= 1 for g in rels.values())
    hits, acc = 0, 0.0
    for i, doc in enumerate(ranking, 1):
        if rels.get(doc, 0) >= 1:
            hits += 1
            acc += hits / i
    return acc / total if total else 0.0


def reciprocal_rank(ranking, rels):
    for i, doc in enumerate(ranking, 1):
        if rels.get(doc, 0) >= 1:
            return 1.0 / i
    return 0.0


def evaluate(retriever, queries, qrels, depth=50_000):
    """Use the full positive-score ranking. Unjudged hits count as zero."""
    rows = {}
    for q in queries:
        qid = q["query_id"]
        rels = qrels[qid]
        docs = [doc for doc, score in retriever.search(q["query"], k=depth)]
        if len(set(docs)) != len(docs):
            raise ValueError(f"{qid}: duplicate documents in ranking")
        rows[qid] = {
            "nDCG@10": ndcg_at_k(docs, rels),
            "AP": average_precision(docs, rels),
            "RR": reciprocal_rank(docs, rels),
            "relevant_in_pool": sum(g >= 1 for g in rels.values()),
        }
    summary = {name: mean(r[m] for r in rows.values())
               for m, name in [("nDCG@10", "nDCG@10"), ("AP", "MAP"), ("RR", "MRR")]}
    return {"summary": summary, "per_query": rows}
