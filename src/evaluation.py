"""Evaluate a retriever against pooled judgments, with a per-query breakdown."""
from statistics import mean

from .metrics import average_precision, ndcg_at_k, reciprocal_rank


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
