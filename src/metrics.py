"""Metrics on a fixed set of judgments. Grade 1 or 2 counts as relevant."""
from math import log2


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
