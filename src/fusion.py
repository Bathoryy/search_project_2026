from collections import defaultdict
from .inverted_index import rank


def rrf(rankings, k=100, c=60):
    if c < 0: raise ValueError('c must be nonnegative')
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for i,(doc_id,_) in enumerate(ranking,1):
            if doc_id not in seen:
                scores[doc_id] += 1/(c+i)
                seen.add(doc_id)
    return rank(scores,k)


def convex(rankings, k=100, alpha=0.5):
    if len(rankings)!=2 or not 0<=alpha<=1: raise ValueError('Two rankings and alpha in [0,1] required')
    scores=defaultdict(float)
    for ranking,weight in zip(rankings,(alpha,1-alpha)):
        values=dict(ranking)
        if not values: continue
        lo,hi=min(values.values()),max(values.values())
        for d,s in values.items():
            scores[d]+=weight*((s-lo)/(hi-lo) if hi>lo else 1.0)
    return rank(scores,k)
