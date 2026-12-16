from time import perf_counter
import numpy as np
from .metrics import metrics


def evaluate(retriever,queries,qrels,k=100):
    if not queries: raise ValueError('Empty query set')
    rows={}; runs={}; times=[]
    retriever.search(queries[0]['text'],k)
    for q in queries:
        start=perf_counter(); ranking=retriever.search(q['text'],k); times.append((perf_counter()-start)*1000)
        qid=q['query_id']; rows[qid]=metrics(ranking,qrels[qid]); runs[qid]=ranking
    return rows,runs,{'p50_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))}


def summarize(rows):
    return {key:float(np.mean([r[key] for r in rows.values()])) for key in next(iter(rows.values()))}
