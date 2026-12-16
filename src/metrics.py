import math


def metrics(ranking,qrels,k=10):
    if k<=0: raise ValueError('k must be positive')
    ids=list(dict.fromkeys(d for d,_ in ranking))
    grades=[qrels.get(d,0) for d in ids[:k]]
    ideal=sorted(qrels.values(),reverse=True)[:k]
    def dcg(values): return sum((2**g-1)/math.log2(i+2) for i,g in enumerate(values))
    relevant=sum(g>0 for g in qrels.values())
    hits=0; ap=0.; rr=0.
    for i,d in enumerate(ids,1):
        if qrels.get(d,0)>0:
            hits+=1; ap+=hits/i
            if not rr: rr=1/i
    return {f'ndcg@{k}':dcg(grades)/dcg(ideal) if dcg(ideal) else 0.,
            'ap':ap/relevant if relevant else 0.,'rr':rr,
            f'recall@{k}':sum(g>0 for g in grades)/relevant if relevant else 0.,
            f'judged@{k}':sum(d in qrels for d in ids[:k])/k}
