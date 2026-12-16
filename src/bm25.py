import math
from collections import defaultdict
from .inverted_index import InvertedIndex, rank, tokenize


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError('Invalid BM25 parameters')
        self.k1, self.b = k1, b

    def fit(self, documents):
        self.index = InvertedIndex().fit(documents)
        return self

    def search(self, query, k=100):
        scores = defaultdict(float)
        idx = self.index
        for term in sorted(set(tokenize(query))):
            posting = idx.postings.get(term, {})
            df = len(posting)
            idf = math.log1p((idx.n-df+0.5)/(df+0.5))
            for doc_id, tf in posting.items():
                norm = self.k1*(1-self.b+self.b*idx.lengths[doc_id]/idx.avgdl)
                scores[doc_id] += idf*tf*(self.k1+1)/(tf+norm)
        return rank(scores,k)


class WeightedBM25:
    def __init__(self, base, title, k1=1.2, b=0.75, title_weight=0):
        self.body=BM25(k1,b); self.body.index=base.index
        self.title=BM25(k1,b); self.title.index=title.index
        self.title_weight=title_weight

    def search(self, query, k=100):
        scores=dict(self.body.search(query, self.body.index.n))
        if self.title_weight:
            for d,s in self.title.search(query,self.title.index.n):
                scores[d]=scores.get(d,0)+self.title_weight*s
        return rank(scores,k)
