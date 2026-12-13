"""Okapi BM25 on the hand-built inverted index."""
import heapq
import math
from collections import Counter, defaultdict

from .inverted_index import InvertedIndex, tokenize


class BM25:
    def __init__(self, k1=1.5, b=0.75, title_weight=1):
        if not math.isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
            raise ValueError("Expected finite k1 >= 0 and b in [0, 1]")
        self.k1, self.b, self.title_weight = k1, b, title_weight
        self.index = None

    def fit(self, documents):
        self.index = InvertedIndex(documents, self.title_weight)
        avg = self.index.avgdl or 1.0
        self.norm = {
            doc_id: self.k1 * (1 - self.b + self.b * length / avg)
            for doc_id, length in self.index.lengths.items()
        }
        return self

    def idf(self, term):
        df = len(self.index.postings.get(term, {}))
        return math.log1p((self.index.n - df + 0.5) / (df + 0.5))

    def search(self, query, k=100):
        """Return at most k positive matches as [(doc_id, score), ...]."""
        if self.index is None:
            raise RuntimeError("Call fit(documents) before search()")
        if k <= 0:
            return []
        scores = defaultdict(float)
        for term, qtf in Counter(tokenize(query)).items():
            postings = self.index.postings.get(term)
            if not postings:
                continue
            weight = self.idf(term) * qtf * (self.k1 + 1)
            for doc_id, tf in postings.items():
                scores[doc_id] += weight * tf / (tf + self.norm[doc_id])
        return heapq.nsmallest(k, scores.items(), key=lambda hit: (-hit[1], hit[0]))
