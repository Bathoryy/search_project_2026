import re
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())


def rank(scores, k):
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:max(0,k)]


class InvertedIndex:
    def fit(self, documents):
        self.postings = defaultdict(dict)
        self.lengths = {}
        for doc_id, text in documents.items():
            tokens = tokenize(text)
            self.lengths[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term][doc_id] = count
        self.n = len(documents)
        self.avgdl = sum(self.lengths.values()) / max(1,self.n) or 1.0
        return self
