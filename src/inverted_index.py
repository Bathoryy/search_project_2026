"""Inverted index with term frequencies, without external search libraries."""
import re
from collections import Counter

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text):
    """Lowercase; split on any non-alphanumeric character (including _)."""
    return TOKEN.findall(text.lower())


class InvertedIndex:
    def __init__(self, documents, title_weight=1):
        if not isinstance(title_weight, int) or title_weight < 0:
            raise ValueError("title_weight must be a non-negative integer")
        self.postings = {}  # term -> {doc_id: tf}; df = len(postings[term])
        self.lengths = {}
        for doc in documents:
            doc_id = doc["doc_id"]
            if not isinstance(doc_id, str) or not doc_id or doc_id in self.lengths:
                raise ValueError(f"Invalid or duplicate doc_id: {doc_id!r}")
            words = tokenize(doc["title"]) * title_weight + tokenize(doc["abstract"])
            self.lengths[doc_id] = len(words)
            for word, freq in Counter(words).items():
                self.postings.setdefault(word, {})[doc_id] = freq
        self.n = len(self.lengths)
        self.avgdl = sum(self.lengths.values()) / self.n if self.n else 0.0
