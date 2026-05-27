"""TF-IDF retriever over the DocumentStore.

Production: swap with embedding model (e.g. sentence-transformers) and vector
DB. The interface (`retrieve(query, k)`) stays identical.
"""

from __future__ import annotations
import math
import re
from collections import Counter

from .document_store import DocumentStore, Document


_TOKEN_RE = re.compile(r"[A-Za-z가-힣0-9]+")


def tokenize(text: str) -> list:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class TFIDFRetriever:
    def __init__(self, store: DocumentStore):
        self.store = store
        self._fit()

    def _fit(self):
        docs = self.store.all()
        self.doc_ids = [d.doc_id for d in docs]
        self.doc_tokens = {d.doc_id: tokenize(d.title + " " + d.body) for d in docs}

        # Document frequencies
        self.df: Counter = Counter()
        for tokens in self.doc_tokens.values():
            for t in set(tokens):
                self.df[t] += 1
        self.n_docs = max(len(docs), 1)

        # Per-doc TF-IDF vectors (as sparse dicts)
        self.doc_vecs: dict = {}
        for doc_id, tokens in self.doc_tokens.items():
            self.doc_vecs[doc_id] = self._vectorize(tokens)

    def _idf(self, token: str) -> float:
        df = self.df.get(token, 0)
        if df == 0:
            return 0.0
        return math.log((1 + self.n_docs) / (1 + df)) + 1.0

    def _vectorize(self, tokens: list) -> dict:
        tf = Counter(tokens)
        vec = {}
        for t, c in tf.items():
            vec[t] = (c / max(len(tokens), 1)) * self._idf(t)
        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def _cosine(a: dict, b: dict) -> float:
        shared = set(a) & set(b)
        return sum(a[t] * b[t] for t in shared)

    def retrieve(self, query: str, k: int = 3) -> list:
        q_vec = self._vectorize(tokenize(query))
        if not q_vec:
            return []
        scores = []
        for doc_id, dvec in self.doc_vecs.items():
            score = self._cosine(q_vec, dvec)
            if score > 0:
                scores.append((score, self.store.get(doc_id)))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [(round(s, 4), d) for s, d in scores[:k]]
