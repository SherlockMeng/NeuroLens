"""A tiny BM25 text-only baseline for figure captions.

This is deliberately dependency-light: it gives us a reproducible lower bound
before adding CLIP/SigLIP image embeddings. It is not the final retriever.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]+|\d+")


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(text or "")]


class BM25:
    def __init__(self, documents: Sequence[str], ids: Sequence[str], k1: float = 1.5, b: float = 0.75):
        if len(documents) != len(ids):
            raise ValueError("documents and ids must have the same length")
        self.ids = list(ids)
        self.docs = [tokenize(doc) for doc in documents]
        self.k1 = k1
        self.b = b
        self.doc_freqs = [Counter(doc) for doc in self.docs]
        self.doc_len = [len(doc) for doc in self.docs]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        df: Counter = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        self.idf: Dict[str, float] = {
            term: math.log(1 + (len(self.docs) - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        terms = tokenize(query)
        scores: List[Tuple[str, float]] = []
        for doc_id, freqs, length in zip(self.ids, self.doc_freqs, self.doc_len):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / max(self.avg_len, 1e-9))
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / (tf + norm)
            scores.append((doc_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]
