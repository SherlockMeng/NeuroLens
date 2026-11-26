"""FAISS index wrapper with ID persistence.

The index is intentionally boring: normalized vectors + inner product search.
Hybrid retrieval and reranking live above this layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class FaissIndex:
    def __init__(self, dimension: int):
        try:
            import faiss  # imported lazily so schema/metrics tests need no FAISS
        except ImportError as exc:
            raise ImportError("Install faiss-cpu to use FaissIndex") from exc

        self._faiss = faiss
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.ids: List[str] = []

    def __len__(self) -> int:
        return len(self.ids)

    def build(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        vectors = _normalize(vectors)
        if vectors.shape[0] != len(ids):
            raise ValueError("vectors and ids must have the same length")
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"expected dimension {self.dimension}, got {vectors.shape[1]}")
        self.index.reset()
        self.index.add(vectors)
        self.ids = list(ids)

    def search(self, query: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        if not self.ids:
            return []
        query = _normalize(np.asarray(query, dtype="float32").reshape(1, -1))
        scores, indices = self.index.search(query, min(k, len(self.ids)))
        results: List[Tuple[str, float]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            results.append((self.ids[int(index)], float(score)))
        return results

    def save(self, index_path: str | Path, ids_path: str | Path) -> None:
        index_path = Path(index_path)
        ids_path = Path(ids_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(index_path))
        ids_path.write_text(json.dumps(self.ids, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str | Path, ids_path: str | Path) -> "FaissIndex":
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("Install faiss-cpu to use FaissIndex") from exc

        index = faiss.read_index(str(index_path))
        wrapped = cls.__new__(cls)
        wrapped._faiss = faiss
        wrapped.dimension = index.d
        wrapped.index = index
        wrapped.ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
        return wrapped
