"""Hybrid BM25 + SigLIP figure retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from neurolens.retrieve.bm25 import BM25
from neurolens.retrieve.clip import CLIPEmbedder


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


class HybridRetriever:
    def __init__(
        self,
        figures: Sequence[Dict[str, Any]],
        index_path: str | Path,
        embed_model: str | Path,
        alpha: float = 0.1,
    ):
        self.figures = list(figures)
        self.ids = [item["figure_id"] for item in self.figures]
        self.by_id = {item["figure_id"]: item for item in self.figures}
        documents = [
            " ".join(
                [
                    item.get("title", ""),
                    item.get("caption", ""),
                    item.get("context", ""),
                    item.get("ocr_text", ""),
                    item.get("paper_id", ""),
                ]
            )
            for item in self.figures
        ]
        self.bm25 = BM25(documents, self.ids)
        data = np.load(index_path, allow_pickle=True)
        indexed_ids = list(data["ids"])
        if indexed_ids != self.ids:
            raise ValueError("SigLIP index does not match figure manifest")
        self.image_embeddings = data["image_embeddings"]
        self.alpha = alpha
        self.embedder = CLIPEmbedder(str(embed_model))

    def search(self, question: str, k: int = 5) -> List[tuple[str, float]]:
        q = self.embedder.embed_texts([question])[0]
        image_scores = self.image_embeddings @ q
        bm_scores = np.array(
            [dict(self.bm25.search(question, k=len(self.ids))).get(fid, 0.0) for fid in self.ids]
        )
        combined = self.alpha * _minmax(image_scores) + (1 - self.alpha) * _minmax(bm_scores)
        order = np.argsort(-combined)[:k]
        return [(self.ids[i], float(combined[i])) for i in order]
