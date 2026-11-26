"""CLIP / SigLIP image-text embeddings for a visual retrieval baseline.

This is an intermediate baseline: a general image-text model is not a
neuroscience model, but it gives us a shared space before moving to a
domain-specific retriever.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np


class CLIPEmbedder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Install transformers and torch to use CLIPEmbedder"
            ) from exc

        self.torch = torch
        if device is None:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)

    def _features(self, output):
        # CLIP returns a tensor; newer SigLIP returns BaseModelOutputWithPooling.
        return output.pooler_output if hasattr(output, "pooler_output") else output

    def _normalize(self, features):
        features = self._features(features)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def embed_images(self, paths: Sequence[str | Path], batch_size: int = 8) -> np.ndarray:
        from PIL import Image

        all_features: List[np.ndarray] = []
        for start in range(0, len(paths), batch_size):
            batch = [Image.open(path).convert("RGB") for path in paths[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.no_grad():
                features = self.model.get_image_features(**inputs)
            features = self._normalize(features).cpu().numpy()
            all_features.append(features)
        return np.vstack(all_features)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        all_features: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            tokenizer = getattr(self.processor, "tokenizer", None)
            max_length = getattr(tokenizer, "model_max_length", 77)
            if not isinstance(max_length, int) or max_length > 10000:
                max_length = 77
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.no_grad():
                features = self.model.get_text_features(**inputs)
            features = self._normalize(features).cpu().numpy()
            all_features.append(features)
        return np.vstack(all_features)
