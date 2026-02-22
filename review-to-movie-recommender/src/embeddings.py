from __future__ import annotations

from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Thin wrapper around SentenceTransformer for batched embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device) if device else SentenceTransformer(model_name)

    def encode(
        self,
        texts: Iterable[str],
        batch_size: int = 64,
        normalize: bool = True,
    ) -> np.ndarray:
        cleaned = []
        for text in texts:
            if isinstance(text, str) and text.strip():
                cleaned.append(text.strip())
            else:
                cleaned.append(" ")

        vectors = self.model.encode(
            cleaned,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def encode_one(self, text: str, normalize: bool = True) -> np.ndarray:
        return self.encode([text], normalize=normalize)[0]
