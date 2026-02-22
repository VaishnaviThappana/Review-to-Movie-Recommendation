from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
import faiss
import numpy as np
import pandas as pd


class MovieVectorStore:
    """Stores embeddings in ChromaDB and serves fast similarity via FAISS inner-product search."""

    def __init__(self, persist_dir: Path, collection_name: str = "movies") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

        self.index: faiss.Index | None = None
        self.row_ids: list[str] = []
        self.metadata_by_row: list[dict[str, Any]] = []

        self.faiss_index_path = self.persist_dir / "movie_faiss.index"
        self.faiss_row_ids_path = self.persist_dir / "movie_row_ids.json"

    def _reset_collection(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(name=self.collection.name, metadata={"hnsw:space": "cosine"})

    def build_or_load(self, movies_df: pd.DataFrame, embeddings: np.ndarray, force_rebuild: bool = False) -> None:
        expected = len(movies_df)
        current_count = self.collection.count()

        if force_rebuild or current_count != expected:
            self._reset_collection()
            self._build_collection(movies_df, embeddings)
            self._build_faiss(embeddings)
            self._persist_faiss_state()
        else:
            self.metadata_by_row = movies_df.to_dict(orient="records")
            if self.faiss_index_path.exists() and self.faiss_row_ids_path.exists():
                self._load_faiss_state()
            else:
                self._build_faiss(embeddings)
                self._persist_faiss_state()

    def _build_collection(self, movies_df: pd.DataFrame, embeddings: np.ndarray) -> None:
        self.row_ids = [f"movie_{i}" for i in range(len(movies_df))]
        self.metadata_by_row = movies_df.to_dict(orient="records")

        self.collection.add(
            ids=self.row_ids,
            embeddings=embeddings.tolist(),
            documents=movies_df["overview"].tolist(),
            metadatas=self.metadata_by_row,
        )

    def _build_faiss(self, embeddings: np.ndarray) -> None:
        dim = int(embeddings.shape[1])
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

        if not self.row_ids:
            self.row_ids = [f"movie_{i}" for i in range(len(embeddings))]

    def _persist_faiss_state(self) -> None:
        if self.index is None:
            return

        faiss.write_index(self.index, str(self.faiss_index_path))
        self.faiss_row_ids_path.write_text(json.dumps(self.row_ids, ensure_ascii=True), encoding="utf-8")

    def _load_faiss_state(self) -> None:
        self.index = faiss.read_index(str(self.faiss_index_path))
        self.row_ids = json.loads(self.faiss_row_ids_path.read_text(encoding="utf-8"))

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if self.index is None:
            raise RuntimeError("FAISS index is not initialized. Call build_or_load first.")

        query = np.array([query_embedding], dtype=np.float32)
        scores, indices = self.index.search(query, top_k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata_by_row):
                continue

            metadata = self.metadata_by_row[idx]
            results.append(
                {
                    "row_id": self.row_ids[idx] if idx < len(self.row_ids) else f"movie_{idx}",
                    "score": float(score),
                    "metadata": metadata,
                }
            )

        return results
