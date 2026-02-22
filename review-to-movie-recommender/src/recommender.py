from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from .embeddings import EmbeddingService
from .explainability import ExplainabilityService
from .llm_pipeline import LLMService
from .sentiment import SentimentService
from .vectordb import MovieVectorStore


class MovieRecommender:
    """Coordinates data loading, embedding/index preparation, and recommendation runtime."""

    def __init__(
        self,
        data_path: Path,
        vector_store_dir: Path,
        cache_dir: Path,
    ) -> None:
        self.data_path = Path(data_path)
        self.vector_store_dir = Path(vector_store_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_service = EmbeddingService(model_name="all-MiniLM-L6-v2")
        self.sentiment_service = SentimentService()
        self.llm_service = LLMService()
        self.explainability_service = ExplainabilityService(self.llm_service)
        self.vector_store = MovieVectorStore(self.vector_store_dir)

        self.movies_df: pd.DataFrame | None = None

    def initialize(self) -> None:
        movies = self._load_movies(self.data_path)
        embeddings = self._load_or_create_embeddings(movies)
        self.vector_store.build_or_load(movies_df=movies, embeddings=embeddings)
        self.movies_df = movies

    def _load_movies(self, csv_path: Path) -> pd.DataFrame:
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found at: {csv_path}")

        df = pd.read_csv(csv_path)
        required_cols = ["title", "overview"]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing columns: {missing}")

        df = df[["title", "overview"]].copy()
        df["title"] = df["title"].fillna("Unknown Title").astype(str)
        df["overview"] = df["overview"].fillna("").astype(str)

        df = df[df["overview"].str.strip() != ""].reset_index(drop=True)
        return df

    def _load_or_create_embeddings(self, movies: pd.DataFrame) -> np.ndarray:
        emb_path = self.cache_dir / "movie_embeddings.npy"

        if emb_path.exists():
            embeddings = np.load(emb_path)
            if embeddings.shape[0] == len(movies):
                return embeddings.astype(np.float32)

        embeddings = self.embedding_service.encode(movies["overview"].tolist(), batch_size=64, normalize=True)
        np.save(emb_path, embeddings)
        return embeddings

    def recommend(self, review: str, top_k: int = 5) -> dict[str, Any]:
        if self.movies_df is None:
            raise RuntimeError("Recommender is not initialized.")

        review = (review or "").strip()
        if len(review) < 5:
            raise ValueError("Review text is too short. Please provide at least 5 characters.")

        start = perf_counter()

        review_embedding = self.embedding_service.encode_one(review, normalize=True)
        review_sentiment = self.sentiment_service.analyze(review).polarity
        themes = self.llm_service.extract_themes(review)

        raw_candidates = self.vector_store.search(review_embedding, top_k=max(top_k * 4, 20))

        scored: list[dict[str, Any]] = []
        for candidate in raw_candidates:
            metadata = candidate["metadata"]
            semantic_score = float(candidate["score"])
            movie_sentiment = self.sentiment_service.analyze(str(metadata.get("overview", ""))[:600]).polarity
            sentiment_align = self.sentiment_service.alignment_score(review_sentiment, movie_sentiment)

            final_score = (0.85 * semantic_score) + (0.15 * sentiment_align)
            scored.append(
                {
                    "title": metadata.get("title", "Unknown Title"),
                    "overview": metadata.get("overview", ""),
                    "semantic_score": semantic_score,
                    "sentiment_alignment": sentiment_align,
                    "final_score": float(final_score),
                }
            )

        ranked = sorted(scored, key=lambda x: x["final_score"], reverse=True)[:top_k]

        recommendations = []
        for movie in ranked:
            explanation = self.explainability_service.generate(
                review=review,
                movie_title=movie["title"],
                movie_overview=movie["overview"],
                score=movie["final_score"],
                themes=themes,
            )
            recommendations.append(
                {
                    "title": movie["title"],
                    "score": round(movie["final_score"], 4),
                    "explanation": explanation,
                }
            )

        elapsed_ms = (perf_counter() - start) * 1000
        return {
            "recommendations": recommendations,
            "meta": {
                "themes": themes,
                "latency_ms": round(elapsed_ms, 2),
            },
        }
