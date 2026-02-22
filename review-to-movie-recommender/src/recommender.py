from __future__ import annotations

import ast
import re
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
        self._titles_for_match: list[str] = []
        self._genre_vocabulary: set[str] = set()

    def initialize(self) -> None:
        movies = self._load_movies(self.data_path)
        embeddings = self._load_or_create_embeddings(movies)
        self.vector_store.build_or_load(movies_df=movies, embeddings=embeddings)
        self.movies_df = movies

    def _load_movies(self, csv_path: Path) -> pd.DataFrame:
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found at: {csv_path}")

        df = pd.read_csv(csv_path)
        required_cols = ["title", "overview", "genres"]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing columns: {missing}")

        df = df[["title", "overview", "genres"]].copy()
        df["title"] = df["title"].fillna("Unknown Title").astype(str)
        df["overview"] = df["overview"].fillna("").astype(str)
        df["genres"] = df["genres"].fillna("[]").astype(str)
        df["genres_text"] = df["genres"].apply(self._genres_to_text)

        df = df[df["overview"].str.strip() != ""].reset_index(drop=True)
        self._titles_for_match = sorted(df["title"].dropna().astype(str).unique().tolist(), key=len, reverse=True)
        self._genre_vocabulary = self._build_genre_vocabulary(df["genres"])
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

    def recommend(self, review: str, top_k: int = 5, watched_movie: str | None = None) -> dict[str, Any]:
        if self.movies_df is None:
            raise RuntimeError("Recommender is not initialized.")

        review = (review or "").strip()
        if len(review) < 5:
            raise ValueError("Review text is too short. Please provide at least 5 characters.")

        start = perf_counter()

        review_embedding = self.embedding_service.encode_one(review, normalize=True)
        review_sentiment = self.sentiment_service.analyze(review).polarity
        themes = self.llm_service.extract_themes(review)
        anchor_title = self._resolve_watched_movie(watched_movie) or self._detect_referenced_movie(review)
        anchor_genres = self._get_movie_genres(anchor_title)
        preference = self._extract_preference_profile(review, review_sentiment)

        raw_candidates = self.vector_store.search(review_embedding, top_k=max(top_k * 16, 80))

        scored: list[dict[str, Any]] = []
        for candidate in raw_candidates:
            metadata = candidate["metadata"]
            title = str(metadata.get("title", "Unknown Title"))
            if anchor_title and title.lower() == anchor_title.lower():
                continue

            semantic_score = float(candidate["score"])
            movie_sentiment = self.sentiment_service.analyze(str(metadata.get("overview", ""))[:600]).polarity
            sentiment_align = self.sentiment_service.alignment_score(review_sentiment, movie_sentiment)
            candidate_genres = self._split_genres_text(str(metadata.get("genres_text", "")))

            anchor_overlap = self._genre_overlap_ratio(anchor_genres, candidate_genres) if anchor_genres else 0.0
            if preference["intent"] == "dislike":
                anchor_relation = 1.0 - anchor_overlap
            elif preference["intent"] == "like":
                anchor_relation = anchor_overlap
            else:
                anchor_relation = 0.5

            liked = set(preference["liked_genres"])
            disliked = set(preference["disliked_genres"])
            candidate_genre_set = set(candidate_genres)
            liked_hit = (len(candidate_genre_set & liked) / max(len(liked), 1)) if liked else 0.5
            disliked_hit = (len(candidate_genre_set & disliked) / max(len(disliked), 1)) if disliked else 0.0
            preference_alignment = max(0.0, min(1.0, 0.6 * anchor_relation + 0.4 * (liked_hit - disliked_hit + 1.0) / 2.0))

            final_score = (0.7 * semantic_score) + (0.15 * sentiment_align) + (0.15 * preference_alignment)
            scored.append(
                {
                    "title": title,
                    "overview": metadata.get("overview", ""),
                    "genres": candidate_genres,
                    "semantic_score": semantic_score,
                    "sentiment_alignment": sentiment_align,
                    "preference_alignment": preference_alignment,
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
                context={
                    "intent": preference["intent"],
                    "anchor_title": anchor_title,
                    "anchor_genres": sorted(anchor_genres),
                    "candidate_genres": movie["genres"],
                    "liked_genres": sorted(preference["liked_genres"]),
                    "disliked_genres": sorted(preference["disliked_genres"]),
                },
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
                "intent": preference["intent"],
                "reference_movie": anchor_title,
                "latency_ms": round(elapsed_ms, 2),
            },
        }

    def get_movie_titles(self, query: str | None = None, limit: int = 20) -> list[str]:
        titles = self._titles_for_match
        if query:
            query_norm = self._normalize_text(query)
            if query_norm:
                titles = [title for title in titles if query_norm in self._normalize_text(title)]
        return titles[: max(1, limit)]

    @staticmethod
    def _genres_to_text(genres_raw: str) -> str:
        names = MovieRecommender._parse_genres(genres_raw)
        return "|".join(names)

    @staticmethod
    def _parse_genres(genres_raw: str) -> list[str]:
        if not genres_raw or genres_raw == "[]":
            return []

        try:
            parsed = ast.literal_eval(genres_raw)
            if not isinstance(parsed, list):
                return []
            names = [str(item.get("name", "")).strip() for item in parsed if isinstance(item, dict)]
            return [x for x in names if x]
        except Exception:
            return []

    @staticmethod
    def _split_genres_text(genres_text: str) -> list[str]:
        if not genres_text:
            return []
        return [x.strip() for x in genres_text.split("|") if x.strip()]

    @staticmethod
    def _genre_overlap_ratio(left: set[str], right: list[str]) -> float:
        if not left or not right:
            return 0.0
        right_set = set(right)
        return len(left & right_set) / max(len(left), 1)

    @staticmethod
    def _normalize_text(value: str) -> str:
        return re.sub(r"[^a-z0-9 ]+", " ", value.lower()).strip()

    def _detect_referenced_movie(self, review: str) -> str | None:
        review_norm = self._normalize_text(review)
        if not review_norm:
            return None

        for title in self._titles_for_match:
            title_norm = self._normalize_text(title)
            if not title_norm:
                continue
            if f" {title_norm} " in f" {review_norm} ":
                return title
        return None

    def _resolve_watched_movie(self, watched_movie: str | None) -> str | None:
        if not watched_movie:
            return None
        watched_norm = self._normalize_text(watched_movie)
        if not watched_norm:
            return None

        for title in self._titles_for_match:
            if self._normalize_text(title) == watched_norm:
                return title
        return None

    def _get_movie_genres(self, movie_title: str | None) -> set[str]:
        if not movie_title or self.movies_df is None:
            return set()

        matched = self.movies_df[self.movies_df["title"].str.lower() == movie_title.lower()]
        if matched.empty:
            return set()
        genres_text = str(matched.iloc[0].get("genres_text", ""))
        return set(self._split_genres_text(genres_text))

    @staticmethod
    def _build_genre_vocabulary(genres_column: pd.Series) -> set[str]:
        values: set[str] = set()
        for raw in genres_column.tolist():
            for name in MovieRecommender._parse_genres(str(raw)):
                values.add(name.lower())
        return values

    def _extract_preference_profile(self, review: str, sentiment: float) -> dict[str, Any]:
        review_norm = self._normalize_text(review)

        dislike_markers = ["dont like", "didnt like", "did not like", "hate", "dislike", "boring", "too slow"]
        like_markers = ["love", "like", "enjoy", "liked", "great", "amazing"]

        disliked_genres: set[str] = set()
        liked_genres: set[str] = set()
        for genre in self._genre_vocabulary:
            if any(f"{marker} {genre}" in review_norm for marker in dislike_markers):
                disliked_genres.add(genre.title())
            if any(f"{marker} {genre}" in review_norm for marker in like_markers):
                liked_genres.add(genre.title())

        if sentiment < -0.15:
            intent = "dislike"
        elif sentiment > 0.15:
            intent = "like"
        else:
            intent = "mixed"

        return {
            "intent": intent,
            "liked_genres": liked_genres,
            "disliked_genres": disliked_genres,
        }
