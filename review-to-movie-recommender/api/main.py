from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.recommender import MovieRecommender


class RecommendRequest(BaseModel):
    review: str = Field(..., min_length=5, description="Free-text user movie review")


class Recommendation(BaseModel):
    title: str
    score: float
    explanation: str


class RecommendResponse(BaseModel):
    recommendations: list[Recommendation]


app = FastAPI(title="Review-to-Movie Recommendation Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

recommender: MovieRecommender | None = None


@app.on_event("startup")
def startup_event() -> None:
    global recommender

    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "raw" / "tmdb_5000_movies.csv"
    vector_store_dir = root / "data" / "vector_store"
    cache_dir = root / "data" / "cache"

    recommender = MovieRecommender(
        data_path=data_path,
        vector_store_dir=vector_store_dir,
        cache_dir=cache_dir,
    )
    recommender.initialize()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest) -> dict[str, list[dict[str, str | float]]]:
    if recommender is None:
        raise HTTPException(status_code=503, detail="Service is still initializing. Please try again.")

    try:
        result = recommender.recommend(payload.review, top_k=5)
        return {"recommendations": result["recommendations"]}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {exc}") from exc
