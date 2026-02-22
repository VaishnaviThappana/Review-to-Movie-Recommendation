from __future__ import annotations

from .llm_pipeline import LLMService


class ExplainabilityService:
    """Generates recommendation reasoning using LLM-backed contextual synthesis."""

    def __init__(self, llm_service: LLMService) -> None:
        self.llm = llm_service

    def generate(
        self,
        review: str,
        movie_title: str,
        movie_overview: str,
        score: float,
        themes: list[str],
        context: dict[str, object] | None = None,
    ) -> str:
        return self.llm.generate_explanation(
            review=review,
            movie_title=movie_title,
            movie_overview=movie_overview,
            similarity_score=score,
            themes=themes,
            context=context or {},
        )
