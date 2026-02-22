from __future__ import annotations

import os
from typing import Any

from transformers import pipeline

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional runtime dependency path
    OpenAI = None


class LLMService:
    """OpenAI-compatible first, local HuggingFace fallback for theme extraction and explanations."""

    def __init__(self) -> None:
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.openai_base_url = os.getenv("OPENAI_BASE_URL")

        self._client = None
        self._local_pipe = None

        if self.openai_api_key and OpenAI is not None:
            kwargs: dict[str, Any] = {"api_key": self.openai_api_key}
            if self.openai_base_url:
                kwargs["base_url"] = self.openai_base_url
            self._client = OpenAI(**kwargs)
        else:
            # Supported across current transformers versions.
            self._local_pipe = pipeline("text-generation", model="distilgpt2")

    def extract_themes(self, review: str) -> list[str]:
        if self._client:
            prompt = (
                "Extract up to 5 short movie preference themes from this review. "
                "Return comma-separated phrases only.\n\n"
                f"Review: {review}"
            )
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                content = (resp.choices[0].message.content or "").strip()
                themes = [t.strip() for t in content.split(",") if t.strip()]
                if themes:
                    return themes[:5]
            except Exception:
                pass

        if self._local_pipe:
            local_prompt = (
                "List up to five concise themes from this movie review as comma-separated phrases:\n"
                f"{review}"
            )
            try:
                output = self._local_pipe(local_prompt, max_new_tokens=64, do_sample=False)[0]["generated_text"]
                themes = [t.strip(" .") for t in output.split(",") if t.strip()]
                if themes:
                    return themes[:5]
            except Exception:
                pass

        return self._heuristic_themes(review)

    def generate_explanation(
        self,
        review: str,
        movie_title: str,
        movie_overview: str,
        similarity_score: float,
        themes: list[str],
    ) -> str:
        themes_txt = ", ".join(themes[:3]) if themes else "similar tone"

        if self._client:
            prompt = (
                "Write a concise recommendation explanation (1-2 sentences). "
                "Mention user intent themes and movie-context match.\n\n"
                f"User review: {review}\n"
                f"Detected themes: {themes_txt}\n"
                f"Movie: {movie_title}\n"
                f"Movie overview: {movie_overview}\n"
                f"Similarity score: {similarity_score:.3f}"
            )
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                )
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return content
            except Exception:
                pass

        if self._local_pipe:
            local_prompt = (
                "Explain in one short sentence why this movie matches the review.\n"
                f"Review: {review}\n"
                f"Themes: {themes_txt}\n"
                f"Movie: {movie_title}\n"
                f"Overview: {movie_overview}"
            )
            try:
                output = self._local_pipe(local_prompt, max_new_tokens=70, do_sample=False)[0]["generated_text"]
                if output.strip():
                    return output.strip()
            except Exception:
                pass

        return (
            f"Recommended because your review emphasizes {themes_txt}, and '{movie_title}' shares a similar "
            "narrative tone and thematic context."
        )

    @staticmethod
    def _heuristic_themes(review: str) -> list[str]:
        review_lc = review.lower()
        mapping = {
            "dark": "dark atmosphere",
            "villain": "complex villain",
            "plot twist": "surprising twists",
            "emotional": "emotional storytelling",
            "action": "high-intensity action",
            "slow": "slow-burn pacing",
            "funny": "comedic tone",
            "romance": "romantic arc",
            "sci-fi": "science-fiction ideas",
            "mystery": "mystery elements",
        }
        themes = [theme for key, theme in mapping.items() if key in review_lc]
        return themes[:5] if themes else ["story depth", "character-driven narrative"]
