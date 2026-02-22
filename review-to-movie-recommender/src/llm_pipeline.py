from __future__ import annotations

import os
from typing import Any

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

        if self.openai_api_key and OpenAI is not None:
            kwargs: dict[str, Any] = {"api_key": self.openai_api_key}
            if self.openai_base_url:
                kwargs["base_url"] = self.openai_base_url
            self._client = OpenAI(**kwargs)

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

        return self._heuristic_themes(review)

    def generate_explanation(
        self,
        review: str,
        movie_title: str,
        movie_overview: str,
        similarity_score: float,
        themes: list[str],
        context: dict[str, object] | None = None,
    ) -> str:
        context = context or {}
        themes_txt = ", ".join(themes[:3]) if themes else "similar tone"
        intent = str(context.get("intent", "mixed"))
        anchor_title = str(context.get("anchor_title", "")).strip()
        candidate_genres = [str(x) for x in (context.get("candidate_genres") or [])]
        liked_genres = [str(x) for x in (context.get("liked_genres") or [])]
        disliked_genres = [str(x) for x in (context.get("disliked_genres") or [])]

        if self._client:
            prompt = (
                "Write a concise recommendation explanation (1-2 sentences). "
                "Mention user intent themes and movie-context match. Avoid bullet points.\n\n"
                f"User review: {review}\n"
                f"Intent: {intent}\n"
                f"Referenced movie: {anchor_title or 'Not explicitly provided'}\n"
                f"Liked genres: {', '.join(liked_genres) or 'None'}\n"
                f"Disliked genres: {', '.join(disliked_genres) or 'None'}\n"
                f"Detected themes: {themes_txt}\n"
                f"Movie: {movie_title}\n"
                f"Movie genres: {', '.join(candidate_genres) or 'Unknown'}\n"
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

        if intent == "dislike" and anchor_title:
            reason = f"You sounded dissatisfied with '{anchor_title}', so this pick shifts the style while keeping themes like {themes_txt}."
        elif intent == "like" and anchor_title:
            reason = f"You seemed to like '{anchor_title}', and this movie extends similar themes like {themes_txt}."
        else:
            reason = f"This recommendation aligns with the themes in your review: {themes_txt}."

        genre_notes: list[str] = []
        if liked_genres:
            genre_notes.append(f"includes genres you like ({', '.join(liked_genres[:2])})")
        if disliked_genres:
            genre_notes.append(f"avoids genres you disliked ({', '.join(disliked_genres[:2])})")
        if candidate_genres:
            genre_notes.append(f"its genre profile is {', '.join(candidate_genres[:2])}")

        tail = " ".join(genre_notes[:2]).strip()
        if tail:
            return f"{reason} It {tail}."
        return reason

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
            "didn't like": "elements to avoid",
            "did not like": "elements to avoid",
            "hate": "elements to avoid",
        }
        themes = [theme for key, theme in mapping.items() if key in review_lc]
        return themes[:5] if themes else ["story depth", "character-driven narrative"]
