from __future__ import annotations

from dataclasses import dataclass

from transformers import pipeline


@dataclass
class SentimentResult:
    label: str
    confidence: float
    polarity: float


class SentimentService:
    """DistilBERT sentiment analyzer with normalized polarity output in [-1, 1]."""

    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english") -> None:
        self._pipe = pipeline("sentiment-analysis", model=model_name)

    def analyze(self, text: str) -> SentimentResult:
        if not text or not text.strip():
            return SentimentResult(label="NEUTRAL", confidence=0.0, polarity=0.0)

        result = self._pipe(text[:1200])[0]
        label = result["label"].upper()
        confidence = float(result["score"])

        if label == "POSITIVE":
            polarity = confidence
        elif label == "NEGATIVE":
            polarity = -confidence
        else:
            polarity = 0.0

        return SentimentResult(label=label, confidence=confidence, polarity=float(polarity))

    @staticmethod
    def alignment_score(user_polarity: float, movie_polarity: float) -> float:
        # 1.0 means same sentiment direction and magnitude, 0.0 means opposite extremes.
        return max(0.0, 1.0 - (abs(user_polarity - movie_polarity) / 2.0))
