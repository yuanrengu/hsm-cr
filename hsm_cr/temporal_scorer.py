# temporal_scorer.py

from datetime import datetime, timezone
import math
from typing import Optional

from hsm_cr.config import ScorerConfig


class TemporalScorer:
    """Computes active memory score based on importance, confidence, recency and frequency."""

    def __init__(
        self,
        config: Optional[ScorerConfig] = None,
        enable_temporal: bool = True,
        reference_time: Optional[datetime] = None,
    ):
        self.config = config or ScorerConfig()
        self.enable_temporal = enable_temporal
        self.reference_time = self._normalize_datetime(reference_time)

    @staticmethod
    def _normalize_datetime(value: Optional[datetime]) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def set_reference_time(self, reference_time: Optional[datetime]) -> None:
        """Set the clock used for recency scoring; None restores wall-clock time."""
        self.reference_time = self._normalize_datetime(reference_time)

    def recency_score(self, timestamp) -> float:
        if not isinstance(timestamp, str) or not timestamp:
            return 0.5
        normalized = timestamp.replace("Z", "+00:00") if timestamp.endswith("Z") else timestamp
        try:
            created_at = datetime.fromisoformat(normalized)
        except (TypeError, ValueError):
            return 0.5
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        now = self.reference_time or datetime.now(timezone.utc)
        days = max((now - created_at).total_seconds() / 86400, 0)
        return math.exp(-self.config.decay_lambda * days)

    def score(self, memory: dict) -> float:
        importance = memory.get("importance", 0.5)
        confidence = memory.get("confidence", 0.5)

        if not self.enable_temporal:
            return round(importance * confidence, 4)

        raw_frequency = memory.get("frequency", 1)
        try:
            frequency = float(raw_frequency)
        except (TypeError, ValueError):
            frequency = 1.0
        frequency = max(frequency, 0.0)

        recency = self.recency_score(memory.get("timestamp", ""))
        frequency_score = min(math.log1p(frequency) / 3, 1.0)

        final_score = (
            self.config.alpha * importance +
            self.config.beta * confidence +
            self.config.gamma * recency +
            self.config.delta * frequency_score
        )

        return round(final_score, 4)

    def should_forget(self, memory: dict) -> bool:
        return self.score(memory) < self.config.forgetting_threshold
