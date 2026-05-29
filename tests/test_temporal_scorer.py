import pytest
from hsm_cr.temporal_scorer import TemporalScorer
from datetime import datetime, timezone, timedelta
from hsm_cr.config import ScorerConfig


class TestTemporalScorer:
    def setup_method(self):
        self.scorer = TemporalScorer()

    def test_score_recent_memory(self):
        now = datetime.now(timezone.utc).isoformat()
        memory = {
            "importance": 0.9,
            "confidence": 0.85,
            "frequency": 3,
            "timestamp": now,
        }
        score = self.scorer.score(memory)
        assert 0.5 < score <= 1.0

    def test_score_old_memory_lower(self):
        old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        now_time = datetime.now(timezone.utc).isoformat()

        old_memory = {"importance": 0.8, "confidence": 0.8, "frequency": 1, "timestamp": old_time}
        new_memory = {"importance": 0.8, "confidence": 0.8, "frequency": 1, "timestamp": now_time}

        assert self.scorer.score(old_memory) < self.scorer.score(new_memory)

    def test_higher_importance_higher_score(self):
        now = datetime.now(timezone.utc).isoformat()
        high = {"importance": 0.95, "confidence": 0.8, "frequency": 1, "timestamp": now}
        low = {"importance": 0.3, "confidence": 0.8, "frequency": 1, "timestamp": now}
        assert self.scorer.score(high) > self.scorer.score(low)

    def test_frequency_boost(self):
        now = datetime.now(timezone.utc).isoformat()
        frequent = {"importance": 0.7, "confidence": 0.7, "frequency": 10, "timestamp": now}
        rare = {"importance": 0.7, "confidence": 0.7, "frequency": 1, "timestamp": now}
        assert self.scorer.score(frequent) > self.scorer.score(rare)

    def test_negative_frequency_does_not_crash(self):
        now = datetime.now(timezone.utc).isoformat()
        memory = {"importance": 0.7, "confidence": 0.7, "frequency": -5, "timestamp": now}
        score = self.scorer.score(memory)
        assert 0 <= score <= 1

    def test_should_forget_low_score(self):
        old_time = (datetime.now(timezone.utc) - timedelta(days=365)).isoformat()
        memory = {"importance": 0.1, "confidence": 0.1, "frequency": 1, "timestamp": old_time}
        assert self.scorer.should_forget(memory) is True

    def test_should_not_forget_high_score(self):
        now = datetime.now(timezone.utc).isoformat()
        memory = {"importance": 0.9, "confidence": 0.9, "frequency": 5, "timestamp": now}
        assert self.scorer.should_forget(memory) is False

    def test_custom_config(self):
        config = ScorerConfig(alpha=0.5, beta=0.2, gamma=0.2, delta=0.1)
        scorer = TemporalScorer(config)
        now = datetime.now(timezone.utc).isoformat()
        memory = {"importance": 1.0, "confidence": 0.5, "frequency": 1, "timestamp": now}
        score = scorer.score(memory)
        assert score > 0

    def test_reference_time_makes_recency_deterministic(self):
        reference_time = datetime(2024, 1, 12, tzinfo=timezone.utc)
        scorer = TemporalScorer(reference_time=reference_time)
        memory = {
            "importance": 0.5,
            "confidence": 0.5,
            "frequency": 1,
            "timestamp": "2024-01-11T00:00:00+00:00",
        }

        first = scorer.score(memory)
        second = scorer.score(memory)

        assert first == second

    def test_set_reference_time_updates_recency_clock(self):
        scorer = TemporalScorer(reference_time=datetime(2024, 1, 12, tzinfo=timezone.utc))
        memory = {
            "importance": 0.5,
            "confidence": 0.5,
            "frequency": 1,
            "timestamp": "2024-01-01T00:00:00+00:00",
        }

        early_score = scorer.score(memory)
        scorer.set_reference_time(datetime(2024, 2, 1, tzinfo=timezone.utc))
        later_score = scorer.score(memory)

        assert later_score < early_score
