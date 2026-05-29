"""Tests for DetectorComparisonRunner.

These tests use mock detectors so they never download models or hit the API.
They focus on:
  - pair generation (which pairs go to the detector)
  - ground truth lookup (is this pair in expected_conflicts?)
  - TP/FP/FN/TN counting and metric derivation
  - --with-llm flag wiring
"""

from unittest.mock import MagicMock

import pytest

from benchmarks.pab.detector_comparison import (
    DetectorComparisonRunner,
    DetectorResult,
)
from benchmarks.pab.schema import ExpectedConflict, GroundTruthItem, PABScenario
from hsm_cr.symbolic_extractor import MemoryItem


def _mk_scenario(
    name="test",
    sessions=None,
    expected_conflicts=None,
):
    """Build a minimal valid PABScenario for testing."""
    sessions = sessions or ["I prefer Java.", "I prefer Rust."]
    return PABScenario(
        name=name,
        category="preference_shift",
        description="test",
        sessions=sessions,
        ground_truth=[],
        expected_conflicts=expected_conflicts or [],
    )


class _StubExtractor:
    """An extractor that emits one MemoryItem per session, type=preference,
    entity derived from a cycle of values so we can control which pairs are
    same-entity+type.
    """

    def __init__(self, entities=None, types=None):
        self.entities = entities or [
            "user_preference_language",
            "user_preference_language",
        ]
        self.types = types or ["preference", "preference"]

    def extract(self, text):
        idx = self._call_count
        self._call_count += 1
        if idx >= len(self.entities):
            return []
        return [
            MemoryItem(
                memory_id=f"m{idx}",
                memory_type=self.types[idx],
                content=text,
                entity=self.entities[idx],
                confidence=0.8,
                importance=0.7,
                timestamp="2026-05-24T00:00:00Z",
            )
        ]

    @property
    def _call_count(self):
        return getattr(self, "_count", 0)

    @_call_count.setter
    def _call_count(self, value):
        self._count = value


class TestExpectedConflictLookup:
    def test_match_exact(self):
        scenario = _mk_scenario(
            sessions=["a", "b", "c"],
            expected_conflicts=[
                ExpectedConflict(session=2, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 2, 0) is True

    def test_no_match_when_session_differs(self):
        scenario = _mk_scenario(
            sessions=["a", "b", "c"],
            expected_conflicts=[
                ExpectedConflict(session=2, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        # New-session is 1, not 2; should not match
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 1, 0) is False

    def test_no_match_when_old_session_not_in_list(self):
        scenario = _mk_scenario(
            sessions=["a", "b", "c"],
            expected_conflicts=[
                ExpectedConflict(session=2, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        # New-session 2 matches, but old-session 1 isn't in conflicting_memories
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 2, 1) is False

    def test_match_with_multiple_conflicting_memories(self):
        scenario = _mk_scenario(
            sessions=["a", "b", "c", "d"],
            expected_conflicts=[
                ExpectedConflict(session=3, conflicting_memories=[0, 1, 2], resolution="replace")
            ],
        )
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 3, 0) is True
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 3, 1) is True
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 3, 2) is True
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 3, 3) is False

    def test_no_match_when_no_expected_conflicts(self):
        scenario = _mk_scenario(sessions=["a", "b"], expected_conflicts=[])
        assert DetectorComparisonRunner._is_expected_conflict(scenario, 1, 0) is False


class TestRunnerCounting:
    """Feed deterministic detector outputs and verify TP/FP/FN/TN counts."""

    def _run(self, detector_score_fn, expected_conflicts, sessions=None):
        sessions = sessions or ["I prefer Java.", "I prefer Rust."]
        scenario = _mk_scenario(
            sessions=sessions, expected_conflicts=expected_conflicts
        )

        # Stub extractor produces one preference memory per session, all
        # sharing entity 'user_preference_language' (so they ALL form pairs).
        extractor = _StubExtractor(
            entities=["user_preference_language"] * len(sessions),
            types=["preference"] * len(sessions),
        )

        runner = DetectorComparisonRunner(
            scenarios=[scenario],
            extractor=extractor,
        )

        # Stub the detector
        detector = MagicMock()
        detector.is_conflict = MagicMock(side_effect=detector_score_fn)
        runner._build_detector = lambda dt: detector

        # Override detector_types to a single fake one
        runner.detector_types = ["fake"]
        results = runner.run_all()
        return results["fake"]

    def test_true_positive(self):
        # Detector says conflict (0.9), ground truth agrees
        result = self._run(
            detector_score_fn=lambda *a, **kw: 0.9,
            expected_conflicts=[
                ExpectedConflict(session=1, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        assert result.tp == 1
        assert result.fp == 0
        assert result.fn == 0
        assert result.tn == 0
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.f1 == 1.0

    def test_false_positive(self):
        # Detector says conflict (0.9), ground truth disagrees
        result = self._run(
            detector_score_fn=lambda *a, **kw: 0.9,
            expected_conflicts=[],  # no GT conflict
        )
        assert result.tp == 0
        assert result.fp == 1
        assert result.fn == 0
        assert result.tn == 0
        assert result.precision == 0.0
        # Recall is 0/0 = 0 by our convention
        assert result.recall == 0.0

    def test_false_negative(self):
        # Detector says no conflict (0.1), ground truth says conflict
        result = self._run(
            detector_score_fn=lambda *a, **kw: 0.1,
            expected_conflicts=[
                ExpectedConflict(session=1, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        assert result.tp == 0
        assert result.fp == 0
        assert result.fn == 1
        assert result.tn == 0
        assert result.recall == 0.0

    def test_true_negative(self):
        # Detector says no conflict (0.1), ground truth agrees (no GT)
        result = self._run(
            detector_score_fn=lambda *a, **kw: 0.1,
            expected_conflicts=[],
        )
        assert result.tp == 0
        assert result.fp == 0
        assert result.fn == 0
        assert result.tn == 1

    def test_threshold_at_exactly_half_is_not_conflict(self):
        # Threshold is "score > 0.5", so exactly 0.5 should NOT count as conflict
        result = self._run(
            detector_score_fn=lambda *a, **kw: 0.5,
            expected_conflicts=[
                ExpectedConflict(session=1, conflicting_memories=[0], resolution="downgrade")
            ],
        )
        # Detector said no conflict, GT said conflict -> FN
        assert result.fn == 1
        assert result.tp == 0


class TestPairGenerationFiltering:
    """Verify that only same-entity+type pairs are sent to the detector."""

    def test_skips_different_entity(self):
        scenario = _mk_scenario(
            sessions=["I prefer Java.", "I prefer React."],
            expected_conflicts=[],
        )
        # Different entities (language vs framework)
        extractor = _StubExtractor(
            entities=["user_preference_language", "user_preference_framework"],
            types=["preference", "preference"],
        )

        runner = DetectorComparisonRunner(scenarios=[scenario], extractor=extractor)
        detector = MagicMock(is_conflict=MagicMock(return_value=0.0))
        runner._build_detector = lambda dt: detector
        runner.detector_types = ["fake"]
        runner.run_all()

        # Detector should NOT have been called (entities don't match)
        assert detector.is_conflict.call_count == 0

    def test_skips_different_memory_type(self):
        scenario = _mk_scenario(
            sessions=["I prefer Java.", "My goal is Java.",],
            expected_conflicts=[],
        )
        extractor = _StubExtractor(
            entities=["user_preference_language", "user_goal_language"],
            types=["preference", "goal"],
        )

        runner = DetectorComparisonRunner(scenarios=[scenario], extractor=extractor)
        detector = MagicMock(is_conflict=MagicMock(return_value=0.0))
        runner._build_detector = lambda dt: detector
        runner.detector_types = ["fake"]
        runner.run_all()

        assert detector.is_conflict.call_count == 0

    def test_calls_detector_for_same_entity_and_type(self):
        scenario = _mk_scenario(
            sessions=["I prefer Java.", "I prefer Rust."],
            expected_conflicts=[],
        )
        extractor = _StubExtractor(
            entities=["user_preference_language"] * 2,
            types=["preference"] * 2,
        )

        runner = DetectorComparisonRunner(scenarios=[scenario], extractor=extractor)
        detector = MagicMock(is_conflict=MagicMock(return_value=0.0))
        runner._build_detector = lambda dt: detector
        runner.detector_types = ["fake"]
        runner.run_all()

        assert detector.is_conflict.call_count == 1


class TestZeroExtractions:
    def test_session_with_no_memories_does_not_crash(self):
        """If extractor returns [] for a session, runner should skip it."""
        scenario = _mk_scenario(
            sessions=["weather is nice", "I prefer Rust."],
            expected_conflicts=[],
        )

        # Stub: first session returns nothing, second returns one memory
        class StubE:
            calls = 0

            def extract(self, text):
                StubE.calls += 1
                if StubE.calls == 1:
                    return []
                return [
                    MemoryItem(
                        memory_id="m1",
                        memory_type="preference",
                        content=text,
                        entity="user_preference_language",
                        confidence=0.8,
                        importance=0.7,
                        timestamp="2026-05-24T00:00:00Z",
                    )
                ]

        runner = DetectorComparisonRunner(scenarios=[scenario], extractor=StubE())
        detector = MagicMock(is_conflict=MagicMock(return_value=0.0))
        runner._build_detector = lambda dt: detector
        runner.detector_types = ["fake"]

        # Should not raise
        results = runner.run_all()
        assert results["fake"].total_pairs == 0


class TestWithLlmFlag:
    def test_default_excludes_llm_judge(self):
        runner = DetectorComparisonRunner(scenarios=[])
        assert "llm_judge" not in runner.detector_types
        assert runner.detector_types == ["rule", "embedding", "nli", "hybrid_router"]

    def test_with_llm_includes_llm_judge(self):
        runner = DetectorComparisonRunner(with_llm=True, scenarios=[])
        assert "llm_judge" in runner.detector_types


class TestDetectorResultMetrics:
    def test_zero_division_safe(self):
        r = DetectorResult(detector="fake")
        assert r.precision == 0.0
        assert r.recall == 0.0
        assert r.f1 == 0.0

    def test_perfect_score(self):
        r = DetectorResult(detector="fake", tp=10, fp=0, fn=0, tn=20)
        assert r.precision == 1.0
        assert r.recall == 1.0
        assert r.f1 == 1.0

    def test_p_r_f1_formula(self):
        r = DetectorResult(detector="fake", tp=8, fp=2, fn=4, tn=10)
        assert r.precision == pytest.approx(0.8)  # 8 / (8 + 2)
        assert r.recall == pytest.approx(2 / 3)  # 8 / (8 + 4)
        # F1 = 2 * 0.8 * 0.667 / (0.8 + 0.667) = ~0.727
        assert r.f1 == pytest.approx(2 * 0.8 * (2 / 3) / (0.8 + 2 / 3))

    def test_latency_percentiles(self):
        r = DetectorResult(detector="fake", latencies_ms=[1.0, 2.0, 3.0, 4.0, 100.0])
        assert r.latency_p50_ms == 3.0
        # p95 with 5 samples: index=int(5*0.95)-1 = 3 -> sorted[3] = 4.0
        assert r.latency_p95_ms == 4.0
