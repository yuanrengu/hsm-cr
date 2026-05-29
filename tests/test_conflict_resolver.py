import pytest
from unittest.mock import MagicMock, patch

from hsm_cr.conflict_resolver import (
    ConflictResolver,
    RuleBasedDetector,
    EmbeddingDetector,
    HybridDetector,
    HybridRouterDetector,
    NLIDetector,
    LLMJudgeDetector,
)
from hsm_cr.config import ConflictConfig


class TestRuleBasedDetector:
    def setup_method(self):
        self.detector = RuleBasedDetector()

    def test_detect_java_rust_conflict(self):
        new = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Rust for backend."}
        old = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Java for backend."}
        assert self.detector.is_conflict(new, old) > 0.5

    def test_no_conflict_different_entity(self):
        new = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Rust."}
        old = {"memory_type": "goal", "entity": "user_goal_career",
               "content": "My goal is PhD."}
        assert self.detector.is_conflict(new, old) == 0.0

    def test_no_conflict_same_direction(self):
        new = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Java 21."}
        old = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Java for web."}
        assert self.detector.is_conflict(new, old) == 0.0

    def test_phd_startup_conflict(self):
        new = {"memory_type": "goal", "entity": "user_goal_career",
               "content": "I plan to start a company."}
        old = {"memory_type": "goal", "entity": "user_goal_career",
               "content": "My goal is to apply for a PhD."}
        assert self.detector.is_conflict(new, old) > 0.5

    def test_location_conflict(self):
        new = {"memory_type": "fact", "entity": "user_fact_location",
               "content": "I moved to Sydney."}
        old = {"memory_type": "fact", "entity": "user_fact_location",
               "content": "I live in Auckland."}
        assert self.detector.is_conflict(new, old) > 0.5


class TestConflictResolver:
    def setup_method(self):
        self.resolver = ConflictResolver()

    def test_resolve_no_conflict(self):
        new = {"memory_type": "preference", "entity": "user_preference_framework",
               "content": "I like React.", "importance": 0.8, "confidence": 0.9}
        old_memories = []
        result = self.resolver.resolve(new, old_memories)
        assert result["action"] == "coexist"

    def test_resolve_with_conflict(self):
        new = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Rust.", "importance": 0.85, "confidence": 0.85,
               "status": "active"}
        old_memories = [
            {"memory_type": "preference", "entity": "user_preference_language",
             "content": "I prefer Java.", "importance": 0.75, "confidence": 0.85,
             "status": "active", "memory_id": "old-1"}
        ]
        result = self.resolver.resolve(new, old_memories)
        assert result["action"] in ("replace", "downgrade")
        assert len(result["conflicted_memories"]) > 0

    def test_skips_historical_memories(self):
        new = {"memory_type": "preference", "entity": "user_preference_language",
               "content": "I prefer Rust.", "importance": 0.85, "confidence": 0.85}
        old_memories = [
            {"memory_type": "preference", "entity": "user_preference_language",
             "content": "I prefer Java.", "importance": 0.75, "confidence": 0.85,
             "status": "historical", "memory_id": "old-1"}
        ]
        result = self.resolver.resolve(new, old_memories)
        assert result["action"] == "coexist"


class TestNLIDetector:
    """NLIDetector tests use mocks so we never download the ~1.3GB model."""

    def _mk_detector(self):
        return NLIDetector(ConflictConfig())

    def test_pre_check_skips_different_memory_type(self):
        detector = self._mk_detector()
        m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
        m2 = {"memory_type": "goal", "entity": "lang", "content": "Become a PhD"}
        assert detector.is_conflict(m1, m2) == 0.0
        # model must NOT be loaded for the pre-check path
        assert detector._model is None

    def test_pre_check_skips_different_entity(self):
        detector = self._mk_detector()
        m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
        m2 = {"memory_type": "preference", "entity": "framework", "content": "I like Spring"}
        assert detector.is_conflict(m1, m2) == 0.0
        assert detector._model is None

    def test_empty_content_returns_zero(self):
        detector = self._mk_detector()
        m1 = {"memory_type": "preference", "entity": "lang", "content": ""}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
        assert detector.is_conflict(m1, m2) == 0.0
        assert detector._model is None

    def test_returns_contradiction_prob_when_above_threshold(self):
        pytest.importorskip("torch")
        detector = self._mk_detector()
        # Bypass _ensure_loaded by populating _model/_tokenizer directly
        # and stub torch.softmax to yield contradiction_prob = 0.8.
        detector._model = MagicMock()
        detector._tokenizer = MagicMock(return_value=MagicMock(to=lambda d: {}))
        detector._device = "cpu"

        with patch("hsm_cr.conflict_resolver.NLIDetector._ensure_loaded"):
            with patch("torch.no_grad"), patch("torch.softmax") as mock_softmax:
                # Simulate logits → softmax output [contradiction=0.8, neutral=0.1, entailment=0.1]
                mock_probs = MagicMock()
                mock_probs.__getitem__ = lambda self, idx: [0.8, 0.1, 0.1][idx] if isinstance(idx, int) else None
                mock_softmax.return_value = [mock_probs]

                # Tokenizer returns an object with .to(device); model returns logits
                detector._tokenizer = MagicMock()
                detector._tokenizer.return_value = MagicMock()
                detector._tokenizer.return_value.to = MagicMock(return_value={})
                detector._model.return_value = MagicMock(logits=MagicMock())

                m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
                m2 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Rust"}
                score = detector.is_conflict(m2, m1)
                assert score == pytest.approx(0.8)

    def test_returns_zero_when_below_threshold(self):
        pytest.importorskip("torch")
        detector = self._mk_detector()
        detector.config.nli_contradiction_threshold = 0.7
        detector._model = MagicMock()
        detector._tokenizer = MagicMock()
        detector._tokenizer.return_value = MagicMock()
        detector._tokenizer.return_value.to = MagicMock(return_value={})
        detector._device = "cpu"
        detector._model.return_value = MagicMock(logits=MagicMock())

        with patch("hsm_cr.conflict_resolver.NLIDetector._ensure_loaded"):
            with patch("torch.no_grad"), patch("torch.softmax") as mock_softmax:
                mock_probs = MagicMock()
                mock_probs.__getitem__ = lambda self, idx: [0.4, 0.3, 0.3][idx]
                mock_softmax.return_value = [mock_probs]

                m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
                m2 = {"memory_type": "preference", "entity": "lang", "content": "I like coffee"}
                score = detector.is_conflict(m2, m1)
                assert score == 0.0

    def test_resolve_model_source_returns_local_path_when_present(self, tmp_path):
        """If <repo_root>/models/<name>/config.json exists, the resolver
        returns that path so transformers loads it from there instead of
        the HF cache.
        """
        # Build a fake project layout under tmp_path
        repo = tmp_path / "fake_repo"
        (repo / "models" / "fake-model").mkdir(parents=True)
        (repo / "models" / "fake-model" / "config.json").write_text("{}")
        (repo / "setup.py").write_text("")  # marks the repo root

        with patch.object(NLIDetector, "_find_repo_root", return_value=str(repo)):
            resolved = NLIDetector._resolve_model_source("fake-model")
        assert resolved == str(repo / "models" / "fake-model")

    def test_resolve_model_source_falls_back_to_hf_id_when_local_missing(
        self, tmp_path
    ):
        """If no local copy exists, the original name is returned so HF
        cache resolution kicks in (current default behaviour).
        """
        repo = tmp_path / "fake_repo"
        (repo / "models").mkdir(parents=True)
        (repo / "setup.py").write_text("")

        with patch.object(NLIDetector, "_find_repo_root", return_value=str(repo)):
            resolved = NLIDetector._resolve_model_source("roberta-large-mnli")
        assert resolved == "roberta-large-mnli"

    def test_resolve_model_source_accepts_existing_path(self, tmp_path):
        """If `name` is already a path to a directory with config.json,
        return it as-is — useful for users who want to point at an
        arbitrary directory.
        """
        explicit = tmp_path / "my-mnli-checkpoint"
        explicit.mkdir()
        (explicit / "config.json").write_text("{}")

        resolved = NLIDetector._resolve_model_source(str(explicit))
        assert resolved == str(explicit)


class TestLLMJudgeDetector:
    """LLMJudgeDetector tests mock the Anthropic client; no real API calls."""

    def test_pre_check_skips_different_memory_type(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        m1 = {"memory_type": "preference", "entity": "lang", "content": "X"}
        m2 = {"memory_type": "goal", "entity": "lang", "content": "Y"}
        assert detector.is_conflict(m1, m2) == 0.0
        assert detector._client is None  # no client construction needed

    def test_pre_check_skips_different_entity(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        m1 = {"memory_type": "preference", "entity": "lang", "content": "X"}
        m2 = {"memory_type": "preference", "entity": "framework", "content": "Y"}
        assert detector.is_conflict(m1, m2) == 0.0
        assert detector._client is None

    def test_returns_confidence_when_judge_says_conflict(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"conflict": true, "confidence": 0.9, "reason": "ok"}')]
        mock_client.messages.create.return_value = mock_response
        detector._client = ("anthropic", mock_client)

        m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Rust"}
        score = detector.is_conflict(m2, m1)
        assert score == pytest.approx(0.9)

    def test_returns_zero_when_judge_says_no_conflict(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"conflict": false, "confidence": 0.1, "reason": "ok"}')]
        mock_client.messages.create.return_value = mock_response
        detector._client = ("anthropic", mock_client)

        m1 = {"memory_type": "preference", "entity": "lang", "content": "I prefer Java"}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "I like Spring Boot"}
        assert detector.is_conflict(m2, m1) == 0.0

    def test_handles_markdown_fenced_json(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='```json\n{"conflict": true, "confidence": 0.7}\n```')]
        mock_client.messages.create.return_value = mock_response
        detector._client = ("anthropic", mock_client)

        m1 = {"memory_type": "preference", "entity": "lang", "content": "A"}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "B"}
        assert detector.is_conflict(m2, m1) == pytest.approx(0.7)

    def test_fails_closed_on_network_error(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("network down")
        detector._client = ("anthropic", mock_client)

        m1 = {"memory_type": "preference", "entity": "lang", "content": "A"}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "B"}
        # Should NOT raise; should return 0.0 (no conflict detected)
        assert detector.is_conflict(m2, m1) == 0.0

    def test_fails_closed_on_malformed_json(self):
        detector = LLMJudgeDetector(ConflictConfig(llm_judge_enabled=True))
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="this is not JSON at all")]
        mock_client.messages.create.return_value = mock_response
        detector._client = ("anthropic", mock_client)

        m1 = {"memory_type": "preference", "entity": "lang", "content": "A"}
        m2 = {"memory_type": "preference", "entity": "lang", "content": "B"}
        assert detector.is_conflict(m2, m1) == 0.0


class TestHybridRouterDetector:
    """Routed cascade: rule -> NLI -> LLM-Judge with embedding as a
    near-duplicate negative pre-filter.

    All tests use mocks for the underlying detectors so that no model
    download or API call is required.
    """

    SAME_SLOT = {
        "memory_type": "preference",
        "entity": "user_preference_language",
    }

    def _mk_pair(self, old_content="I prefer Java", new_content="I prefer Rust"):
        old = dict(self.SAME_SLOT, content=old_content)
        new = dict(self.SAME_SLOT, content=new_content)
        return new, old

    def _build(self, *, hybrid_use_nli=True, hybrid_use_llm=False,
               llm_judge_enabled=False):
        config = ConflictConfig(
            hybrid_use_nli=hybrid_use_nli,
            hybrid_use_llm=hybrid_use_llm,
            llm_judge_enabled=llm_judge_enabled,
        )
        return HybridRouterDetector(config)

    def _disable_near_dup_filter(self, detector):
        """Force the near-duplicate filter to always say 'not a duplicate'."""
        detector._is_near_duplicate = lambda new, old: False

    def test_pre_check_skips_unrelated_memories(self):
        detector = self._build()
        m1 = {"memory_type": "preference", "entity": "lang", "content": "X"}
        m2 = {"memory_type": "goal", "entity": "lang", "content": "Y"}
        # Underlying detectors must not be touched if pre-check fails.
        detector._rule = MagicMock()
        detector._nli = MagicMock()
        assert detector.is_conflict(m1, m2) == 0.0
        detector._rule.is_conflict.assert_not_called()
        detector._nli.is_conflict.assert_not_called()

    def test_tier1_rule_wins_immediately(self):
        detector = self._build()
        self._disable_near_dup_filter(detector)
        # Mock rule to fire; NLI/LLM should not be touched.
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 1.0
        detector._nli = MagicMock()
        detector._llm = MagicMock()

        new, old = self._mk_pair()
        score = detector.is_conflict(new, old)
        assert score == 1.0
        detector._rule.is_conflict.assert_called_once()
        detector._nli.is_conflict.assert_not_called()
        detector._llm.is_conflict.assert_not_called()

    def test_tier2_nli_fallback_when_rule_silent(self):
        detector = self._build()
        self._disable_near_dup_filter(detector)
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 0.0  # rule didn't fire
        detector._nli = MagicMock()
        detector._nli.is_conflict.return_value = 0.85  # NLI says contradiction
        detector._llm = MagicMock()

        new, old = self._mk_pair()
        score = detector.is_conflict(new, old)
        assert score == pytest.approx(0.85)
        detector._rule.is_conflict.assert_called_once()
        detector._nli.is_conflict.assert_called_once()
        detector._llm.is_conflict.assert_not_called()

    def test_tier3_llm_fallback_when_nli_uncertain(self):
        detector = self._build(
            hybrid_use_llm=True, llm_judge_enabled=True
        )
        self._disable_near_dup_filter(detector)
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 0.0
        detector._nli = MagicMock()
        detector._nli.is_conflict.return_value = 0.2  # NLI not confident
        detector._llm = MagicMock()
        detector._llm.is_conflict.return_value = 0.9  # LLM says yes

        new, old = self._mk_pair()
        score = detector.is_conflict(new, old)
        assert score == pytest.approx(0.9)
        detector._rule.is_conflict.assert_called_once()
        detector._nli.is_conflict.assert_called_once()
        detector._llm.is_conflict.assert_called_once()

    def test_returns_zero_when_no_tier_fires(self):
        detector = self._build()
        self._disable_near_dup_filter(detector)
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 0.0
        detector._nli = MagicMock()
        detector._nli.is_conflict.return_value = 0.0
        detector._llm = None

        new, old = self._mk_pair()
        assert detector.is_conflict(new, old) == 0.0

    def test_near_duplicate_short_circuits(self):
        detector = self._build()
        # Force "yes, near duplicate" → all positive detectors must be skipped.
        detector._is_near_duplicate = lambda new, old: True
        detector._rule = MagicMock()
        detector._nli = MagicMock()
        detector._llm = MagicMock()

        new, old = self._mk_pair("I prefer Java", "I prefer Java.")
        assert detector.is_conflict(new, old) == 0.0
        detector._rule.is_conflict.assert_not_called()
        detector._nli.is_conflict.assert_not_called()
        detector._llm.is_conflict.assert_not_called()

    def test_graceful_degradation_when_nli_unavailable(self):
        detector = self._build()
        self._disable_near_dup_filter(detector)
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 0.0
        # Simulate NLI dependency missing: is_conflict raises RuntimeError.
        detector._nli = MagicMock()
        detector._nli.is_conflict.side_effect = RuntimeError(
            "NLIDetector requires `transformers` and `torch`."
        )

        new, old = self._mk_pair()
        score = detector.is_conflict(new, old)
        assert score == 0.0
        # The router should have caught the error and disabled the tier.
        assert detector._nli is None

    def test_graceful_degradation_when_llm_disabled(self):
        # hybrid_use_llm=False (default) → _llm must be None
        detector = self._build()
        assert detector._llm is None

        # Even when llm_judge_enabled=True, hybrid_use_llm=False keeps it off.
        detector_no_hybrid_llm = self._build(
            hybrid_use_llm=False, llm_judge_enabled=True
        )
        assert detector_no_hybrid_llm._llm is None

    def test_threshold_at_exactly_half_does_not_fire(self):
        # The cascade uses score > 0.5 for "fire"; exactly 0.5 must NOT fire.
        detector = self._build()
        self._disable_near_dup_filter(detector)
        detector._rule = MagicMock()
        detector._rule.is_conflict.return_value = 0.5  # boundary
        detector._nli = MagicMock()
        detector._nli.is_conflict.return_value = 0.5  # boundary
        detector._llm = None

        new, old = self._mk_pair()
        # Neither tier should win → final score 0
        assert detector.is_conflict(new, old) == 0.0


class TestConflictResolverDetectorSelection:
    """Verify ConflictResolver._build_detector wiring."""

    def test_default_is_rule_based(self):
        resolver = ConflictResolver()
        assert isinstance(resolver.detector, RuleBasedDetector)
        assert resolver.detector_type == "rule"

    def test_use_embedding_flag_picks_hybrid(self):
        # Backward compat: use_embedding=True historically wired up HybridDetector
        resolver = ConflictResolver(use_embedding=True)
        assert isinstance(resolver.detector, HybridDetector)
        assert resolver.detector_type == "hybrid"

    def test_explicit_detector_type_overrides_use_embedding(self):
        resolver = ConflictResolver(use_embedding=True, detector_type="rule")
        assert isinstance(resolver.detector, RuleBasedDetector)

    def test_detector_type_nli(self):
        resolver = ConflictResolver(detector_type="nli")
        assert isinstance(resolver.detector, NLIDetector)
        # model is lazy-loaded, should not be loaded on construction
        assert resolver.detector._model is None

    def test_detector_type_llm_judge_requires_opt_in(self):
        config = ConflictConfig()  # llm_judge_enabled=False default
        with pytest.raises(RuntimeError, match="llm_judge_enabled=False"):
            ConflictResolver(config=config, detector_type="llm_judge")

    def test_detector_type_llm_judge_works_when_enabled(self):
        config = ConflictConfig(llm_judge_enabled=True)
        resolver = ConflictResolver(config=config, detector_type="llm_judge")
        assert isinstance(resolver.detector, LLMJudgeDetector)
        # client is lazy-loaded, should not be loaded on construction
        assert resolver.detector._client is None

    def test_unknown_detector_type_raises(self):
        with pytest.raises(ValueError, match="Unknown detector_type"):
            ConflictResolver(detector_type="not_a_real_detector")

    def test_config_detector_type_is_used(self):
        config = ConflictConfig(detector_type="rule")
        resolver = ConflictResolver(config=config)
        assert isinstance(resolver.detector, RuleBasedDetector)

    def test_detector_type_hybrid_router(self):
        resolver = ConflictResolver(detector_type="hybrid_router")
        assert isinstance(resolver.detector, HybridRouterDetector)
        # NLI tier is constructed (lazy-loaded model still None)
        assert resolver.detector._nli is not None
        assert resolver.detector._nli._model is None
        # LLM tier is off by default
        assert resolver.detector._llm is None
