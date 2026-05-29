import pytest
from hsm_cr.symbolic_extractor import SymbolicExtractor, RuleBasedExtractor, MemoryItem
from hsm_cr.config import ExtractorConfig


class TestRuleBasedExtractor:
    def setup_method(self):
        self.extractor = RuleBasedExtractor()

    def test_extract_preference(self):
        memories = self.extractor.extract("I prefer Rust for backend development.")
        assert len(memories) == 1
        assert memories[0].memory_type == "preference"
        assert memories[0].entity == "user_preference_language"

    def test_extract_goal(self):
        memories = self.extractor.extract("My goal is to apply for a PhD in AI.")
        assert len(memories) == 1
        assert memories[0].memory_type == "goal"
        assert memories[0].entity == "user_goal_career"

    def test_extract_identity(self):
        memories = self.extractor.extract("I am a software engineer.")
        assert len(memories) == 1
        assert memories[0].memory_type == "identity"
        assert memories[0].entity == "user_identity_career"

    def test_extract_location(self):
        memories = self.extractor.extract("I moved to Sydney last month.")
        assert len(memories) == 1
        assert memories[0].memory_type == "fact"
        assert memories[0].entity == "user_fact_location"

    def test_extract_chinese(self):
        memories = self.extractor.extract("我喜欢用Python写代码")
        assert len(memories) == 1
        assert memories[0].memory_type == "preference"

    def test_no_extraction(self):
        memories = self.extractor.extract("The weather is nice today.")
        assert len(memories) == 0

    def test_entity_word_boundary(self):
        memories = self.extractor.extract("My goal is to go to the store.")
        assert len(memories) == 1
        assert memories[0].entity == "user_goal"  # "go" should not match "go" language

    def test_memory_item_fields(self):
        memories = self.extractor.extract("I prefer Java for web apps.")
        m = memories[0]
        assert m.memory_id is not None
        assert m.confidence > 0
        assert m.importance > 0
        assert m.timestamp is not None
        assert m.status == "active"


class TestSymbolicExtractorFactory:
    def test_default_uses_rule_based(self):
        extractor = SymbolicExtractor()
        memories = extractor.extract("I prefer Python.")
        assert len(memories) == 1

    def test_to_dicts(self):
        extractor = SymbolicExtractor()
        memories = extractor.extract("I prefer Python.")
        dicts = extractor.to_dicts(memories)
        assert isinstance(dicts[0], dict)
        assert "memory_type" in dicts[0]
