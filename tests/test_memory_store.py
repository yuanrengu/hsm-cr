import os

import pytest
from hsm_cr.memory_store import MemoryStore
from hsm_cr.config import MemoryStoreConfig
from datetime import datetime, timezone
import uuid


TEST_STORE_PATH = "test_memory_store.json"


class TestMemoryStore:
    def setup_method(self):
        if os.path.exists(TEST_STORE_PATH):
            os.remove(TEST_STORE_PATH)
        config = MemoryStoreConfig(path=TEST_STORE_PATH)
        self.store = MemoryStore(config=config)

    def teardown_method(self):
        if os.path.exists(TEST_STORE_PATH):
            os.remove(TEST_STORE_PATH)

    def _make_memory(self, content, entity="user_preference_language",
                     memory_type="preference", importance=0.8, confidence=0.85):
        return {
            "memory_id": str(uuid.uuid4()),
            "memory_type": memory_type,
            "content": content,
            "entity": entity,
            "confidence": confidence,
            "importance": importance,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "active",
            "source": "test",
        }

    def test_add_memory(self):
        m = self._make_memory("I prefer Java.")
        result = self.store.add_memory(m)
        assert result["action"] == "coexist"
        assert len(self.store.all_memories()) == 1

    def test_conflict_resolution(self):
        m1 = self._make_memory("I prefer Java for backend.")
        m2 = self._make_memory("I prefer Rust for backend.")
        self.store.add_memory(m1)
        result = self.store.add_memory(m2)
        assert result["action"] in ("replace", "downgrade")

        memories = self.store.all_memories()
        statuses = [m["status"] for m in memories]
        assert "historical" in statuses

    def test_retrieve_with_query(self):
        self.store.add_memory(self._make_memory("I prefer Java for web apps."))
        self.store.add_memory(self._make_memory(
            "My goal is PhD.", entity="user_goal_career", memory_type="goal"))

        results = self.store.retrieve(query="Java web")
        assert len(results) > 0
        assert "Java" in results[0]["content"]

    def test_retrieve_top_k(self):
        for i in range(10):
            self.store.add_memory(self._make_memory(
                f"I prefer tool {i}.", entity=f"user_preference_{i}"))
        results = self.store.retrieve(top_k=3)
        assert len(results) == 3

    def test_active_memories(self):
        m1 = self._make_memory("I prefer Java.")
        m2 = self._make_memory("I prefer Rust.")
        self.store.add_memory(m1)
        self.store.add_memory(m2)
        active = self.store.active_memories()
        for m in active:
            assert m["status"] == "active"

    def test_historical_memories(self):
        # Java vs Rust on the same entity is a known opposite_pairs conflict, so
        # at least one record should end up downgraded to historical.
        m1 = self._make_memory("I prefer Java.")
        m2 = self._make_memory("I prefer Rust.")
        self.store.add_memory(m1)
        self.store.add_memory(m2)
        historical = self.store.historical_memories()
        assert len(historical) >= 1
        for m in historical:
            assert m["status"] == "historical"

    def test_archived_on_replace(self):
        # A clearly stronger new memory triggers replace; the old memory should
        # be archived (kept for lineage), not deleted from the store.
        m1 = self._make_memory("I prefer Java.", importance=0.5, confidence=0.5)
        m2 = self._make_memory("I prefer Rust.", importance=0.95, confidence=0.95)
        self.store.add_memory(m1)
        result = self.store.add_memory(m2)
        assert result["action"] == "replace"

        all_memories = self.store.all_memories()
        assert len(all_memories) == 2

        archived = self.store.archived_memories()
        assert len(archived) == 1
        assert archived[0]["content"] == "I prefer Java."
        assert archived[0]["status"] == "archived"

    def test_creates_parent_directory(self, tmp_path):
        nested_store = tmp_path / "nested" / "memory" / "store.json"
        config = MemoryStoreConfig(path=str(nested_store))
        store = MemoryStore(config=config)
        assert nested_store.exists()
        assert store.all_memories() == []

    def test_reinforcement_increases_frequency_without_duplication(self):
        m = self._make_memory("I prefer Rust for backend.")
        self.store.add_memory(m)
        self.store.add_memory(self._make_memory("I prefer Rust for backend."))

        all_memories = self.store.all_memories()
        assert len(all_memories) == 1
        assert all_memories[0]["frequency"] == 2
        assert all_memories[0]["status"] == "active"

    def test_reinforcement_can_promote_historical_memory(self):
        old_strong = self._make_memory("I prefer Java.", importance=0.7, confidence=0.7)
        new_weak = self._make_memory("I prefer Rust.", importance=0.52, confidence=0.52)

        self.store.add_memory(old_strong)
        first = self.store.add_memory(new_weak)
        second = self.store.add_memory(self._make_memory("I prefer Rust.", importance=0.52, confidence=0.52))
        third = self.store.add_memory(self._make_memory("I prefer Rust.", importance=0.52, confidence=0.52))

        assert first["action"] == "ignore"
        assert second["action"] == "ignore"
        assert third["action"] in ("downgrade", "replace")

        memories = self.store.all_memories()
        rust = [m for m in memories if "Rust" in m["content"]][0]
        java = [m for m in memories if "Java" in m["content"]][0]

        assert rust["status"] == "active"
        assert rust["frequency"] == 3
        assert java["status"] in ("historical", "archived")

    def test_archived_not_in_default_retrieval(self):
        m1 = self._make_memory("I prefer Java.", importance=0.5, confidence=0.5)
        m2 = self._make_memory("I prefer Rust.", importance=0.95, confidence=0.95)
        self.store.add_memory(m1)
        result = self.store.add_memory(m2)
        assert result["action"] == "replace"

        retrieved = self.store.retrieve()
        assert len(retrieved) == 1
        assert retrieved[0]["status"] == "active"
        assert "Rust" in retrieved[0]["content"]

        all_memories = self.store.all_memories()
        assert len(all_memories) == 2

    def test_historical_not_in_default_retrieval(self):
        m1 = self._make_memory("I prefer Java.", importance=0.7, confidence=0.7)
        m2 = self._make_memory("I prefer Rust.", importance=0.6, confidence=0.6)
        self.store.add_memory(m1)
        self.store.add_memory(m2)

        retrieved = self.store.retrieve()
        statuses = [m["status"] for m in retrieved]
        assert "historical" not in statuses
        assert all(s == "active" for s in statuses)

    def test_historical_included_with_flag(self):
        m1 = self._make_memory("I prefer Java.", importance=0.7, confidence=0.7)
        m2 = self._make_memory("I prefer Rust.", importance=0.6, confidence=0.6)
        self.store.add_memory(m1)
        self.store.add_memory(m2)

        retrieved_with_historical = self.store.retrieve(include_historical=True)
        assert len(retrieved_with_historical) == 2

        statuses = [m["status"] for m in retrieved_with_historical]
        assert "active" in statuses
        assert "historical" in statuses

    def test_historical_weight_discount(self):
        m1 = self._make_memory("I prefer Java.", importance=0.7, confidence=0.7)
        m2 = self._make_memory("I prefer Rust.", importance=0.6, confidence=0.6)
        self.store.add_memory(m1)
        self.store.add_memory(m2)

        retrieved = self.store.retrieve(include_historical=True, historical_weight=0.3)
        assert len(retrieved) == 2

        active_mem = [m for m in retrieved if m["status"] == "active"][0]
        historical_mem = [m for m in retrieved if m["status"] == "historical"][0]

        assert active_mem["active_score"] > historical_mem["active_score"]
        assert historical_mem["active_score"] > 0

    def test_archived_included_with_flag(self):
        m1 = self._make_memory("I prefer Java.", importance=0.5, confidence=0.5)
        m2 = self._make_memory("I prefer Rust.", importance=0.95, confidence=0.95)
        self.store.add_memory(m1)
        self.store.add_memory(m2)

        retrieved_all = self.store.retrieve(include_archived=True)
        assert len(retrieved_all) == 2

        statuses = [m["status"] for m in retrieved_all]
        assert "active" in statuses
        assert "archived" in statuses

    def test_all_statuses_with_both_flags(self):
        m1 = self._make_memory("I prefer Java.", importance=0.5, confidence=0.5)
        m2 = self._make_memory("I prefer Rust.", importance=0.7, confidence=0.7)
        m3 = self._make_memory("I prefer Python.", importance=0.95, confidence=0.95)

        self.store.add_memory(m1)
        self.store.add_memory(m2)
        self.store.add_memory(m3)

        retrieved = self.store.retrieve(include_historical=True, include_archived=True)
        statuses = set(m["status"] for m in retrieved)

        assert "active" in statuses
        assert len(retrieved) >= 2

    def test_disable_conflict_resolution(self):
        config = MemoryStoreConfig(path=TEST_STORE_PATH)
        store = MemoryStore(config=config, enable_conflict=False)

        m1 = self._make_memory("I prefer Java.", importance=0.7, confidence=0.7)
        m2 = self._make_memory("I prefer Rust.", importance=0.6, confidence=0.6)
        store.add_memory(m1)
        result = store.add_memory(m2)

        assert result["action"] == "coexist"
        assert result["reason"] == "conflict resolution disabled"

        memories = store.all_memories()
        assert len(memories) == 2
        assert all(m["status"] == "active" for m in memories)

    def test_disable_temporal_scoring(self):
        config = MemoryStoreConfig(path=TEST_STORE_PATH)
        store = MemoryStore(config=config, enable_temporal=False)

        m = self._make_memory("I prefer Java.", importance=0.8, confidence=0.9)
        store.add_memory(m)

        memories = store.all_memories()
        score = store.scorer.score(memories[0])
        expected = 0.8 * 0.9
        assert abs(score - expected) < 0.01

    def test_disable_forgetting(self):
        config = MemoryStoreConfig(path=TEST_STORE_PATH)
        store = MemoryStore(config=config, enable_forgetting=False)

        m = self._make_memory("I prefer Java.", importance=0.1, confidence=0.1)
        store.add_memory(m)

        forgotten = store.apply_forgetting()
        assert len(forgotten) == 0

        memories = store.all_memories()
        assert len(memories) == 1
        assert memories[0]["status"] == "active"
