# memory_store.py

import json
import os
from typing import List, Dict, Optional

from hsm_cr.config import MemoryStoreConfig
from hsm_cr.temporal_scorer import TemporalScorer
from hsm_cr.conflict_resolver import ConflictResolver
from hsm_cr.episodic_memory import EpisodicMemory, PersonaMemory


class MemoryStore:
    """Persistent memory store with conflict resolution, episodic aggregation, and retrieval."""

    def __init__(
        self,
        config: Optional[MemoryStoreConfig] = None,
        use_embedding: bool = False,
        enable_conflict: bool = True,
        enable_temporal: bool = True,
        enable_forgetting: bool = True,
    ):
        self.config = config or MemoryStoreConfig()
        self.enable_conflict = enable_conflict
        self.enable_temporal = enable_temporal
        self.enable_forgetting = enable_forgetting

        self.scorer = TemporalScorer(enable_temporal=enable_temporal)
        self.resolver = ConflictResolver(use_embedding=use_embedding, scorer=self.scorer)
        self.episodic = EpisodicMemory()
        self.persona = PersonaMemory()

        if not os.path.exists(self.config.path):
            self._save([])

    def _load(self) -> List[Dict]:
        with open(self.config.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, memories: List[Dict]):
        path = self.config.path
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(memories, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    @staticmethod
    def _normalize_content(content: str) -> str:
        if not isinstance(content, str):
            return ""
        return content.strip().lower()

    @staticmethod
    def _coerce_frequency(value, default: int = 1) -> int:
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            return default
        return max(parsed, 0)

    def _find_reinforcement_index(self, new_memory: Dict, memories: List[Dict]) -> Optional[int]:
        target_type = new_memory.get("memory_type")
        target_entity = new_memory.get("entity")
        target_content = self._normalize_content(new_memory.get("content", ""))

        for index in range(len(memories) - 1, -1, -1):
            memory = memories[index]
            if memory.get("memory_type") != target_type:
                continue
            if memory.get("entity") != target_entity:
                continue
            if self._normalize_content(memory.get("content", "")) != target_content:
                continue
            return index
        return None

    def _apply_resolution(self, candidate_memory: Dict, memories: List[Dict], result: Dict):
        action = result["action"]
        if action == "replace":
            conflicted_ids = {m["memory_id"] for m in result["conflicted_memories"]}
            for memory in memories:
                if memory["memory_id"] in conflicted_ids:
                    memory["status"] = "archived"
            candidate_memory["status"] = "active"
            candidate_memory["conflict_resolution"] = result["reason"]
        elif action == "downgrade":
            conflicted_ids = {m["memory_id"] for m in result["conflicted_memories"]}
            for memory in memories:
                if memory["memory_id"] in conflicted_ids:
                    memory["status"] = "historical"
            candidate_memory["status"] = "active"
            candidate_memory["conflict_resolution"] = result["reason"]
        elif action == "ignore":
            candidate_memory["status"] = "historical"
            candidate_memory["conflict_resolution"] = result["reason"]
        else:
            candidate_memory["status"] = "active"
            candidate_memory.pop("conflict_resolution", None)

    def add_memory(self, new_memory: Dict) -> Dict:
        memories = self._load()
        candidate_memory = dict(new_memory)

        index = self._find_reinforcement_index(candidate_memory, memories)
        if index is not None:
            reinforced = dict(memories[index])
            reinforced["frequency"] = self._coerce_frequency(reinforced.get("frequency"), default=1) + 1

            if candidate_memory.get("timestamp"):
                reinforced["timestamp"] = candidate_memory["timestamp"]
            reinforced["confidence"] = max(
                float(reinforced.get("confidence", 0.5)),
                float(candidate_memory.get("confidence", 0.5)),
            )
            reinforced["importance"] = max(
                float(reinforced.get("importance", 0.5)),
                float(candidate_memory.get("importance", 0.5)),
            )
            if candidate_memory.get("source"):
                reinforced["source"] = candidate_memory["source"]

            other_memories = [m for i, m in enumerate(memories) if i != index]
            if self.enable_conflict:
                result = self.resolver.resolve(reinforced, other_memories)
                self._apply_resolution(reinforced, memories, result)
            else:
                reinforced["status"] = "active"
                result = {"action": "coexist", "conflicted_memories": [], "reason": "conflict resolution disabled"}
            memories[index] = reinforced
            self._save(memories)
            return result

        if "frequency" in candidate_memory:
            candidate_memory["frequency"] = self._coerce_frequency(candidate_memory.get("frequency"), default=1)
        else:
            candidate_memory["frequency"] = 1

        if self.enable_conflict:
            result = self.resolver.resolve(candidate_memory, memories)
            self._apply_resolution(candidate_memory, memories, result)
        else:
            candidate_memory["status"] = "active"
            result = {"action": "coexist", "conflicted_memories": [], "reason": "conflict resolution disabled"}
        memories.append(candidate_memory)
        self._save(memories)
        return result

    def retrieve(
        self,
        query: str = "",
        top_k: Optional[int] = None,
        include_historical: bool = False,
        historical_weight: float = 0.3,
        include_archived: bool = False,
    ) -> List[Dict]:
        memories = self._load()
        top_k = top_k or self.config.top_k_default

        candidate_memories = []
        for m in memories:
            status = m.get("status")
            if status == "active":
                candidate_memories.append(m)
            elif status == "historical" and include_historical:
                candidate_memories.append(m)
            elif status == "archived" and include_archived:
                candidate_memories.append(m)

        if query:
            query_lower = query.lower()
            for memory in candidate_memories:
                content_lower = memory.get("content", "").lower()
                relevance = 1.0 if query_lower in content_lower else 0.0
                query_words = set(query_lower.split())
                content_words = set(content_lower.split())
                overlap = len(query_words & content_words) / max(len(query_words), 1)
                relevance = max(relevance, overlap)
                memory["_relevance"] = relevance

        for memory in candidate_memories:
            base_score = self.scorer.score(memory)
            relevance = memory.pop("_relevance", 0.5)
            raw_score = base_score * 0.6 + relevance * 0.4

            status = memory.get("status")
            if status == "historical":
                memory["active_score"] = raw_score * historical_weight
            else:
                memory["active_score"] = raw_score

        ranked = sorted(candidate_memories, key=lambda x: x["active_score"], reverse=True)
        return ranked[:top_k]

    def apply_forgetting(self) -> List[Dict]:
        """Remove or archive memories below the forgetting threshold."""
        if not self.enable_forgetting:
            return []

        memories = self._load()
        forgotten = []
        for memory in memories:
            if memory.get("status") == "active" and self.scorer.should_forget(memory):
                memory["status"] = "forgotten"
                forgotten.append(memory)
        self._save(memories)
        return forgotten

    def create_episode(self, memory_ids: List[str], title: str = ""):
        memories = self._load()
        episode_memories = [m for m in memories if m["memory_id"] in memory_ids]
        return self.episodic.create_episode(episode_memories, title=title)

    def update_persona(self):
        memories = self._load()
        episodes = self.episodic.get_active_episodes()
        self.persona.update_from_episodes(episodes, memories)
        return self.persona.get_persona_summary()

    def all_memories(self) -> List[Dict]:
        return self._load()

    def active_memories(self) -> List[Dict]:
        return [m for m in self._load() if m.get("status") == "active"]

    def historical_memories(self) -> List[Dict]:
        return [m for m in self._load() if m.get("status") == "historical"]

    def archived_memories(self) -> List[Dict]:
        return [m for m in self._load() if m.get("status") == "archived"]
