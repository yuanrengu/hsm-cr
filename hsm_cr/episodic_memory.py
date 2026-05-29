# episodic_memory.py

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from datetime import datetime, timezone
import uuid


def _parse_iso_timestamp(timestamp: str) -> Optional[datetime]:
    if not isinstance(timestamp, str) or not timestamp:
        return None
    normalized = timestamp.replace("Z", "+00:00") if timestamp.endswith("Z") else timestamp
    try:
        parsed = datetime.fromisoformat(normalized)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class Episode:
    episode_id: str
    title: str
    memory_ids: List[str]
    summary: str
    start_time: str
    end_time: str
    status: str = "active"
    tags: List[str] = field(default_factory=list)


class EpisodicMemory:
    """L2 Episodic Memory: aggregates L1 atomic memories into coherent episodes.

    An episode groups related memories from a session or task context,
    providing higher-level narrative structure for the agent's memory.
    """

    def __init__(self):
        self.episodes: List[Episode] = []

    def create_episode(
        self,
        memories: List[Dict],
        title: str = "",
        tags: Optional[List[str]] = None,
    ) -> Episode:
        if not memories:
            raise ValueError("Cannot create episode from empty memory list")

        memory_ids = [m["memory_id"] for m in memories]
        valid_timestamps = [
            ts for ts in (_parse_iso_timestamp(m.get("timestamp", "")) for m in memories) if ts is not None
        ]
        if valid_timestamps:
            start_time = min(valid_timestamps).isoformat()
            end_time = max(valid_timestamps).isoformat()
        else:
            now_iso = datetime.now(timezone.utc).isoformat()
            start_time = end_time = now_iso
        summary = self._summarize(memories)

        episode = Episode(
            episode_id=str(uuid.uuid4()),
            title=title or self._generate_title(memories),
            memory_ids=memory_ids,
            summary=summary,
            start_time=start_time,
            end_time=end_time,
            tags=tags or self._infer_tags(memories),
        )
        self.episodes.append(episode)
        return episode

    def _summarize(self, memories: List[Dict]) -> str:
        contents = [m.get("content", "") for m in memories]
        types = set(m.get("memory_type", "") for m in memories)
        return f"Episode with {len(memories)} memories covering: {', '.join(types)}. " \
               f"Key statements: {'; '.join(contents[:3])}"

    def _generate_title(self, memories: List[Dict]) -> str:
        types = set(m.get("memory_type", "") for m in memories)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return f"Session {now}: {', '.join(types)}"

    def _infer_tags(self, memories: List[Dict]) -> List[str]:
        tags = set()
        for m in memories:
            tags.add(m.get("memory_type", "unknown"))
            entity = m.get("entity", "")
            if entity:
                tags.add(entity)
        return list(tags)

    def get_active_episodes(self) -> List[Episode]:
        return [e for e in self.episodes if e.status == "active"]

    def find_episodes_by_memory(self, memory_id: str) -> List[Episode]:
        return [e for e in self.episodes if memory_id in e.memory_ids]

    def to_dicts(self) -> List[Dict]:
        return [asdict(e) for e in self.episodes]

    def load_from_dicts(self, data: List[Dict]):
        self.episodes = []
        for d in data:
            self.episodes.append(Episode(**d))


class PersonaMemory:
    """L3 Persona Memory: synthesizes stable user profile from episodes.

    Aggregates episodic patterns into a coherent persona representation
    that captures the user's stable traits, preferences, and goals.
    """

    def __init__(self):
        self.traits: Dict[str, Dict] = {}

    def update_from_episodes(self, episodes: List[Episode], all_memories: List[Dict]):
        seen_memory_ids: set = set()
        for episode in episodes:
            episode_memories = [
                m for m in all_memories
                if m.get("memory_id") in episode.memory_ids and m.get("status") == "active"
            ]
            for m in episode_memories:
                memory_id = m.get("memory_id")
                if memory_id in seen_memory_ids:
                    continue
                seen_memory_ids.add(memory_id)

                entity = m.get("entity", "unknown")
                existing = self.traits.get(entity)
                count = (existing.get("reinforcement_count", 0) if existing else 0) + 1
                m_ts = m.get("timestamp", "")
                m_ts_parsed = _parse_iso_timestamp(m_ts)
                existing_last_updated = existing.get("last_updated", "") if existing else ""
                existing_ts_parsed = _parse_iso_timestamp(existing_last_updated) if existing else None

                if existing is None:
                    should_replace = True
                elif m_ts_parsed is not None and existing_ts_parsed is not None:
                    should_replace = m_ts_parsed >= existing_ts_parsed
                elif m_ts_parsed is not None and existing_ts_parsed is None:
                    should_replace = True
                elif m_ts_parsed is None and existing_ts_parsed is not None:
                    should_replace = False
                else:
                    should_replace = m_ts >= existing_last_updated

                if should_replace:
                    self.traits[entity] = {
                        "memory_type": m.get("memory_type"),
                        "value": m.get("content"),
                        "confidence": m.get("confidence", 0.5),
                        "last_updated": m_ts_parsed.isoformat() if m_ts_parsed is not None else m_ts,
                        "reinforcement_count": count,
                    }
                else:
                    existing["reinforcement_count"] = count

    def get_persona_summary(self) -> Dict[str, Dict]:
        return dict(self.traits)

    def get_stable_traits(self, min_reinforcement: int = 2) -> Dict[str, Dict]:
        return {
            k: v for k, v in self.traits.items()
            if v.get("reinforcement_count", 0) >= min_reinforcement
        }
