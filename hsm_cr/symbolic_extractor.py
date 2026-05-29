# symbolic_extractor.py

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import List, Literal, Optional
from datetime import datetime, timezone
import uuid
import json
import re

from hsm_cr.config import ExtractorConfig


MemoryType = Literal["preference", "goal", "identity", "fact", "episode"]


@dataclass
class MemoryItem:
    memory_id: str
    memory_type: MemoryType
    content: str
    entity: str
    confidence: float
    importance: float
    timestamp: str
    status: str = "active"
    source: str = "conversation"


class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, user_input: str) -> List[MemoryItem]:
        ...

    def to_dicts(self, memories: List[MemoryItem]):
        return [asdict(m) for m in memories]


class RuleBasedExtractor(BaseExtractor):
    """Rule-based symbolic memory extractor for fast local inference."""

    DOMAIN_KEYWORDS = {
        "language": ["java", "rust", "python", "golang", "typescript", "javascript", "c++", "ruby"],
        "framework": ["react", "vue", "angular", "spring", "django", "flask", "express"],
        "career": [
            "phd", "startup", "company", "job", "research", "professor", "engineer",
            "博士", "留学", "创业", "公司", "工作", "研究", "工程师", "教授",
        ],
        "location": [
            "auckland", "sydney", "london", "tokyo", "new york", "beijing", "shanghai",
            "奥克兰", "悉尼", "伦敦", "东京", "纽约", "北京", "上海",
        ],
    }

    # Trigger phrases for each memory type. Kept as lists so that we can
    # add new patterns without growing the boolean expressions in extract().
    # Patterns are matched against the lower-cased input as substrings; word
    # boundary handling is intentionally loose because user utterances
    # routinely use contractions ("i'm") and possessives ("my goal is").
    PREFERENCE_TRIGGERS = [
        "i prefer", "i like", "i love", "i enjoy",
        "我喜欢", "我偏好", "我爱",
    ]
    GOAL_TRIGGERS = [
        "my goal", "i plan to", "i want to", "i'm planning",
        "i've decided", "i decided to", "i'm going to",
        "i'm applying", "i'm looking for", "i hope to", "i aim to",
        "我计划", "我要", "我想", "我希望", "我打算",
    ]
    IDENTITY_TRIGGERS = [
        "i am", "i'm",
        "i work at", "i've been at", "i just joined",
        "我是", "我在",
    ]
    LOCATION_TRIGGERS = [
        "i live in", "i moved to", "i've moved to", "i relocated to",
        "我住在", "我搬到",
    ]
    # Workplace / project facts ("our company uses X", "we use X").
    # Distinct from personal facts because the entity scope is the user's
    # workplace, not the user themselves.
    WORKPLACE_TRIGGERS = [
        "our company uses", "our company is",
        "we use", "we have", "we've completed", "we are using",
        "我们公司用", "我们用",
    ]

    _ASCII_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_])"
    _ASCII_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_])"

    @staticmethod
    def _matches_any(text_lower: str, original: str, triggers) -> bool:
        for t in triggers:
            t_lower = t.lower()
            # Chinese triggers should match the original (not the lowercased
            # version), since case folding does nothing useful for CJK.
            if any(ord(c) > 127 for c in t):
                if t in original:
                    return True
            else:
                if t_lower in text_lower:
                    return True
        return False


    @staticmethod
    def _keyword_in_text(keyword: str, text_lower: str) -> bool:
        kw = keyword.lower()
        if all(c.isascii() and (c.isalnum() or c in "+#") for c in kw):
            pattern = (
                RuleBasedExtractor._ASCII_BOUNDARY_LEFT
                + re.escape(kw)
                + RuleBasedExtractor._ASCII_BOUNDARY_RIGHT
            )
            return re.search(pattern, text_lower) is not None
        return kw in text_lower

    def _infer_entity(self, text: str, memory_type: str) -> str:
        text_lower = text.lower()
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            if any(self._keyword_in_text(kw, text_lower) for kw in keywords):
                return f"user_{memory_type}_{domain}"
        return f"user_{memory_type}"

    def extract(self, user_input: str) -> List[MemoryItem]:
        memories = []
        text = user_input.lower()
        now = datetime.now(timezone.utc).isoformat()

        if self._matches_any(text, user_input, self.PREFERENCE_TRIGGERS):
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type="preference",
                    content=user_input,
                    entity=self._infer_entity(user_input, "preference"),
                    confidence=0.85,
                    importance=0.75,
                    timestamp=now,
                )
            )

        if self._matches_any(text, user_input, self.GOAL_TRIGGERS):
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type="goal",
                    content=user_input,
                    entity=self._infer_entity(user_input, "goal"),
                    confidence=0.88,
                    importance=0.9,
                    timestamp=now,
                )
            )

        # LOCATION_TRIGGERS take precedence over IDENTITY_TRIGGERS for sentences
        # like "I'm now in Sydney" — those are facts, not identity statements.
        # Test the more specific LOCATION_TRIGGERS first; if they match, also
        # let identity match only when no location was found.
        location_matched = self._matches_any(text, user_input, self.LOCATION_TRIGGERS)

        if not location_matched and self._matches_any(text, user_input, self.IDENTITY_TRIGGERS):
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type="identity",
                    content=user_input,
                    entity=self._infer_entity(user_input, "identity"),
                    confidence=0.8,
                    importance=0.85,
                    timestamp=now,
                )
            )

        if location_matched:
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type="fact",
                    content=user_input,
                    entity="user_fact_location",
                    confidence=0.9,
                    importance=0.7,
                    timestamp=now,
                )
            )

        if self._matches_any(text, user_input, self.WORKPLACE_TRIGGERS):
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type="fact",
                    content=user_input,
                    entity=self._infer_entity(user_input, "fact_workplace"),
                    confidence=0.85,
                    importance=0.75,
                    timestamp=now,
                )
            )

        return memories


class LLMExtractor(BaseExtractor):
    """LLM-based extractor with provider-agnostic API support.

    Supports Anthropic (native SDK) and OpenAI-compatible providers
    (DeepSeek, OpenAI, Groq, etc.). Configure via ExtractorConfig or
    .env (LLM_JUDGE_PROVIDER / LLM_JUDGE_MODEL / LLM_JUDGE_API_KEY).
    """

    EXTRACTION_PROMPT = """Extract structured memory items from the following user message.
Return a JSON array where each item has:
- memory_type: one of "preference", "goal", "identity", "fact", "episode"
- content: the original statement
- entity: a short key like "user_preference", "user_goal", "user_location"
- confidence: float 0-1 (how certain is this extraction)
- importance: float 0-1 (how important is this to the user's profile)

User message: {input}

Return ONLY valid JSON array. If no memories can be extracted, return [].
"""

    _DEFAULT_BASE_URLS = {
        "deepseek": "https://api.deepseek.com/v1",
        "groq": "https://api.groq.com/openai/v1",
    }

    def __init__(self, config: Optional[ExtractorConfig] = None):
        self.config = config or ExtractorConfig(use_llm=True)
        # Apply .env overrides (reuse LLM_JUDGE_* vars for consistency)
        import os as _os
        for env_key, attr in [
            ("LLM_JUDGE_PROVIDER", "llm_provider"),
            ("LLM_JUDGE_MODEL", "llm_model"),
            ("LLM_JUDGE_API_KEY", "llm_api_key"),
            ("LLM_JUDGE_BASE_URL", "llm_base_url"),
        ]:
            val = _os.environ.get(env_key, "")
            if val:
                setattr(self.config, attr, val)
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client

        provider = self.config.llm_provider.lower()
        api_key = self.config.llm_api_key

        if not api_key:
            raise RuntimeError(
                "LLMExtractor requires LLM_JUDGE_API_KEY. "
                "Set it in .env: LLM_JUDGE_API_KEY=your-key"
            )

        if provider == "anthropic":
            try:
                import anthropic
            except ImportError:
                raise RuntimeError(
                    "LLMExtractor(provider=anthropic) requires `anthropic`. "
                    "Install with: pip install hsm-cr[llm]"
                ) from None
            self._client = ("anthropic", anthropic.Anthropic(api_key=api_key))
        else:
            try:
                import openai
            except ImportError:
                raise RuntimeError(
                    "LLMExtractor requires `openai` for non-Anthropic providers. "
                    "Install with: pip install openai"
                ) from None
            base_url = self.config.llm_base_url or None
            if not base_url:
                base_url = self._DEFAULT_BASE_URLS.get(provider, None)
            self._client = ("openai", openai.OpenAI(api_key=api_key, base_url=base_url))

        return self._client

    @staticmethod
    def _parse_llm_json(raw_text: str):
        """Parse LLM JSON output, tolerating ```json fences or surrounding prose."""
        if not raw_text:
            return None
        text = raw_text.strip()
        # Strip ```json ... ``` or ``` ... ``` fences
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # Last resort: extract the first top-level JSON array substring.
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None

    def extract(self, user_input: str) -> List[MemoryItem]:
        client_type, client = self._get_client()
        now = datetime.now(timezone.utc).isoformat()
        model = self.config.llm_model
        prompt = self.EXTRACTION_PROMPT.format(input=user_input)

        try:
            if client_type == "anthropic":
                response = client.messages.create(
                    model=model,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_text = response.content[0].text
            else:
                response = client.chat.completions.create(
                    model=model,
                    max_tokens=1024,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw_text = response.choices[0].message.content or ""
        except Exception:
            return []
        items = self._parse_llm_json(raw_text)
        if not isinstance(items, list):
            return []

        memories = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("confidence", 0) < self.config.confidence_threshold:
                continue
            memories.append(
                MemoryItem(
                    memory_id=str(uuid.uuid4()),
                    memory_type=item.get("memory_type", "fact"),
                    content=item.get("content", user_input),
                    entity=item.get("entity", "unknown"),
                    confidence=item.get("confidence", 0.7),
                    importance=item.get("importance", 0.5),
                    timestamp=now,
                    source="llm_extraction",
                )
            )
        return memories


class SymbolicExtractor:
    """Factory that selects the appropriate extractor based on config."""

    def __init__(self, config: Optional[ExtractorConfig] = None):
        self.config = config or ExtractorConfig()
        if self.config.use_llm:
            self._extractor = LLMExtractor(self.config)
        else:
            self._extractor = RuleBasedExtractor()

    def extract(self, user_input: str) -> List[MemoryItem]:
        return self._extractor.extract(user_input)

    def to_dicts(self, memories: List[MemoryItem]):
        return self._extractor.to_dicts(memories)