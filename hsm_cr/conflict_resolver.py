# conflict_resolver.py

from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Optional
import json
import math
import os

from hsm_cr.config import ConflictConfig, ScorerConfig
from hsm_cr.temporal_scorer import TemporalScorer


ConflictAction = Literal["replace", "downgrade", "coexist", "ignore"]


class BaseConflictDetector(ABC):
    @abstractmethod
    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        """Return conflict score between 0 and 1. >0.5 means conflict."""
        ...


class RuleBasedDetector(BaseConflictDetector):
    """Keyword-pair based conflict detection."""

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        if new_memory["memory_type"] != old_memory["memory_type"]:
            return 0.0
        if new_memory["entity"] != old_memory["entity"]:
            return 0.0

        new_text = new_memory["content"].lower()
        old_text = old_memory["content"].lower()

        for a, b in self.config.opposite_pairs:
            if (a in new_text and b in old_text) or (b in new_text and a in old_text):
                return 1.0

        return 0.0


class EmbeddingDetector(BaseConflictDetector):
    """Embedding cosine similarity based conflict detection.

    Same entity + same type with very low semantic similarity is treated
    as a likely contradiction. The contradiction threshold is intentionally
    low (default 0.5) so that paraphrases or complementary statements are
    NOT flagged as conflicts. Below the threshold the conflict score is
    proportional to dissimilarity.
    """

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()
        self._model = None
        # Cache encoded vectors keyed by content string. The same memory text
        # is compared against many candidates during a session; without this
        # cache an O(N) scenario does O(N^2) encode calls.
        self._embedding_cache: Dict[str, list] = {}

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers required for EmbeddingDetector: "
                    "pip install sentence-transformers"
                )
        return self._model

    def _encode(self, text: str):
        cached = self._embedding_cache.get(text)
        if cached is not None:
            return cached
        model = self._get_model()
        # encode returns list/array of vectors; we ask for one at a time so
        # that the cache key is a single string.
        vec = model.encode([text])[0]
        self._embedding_cache[text] = vec
        return vec

    def _cosine_similarity(self, vec_a, vec_b) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        if new_memory["memory_type"] != old_memory["memory_type"]:
            return 0.0
        if new_memory["entity"] != old_memory["entity"]:
            return 0.0

        new_vec = self._encode(new_memory["content"])
        old_vec = self._encode(old_memory["content"])
        similarity = self._cosine_similarity(new_vec, old_vec)

        threshold = self.config.embedding_contradiction_threshold
        if similarity >= threshold:
            return 0.0
        # Linearly map similarity in [0, threshold) to a conflict score in (0.5, 1.0],
        # so the resolver (which requires score > 0.5) actually fires.
        return 0.5 + 0.5 * (1.0 - similarity / threshold) if threshold > 0 else 1.0


class HybridDetector(BaseConflictDetector):
    """Combines rule-based and embedding-based detection."""

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()
        self.rule_detector = RuleBasedDetector(self.config)
        self.embedding_detector = EmbeddingDetector(self.config)

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        rule_score = self.rule_detector.is_conflict(new_memory, old_memory)
        if rule_score > 0.5:
            return rule_score

        return self.embedding_detector.is_conflict(new_memory, old_memory)


class NLIDetector(BaseConflictDetector):
    """NLI-based conflict detection using roberta-large-mnli.

    Treats the older memory as premise and the newer memory as hypothesis,
    then reads off the contradiction probability. Same entity + same type
    pre-checks are applied first to skip unrelated memories without paying
    the model cost.

    Model is lazy-loaded on first use (~1.3GB). Requires:
        pip install hsm-cr[nli]
    """

    # roberta-large-mnli label order
    _CONTRADICTION_INDEX = 0
    _NEUTRAL_INDEX = 1
    _ENTAILMENT_INDEX = 2

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()
        self._tokenizer = None
        self._model = None
        self._device = None
        # Cache (premise, hypothesis) -> contradiction_prob. NLI is a
        # pair-wise model so we cannot cache single sides, but identical
        # pairs (which appear when the same memory is compared across
        # multiple turns) can be hit instantly.
        self._pair_cache: Dict[tuple, float] = {}

    @staticmethod
    def _find_repo_root() -> Optional[str]:
        """Walk up from this file until we find a directory containing
        setup.py. Returns None if we hit the filesystem root first
        (e.g. when the package is installed into site-packages).
        """
        here = os.path.dirname(os.path.abspath(__file__))
        for _ in range(8):  # bounded loop, repo isn't 8 levels deep
            if os.path.isfile(os.path.join(here, "setup.py")):
                return here
            parent = os.path.dirname(here)
            if parent == here:
                return None
            here = parent
        return None

    @classmethod
    def _resolve_model_source(cls, name: str) -> str:
        """Resolve `name` to either a local path or a HuggingFace repo id.

        Resolution order:
          1. If `name` is an existing path on disk, use it as-is.
          2. If <repo_root>/models/<name>/ exists with config.json, use
             that path (project-local cache, populated by
             scripts/download_nli_model.sh or a manual copy).
          3. Otherwise return `name` unchanged so HuggingFace's own cache
             chain (~/.cache/huggingface/...) handles it.
        """
        # 1. existing on-disk path (absolute or relative to cwd)
        if os.path.exists(name) and os.path.isfile(os.path.join(name, "config.json")):
            return name

        # 2. project-local models/<name>/
        repo_root = cls._find_repo_root()
        if repo_root is not None:
            candidate = os.path.join(repo_root, "models", name)
            if os.path.isfile(os.path.join(candidate, "config.json")):
                return candidate

        # 3. fall through — let HF handle it
        return name

    def _ensure_loaded(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as e:
            raise RuntimeError(
                "NLIDetector requires `transformers` and `torch`. "
                "Install with: pip install hsm-cr[nli]"
            ) from e

        model_source = self._resolve_model_source(self.config.nli_model)
        self._tokenizer = AutoTokenizer.from_pretrained(model_source)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_source)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device).eval()

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        if new_memory.get("memory_type") != old_memory.get("memory_type"):
            return 0.0
        if new_memory.get("entity") != old_memory.get("entity"):
            return 0.0

        premise = old_memory.get("content", "")
        hypothesis = new_memory.get("content", "")
        if not premise or not hypothesis:
            return 0.0

        cache_key = (premise, hypothesis)
        cached = self._pair_cache.get(cache_key)
        if cached is not None:
            contradiction_prob = cached
        else:
            self._ensure_loaded()
            import torch

            inputs = self._tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                contradiction_prob = float(probs[self._CONTRADICTION_INDEX])
            self._pair_cache[cache_key] = contradiction_prob

        if contradiction_prob >= self.config.nli_contradiction_threshold:
            return contradiction_prob
        return 0.0


class LLMJudgeDetector(BaseConflictDetector):
    """Conflict detection via Claude as a judge.

    Asks the LLM whether two memories about the same slot can both be true
    of the user's CURRENT state. Disabled by default — set
    `config.llm_judge_enabled = True` and provide an API key (config or
    ANTHROPIC_API_KEY env var) before constructing.

    Network failures or malformed responses fail closed (return 0.0) rather
    than raising, so an unreliable judge degrades gracefully into "no
    conflict" rather than crashing the resolver.
    """

    JUDGE_PROMPT = """Determine whether two user statements about the same topic conflict in long-term memory.

Statement A (earlier): "{old_content}"
Statement B (later): "{new_content}"

Memory type: {memory_type}
Entity: {entity}

A "conflict" means A and B cannot both be true about the user's CURRENT state.
Examples:
- "I prefer Java" vs "I prefer Rust" (same slot, different value) -> conflict=true
- "I prefer Java" vs "I like Spring Boot" (related but compatible) -> conflict=false
- "I live in Auckland" vs "I moved to Sydney last month" -> conflict=true

Respond with JSON only, no markdown fences:
{{"conflict": true|false, "confidence": 0.0-1.0, "reason": "<brief>"}}"""

    # Provider → default OpenAI-compatible base URL (only used when
    # llm_judge_base_url is empty and provider is not "anthropic").
    _DEFAULT_BASE_URLS: Dict[str, str] = {
        "deepseek": "https://api.deepseek.com/v1",
        "groq": "https://api.groq.com/openai/v1",
    }

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()
        # Apply environment variable overrides (env vars > dataclass defaults).
        # This lets .env files control the provider/model/key without code changes.
        _FIELD_MAP = {
            "LLM_JUDGE_PROVIDER": "llm_judge_provider",
            "LLM_JUDGE_MODEL":    "llm_judge_model",
            "LLM_JUDGE_API_KEY":  "llm_judge_api_key",
            "LLM_JUDGE_BASE_URL": "llm_judge_base_url",
        }
        for env_key, attr in _FIELD_MAP.items():
            env_val = os.environ.get(env_key, "")
            if env_val:
                setattr(self.config, attr, env_val)
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client

        provider = self.config.llm_judge_provider.lower()
        api_key = self.config.llm_judge_api_key

        if not api_key:
            raise RuntimeError(
                "LLMJudgeDetector requires LLM_JUDGE_API_KEY. "
                "Set it in .env:  LLM_JUDGE_API_KEY=your-key"
            )

        if provider == "anthropic":
            try:
                import anthropic
            except ImportError:
                raise RuntimeError(
                    "LLMJudgeDetector(provider=anthropic) requires `anthropic`. "
                    "Install with: pip install hsm-cr[llm]"
                ) from None
            self._client = ("anthropic", anthropic.Anthropic(api_key=api_key))
        else:
            try:
                import openai
            except ImportError:
                raise RuntimeError(
                    "LLMJudgeDetector requires `openai` for non-Anthropic "
                    "providers. Install with: pip install openai"
                ) from None
            base_url = self.config.llm_judge_base_url or None
            if not base_url:
                base_url = self._DEFAULT_BASE_URLS.get(provider, None)
            self._client = ("openai", openai.OpenAI(api_key=api_key, base_url=base_url))

        return self._client

    @staticmethod
    def _strip_markdown_fence(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            # ```json\n...\n``` or ```\n...\n```
            parts = text.split("```")
            if len(parts) >= 2:
                inner = parts[1]
                if inner.startswith("json"):
                    inner = inner[4:]
                return inner.strip()
        return text

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        if new_memory.get("memory_type") != old_memory.get("memory_type"):
            return 0.0
        if new_memory.get("entity") != old_memory.get("entity"):
            return 0.0

        old_content = old_memory.get("content", "")
        new_content = new_memory.get("content", "")
        if not old_content or not new_content:
            return 0.0

        client_type, client = self._get_client()
        prompt = self.JUDGE_PROMPT.format(
            old_content=old_content,
            new_content=new_content,
            memory_type=new_memory.get("memory_type", ""),
            entity=new_memory.get("entity", ""),
        )
        model = self.config.llm_judge_model

        try:
            if client_type == "anthropic":
                response = client.messages.create(
                    model=model,
                    max_tokens=200,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.content[0].text
            else:
                # OpenAI-compatible (DeepSeek, OpenAI, Groq, vLLM, etc.)
                response = client.chat.completions.create(
                    model=model,
                    max_tokens=200,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = response.choices[0].message.content or ""
            text = self._strip_markdown_fence(text)
            data = json.loads(text)
        except Exception:
            # Network/parse failures fail closed: do not crash the resolver.
            return 0.0

        if data.get("conflict") is True:
            try:
                confidence = float(data.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            return max(0.0, min(1.0, confidence))
        return 0.0


class HybridRouterDetector(BaseConflictDetector):
    """Routed cascade: rule -> NLI -> LLM-Judge, with embedding as a
    near-duplicate negative pre-filter.

    Designed from the failure modes uncovered in the comparison study
    (PR2 of issue #13):

    - Rule has perfect precision but recall is bounded by `opposite_pairs`
      coverage. Use it first whenever it fires (fast, free, never wrong).
    - Embedding cosine similarity is a poor positive signal (1421 FPs in
      the study) but a *reliable negative one*: near-duplicate sentences
      cannot be conflicts. Use it as a pre-filter, never as a primary
      detector.
    - NLI's `contradiction` label is the right operator for the
      out-of-vocabulary opposition cases rule misses (FM-1).
    - LLM-Judge handles the residuals NLI struggles with (slot-level
      distinctions, bilingual content, indirect pivots). Optional and
      opt-in to keep API cost predictable.

    Tier dependencies degrade gracefully:
      - Missing torch/transformers -> tier-2 (NLI) is skipped silently.
      - `hybrid_use_llm` False or LLM not enabled -> tier-3 skipped.
      - In the worst case (only rule available) the router still works,
        with embedding still acting as a near-duplicate filter when
        sentence-transformers is installed.
    """

    def __init__(self, config: Optional[ConflictConfig] = None):
        self.config = config or ConflictConfig()

        # Tier 1 is always available.
        self._rule = RuleBasedDetector(self.config)

        # Embedding is used only as a near-duplicate filter. Lazy-loaded
        # the same way as EmbeddingDetector. If sentence-transformers is
        # not installed, the filter silently becomes a no-op.
        self._embedding: Optional[EmbeddingDetector] = None

        # Tier 2 / 3 are optional. We construct the wrapper objects up
        # front (cheap) but defer model/client loading to first use.
        self._nli: Optional[NLIDetector] = None
        if self.config.hybrid_use_nli:
            self._nli = NLIDetector(self.config)

        self._llm: Optional[LLMJudgeDetector] = None
        if self.config.hybrid_use_llm and self.config.llm_judge_enabled:
            self._llm = LLMJudgeDetector(self.config)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_embedding(self) -> Optional[EmbeddingDetector]:
        """Build the embedding detector lazily, returning None if the
        dependency is missing so callers can skip the near-duplicate
        check rather than crashing.
        """
        if self._embedding is not None:
            return self._embedding
        try:
            self._embedding = EmbeddingDetector(self.config)
            # Touch the model now so an ImportError surfaces here, not
            # halfway through the first comparison call.
            self._embedding._get_model()
        except Exception:
            self._embedding = None
        return self._embedding

    def _is_near_duplicate(self, new_memory: Dict, old_memory: Dict) -> bool:
        """Return True if cosine similarity is at or above the
        near-duplicate threshold. False on any error (graceful skip).
        """
        embedding = self._get_embedding()
        if embedding is None:
            return False
        try:
            new_vec = embedding._encode(new_memory.get("content", ""))
            old_vec = embedding._encode(old_memory.get("content", ""))
            similarity = embedding._cosine_similarity(new_vec, old_vec)
        except Exception:
            return False
        return similarity >= self.config.near_duplicate_threshold

    def _try_nli(self, new_memory: Dict, old_memory: Dict) -> float:
        if self._nli is None:
            return 0.0
        try:
            return float(self._nli.is_conflict(new_memory, old_memory))
        except Exception:
            # Catch broadly: model load can fail with RuntimeError (deps),
            # OSError (download), SSL/timeout errors, etc. Disable the
            # tier permanently for this detector instance so we don't
            # keep retrying on every pair.
            self._nli = None
            return 0.0

    def warmup(self) -> Dict[str, bool]:
        """Eagerly initialize tier-2/3 detectors to surface failures up
        front rather than mid-pair-loop.

        Useful for batch jobs (the comparison runner, e.g.) where a
        broken NLI install or a failed model download would otherwise
        block the first comparison call indefinitely. Returns a dict
        showing which tiers ended up available.
        """
        if self._nli is not None:
            try:
                self._nli._ensure_loaded()
            except Exception:
                self._nli = None
        if self._llm is not None:
            try:
                self._llm._get_client()
            except Exception:
                self._llm = None
        # Also eagerly probe the embedding (used by the near-duplicate
        # filter) so the first real pair doesn't pay a cold-start cost.
        self._get_embedding()
        return {
            "rule": True,  # always available
            "embedding": self._embedding is not None,
            "nli": self._nli is not None,
            "llm": self._llm is not None,
        }

    def _try_llm(self, new_memory: Dict, old_memory: Dict) -> float:
        if self._llm is None:
            return 0.0
        try:
            return float(self._llm.is_conflict(new_memory, old_memory))
        except Exception:
            self._llm = None
            return 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_conflict(self, new_memory: Dict, old_memory: Dict) -> float:
        # Pre-check: only consider pairs of the same memory_type/entity.
        # This matches every other detector in the file and avoids paying
        # tier-2/3 latency for unrelated memories.
        if new_memory.get("memory_type") != old_memory.get("memory_type"):
            return 0.0
        if new_memory.get("entity") != old_memory.get("entity"):
            return 0.0

        # Negative pre-filter: near-duplicate sentences cannot conflict.
        if self._is_near_duplicate(new_memory, old_memory):
            return 0.0

        # Tier 1: rule. If it fires, trust it.
        rule_score = self._rule.is_conflict(new_memory, old_memory)
        if rule_score > 0.5:
            return rule_score

        # Tier 2: NLI. Skipped silently if the dep is missing or
        # `hybrid_use_nli` is False (in which case _nli is None).
        nli_score = self._try_nli(new_memory, old_memory)
        if nli_score > 0.5:
            return nli_score

        # Tier 3: LLM-Judge. Skipped unless explicitly opted in.
        llm_score = self._try_llm(new_memory, old_memory)
        if llm_score > 0.5:
            return llm_score

        return 0.0


class ConflictResolver:
    """Detects and resolves conflicts between new and existing memories."""

    def __init__(
        self,
        config: Optional[ConflictConfig] = None,
        use_embedding: bool = False,
        scorer: Optional[TemporalScorer] = None,
        scorer_config: Optional[ScorerConfig] = None,
        detector_type: Optional[str] = None,
    ):
        self.config = config or ConflictConfig()

        # Resolve detector_type. Explicit param wins; otherwise honor
        # the legacy use_embedding flag; otherwise fall back to config.
        if detector_type is None:
            if use_embedding:
                detector_type = "hybrid"  # historical behavior of use_embedding
            else:
                detector_type = self.config.detector_type

        self.detector_type = detector_type
        self.detector = self._build_detector(detector_type)
        self.scorer = scorer or TemporalScorer(scorer_config)

    def _build_detector(self, detector_type: str) -> BaseConflictDetector:
        if detector_type == "rule":
            return RuleBasedDetector(self.config)
        if detector_type == "embedding":
            return EmbeddingDetector(self.config)
        if detector_type == "hybrid":
            return HybridDetector(self.config)
        if detector_type == "nli":
            return NLIDetector(self.config)
        if detector_type == "llm_judge":
            if not self.config.llm_judge_enabled:
                raise RuntimeError(
                    "llm_judge detector requested but config.llm_judge_enabled=False. "
                    "Set llm_judge_enabled=True and provide an API key (config or "
                    "ANTHROPIC_API_KEY env var) before constructing the resolver."
                )
            return LLMJudgeDetector(self.config)
        if detector_type == "hybrid_router" or detector_type == "hybrid_router_llm":
            return HybridRouterDetector(self.config)
        raise ValueError(
            f"Unknown detector_type: {detector_type!r}. "
            f"Expected one of: rule, embedding, hybrid, nli, llm_judge, hybrid_router."
        )

    def _score(self, memory: Dict) -> float:
        """Full S(m) = αI + βC + γR + δF used for conflict arbitration.

        This is the same scoring function as TemporalScorer.score, so the
        resolver's three-way decision matches the formal definition in the
        paper rather than the simpler I·C heuristic.
        """
        return self.scorer.score(memory)

    def resolve(self, new_memory: Dict, old_memories: List[Dict]) -> Dict:
        conflicts = []

        for old in old_memories:
            if old.get("status") != "active":
                continue
            score = self.detector.is_conflict(new_memory, old)
            if score > 0.5:
                conflicts.append({"memory": old, "conflict_score": score})

        if not conflicts:
            return {
                "action": "coexist",
                "conflicted_memories": [],
                "reason": "No semantic conflict detected.",
            }

        # Sort by conflict score descending
        conflicts.sort(key=lambda x: x["conflict_score"], reverse=True)
        conflicted_memories = [c["memory"] for c in conflicts]

        new_score = self._score(new_memory)
        old_score = max(self._score(m) for m in conflicted_memories)

        threshold = self.config.score_threshold

        if new_score > old_score + threshold:
            return {
                "action": "replace",
                "conflicted_memories": conflicted_memories,
                "reason": f"New memory score ({new_score:.3f}) exceeds old ({old_score:.3f}). Replacing.",
            }
        elif abs(new_score - old_score) <= threshold:
            return {
                "action": "downgrade",
                "conflicted_memories": conflicted_memories,
                "reason": "Scores are close. Old memory downgraded to historical, new memory active.",
            }
        else:
            return {
                "action": "ignore",
                "conflicted_memories": conflicted_memories,
                "reason": f"Old memory score ({old_score:.3f}) is stronger. Keeping old.",
            }