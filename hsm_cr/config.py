from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ScorerConfig:
    alpha: float = 0.35
    beta: float = 0.30
    gamma: float = 0.25
    delta: float = 0.10
    decay_lambda: float = 0.05
    forgetting_threshold: float = 0.2


@dataclass
class ConflictConfig:
    score_threshold: float = 0.1
    embedding_contradiction_threshold: float = 0.5
    opposite_pairs: List[Tuple[str, str]] = field(default_factory=lambda: [
        ("java", "rust"),
        ("python", "golang"),
        ("react", "vue"),
        ("phd", "startup"),
        ("phd", "start a company"),
        ("apply for phd", "start a company"),
        ("apply for a phd", "start a company"),
        ("留学", "创业"),
        ("博士", "创业"),
        ("auckland", "sydney"),
        ("typescript", "java"),
        ("vue", "react"),
        ("vue.js", "react"),
        ("postgresql", "mongodb"),
        ("rest", "graphql"),
        ("kubernetes", "serverless"),
    ])

    # Detector selection: "rule" | "embedding" | "hybrid" | "nli" | "llm_judge"
    detector_type: str = "rule"

    # NLI detector (roberta-large-mnli) - contradiction probability cutoff
    nli_contradiction_threshold: float = 0.5
    nli_model: str = "roberta-large-mnli"

    # LLM-Judge detector — disabled by default; configure via .env or env vars.
    # Provider: "deepseek" | "openai" | "anthropic" | "groq" | "custom"
    #   - "anthropic" uses native Anthropic SDK; all others use OpenAI-compatible API.
    #   - For "custom", set llm_judge_base_url to your OpenAI-compatible endpoint.
    llm_judge_enabled: bool = False
    llm_judge_provider: str = "deepseek"
    llm_judge_model: str = "deepseek-chat"
    llm_judge_api_key: str = ""   # falls back to LLM_JUDGE_API_KEY env var
    llm_judge_base_url: str = ""  # auto-detected for known providers; required for "custom"

    # HybridRouterDetector tunables. The router is a routed cascade
    # (rule -> NLI -> LLM-Judge) with an embedding-based near-duplicate
    # pre-filter. See HybridRouterDetector for the full algorithm.
    hybrid_use_nli: bool = True   # tier-2 NLI fallback (skipped if deps missing)
    hybrid_use_llm: bool = False  # tier-3 LLM fallback; also requires llm_judge_enabled
    # If two memories have cosine similarity >= this, treat them as a
    # paraphrase and short-circuit to "no conflict" before any positive
    # detector fires. PR2 showed embedding is unreliable as a positive
    # signal but stable as a negative one.
    near_duplicate_threshold: float = 0.95


@dataclass
class ExtractorConfig:
    use_llm: bool = False
    # Provider-agnostic LLM config (mirrors ConflictConfig.llm_judge_*)
    # - "anthropic" uses native Anthropic SDK; all others use OpenAI-compatible API.
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-chat"
    llm_api_key: str = ""       # falls back to LLM_JUDGE_API_KEY env var
    llm_base_url: str = ""      # auto-detected for known providers
    confidence_threshold: float = 0.6


@dataclass
class MemoryStoreConfig:
    path: str = "memory_store.json"
    top_k_default: int = 5


@dataclass
class HSMConfig:
    scorer: ScorerConfig = field(default_factory=ScorerConfig)
    conflict: ConflictConfig = field(default_factory=ConflictConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    memory_store: MemoryStoreConfig = field(default_factory=MemoryStoreConfig)
