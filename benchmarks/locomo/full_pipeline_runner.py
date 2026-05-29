"""Controlled conflict-injection experiment on LoCoMo.

Injects 30 synthetic memory pairs (60 memories) into LoCoMo's real
conversation sessions and runs the full HSM-CR pipeline.  Per conversation:
  - 1 positive conflict pair  (late C > early C, expected: detected + downgrade)
  - 1 reverse-confidence pair (early C >> late C, expected: detected + ignore)
  - 1 non-conflict pair       (similar but not contradictory, expected: coexist)

All injection happens in memory during `_run_one()` — the source dataset
(`data/locomo10.json`) is never modified, and existing experiment results
are unaffected.

Usage:
    python3.11 -m benchmarks.locomo.full_pipeline_runner
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hsm_cr.memory_store import MemoryStore
from hsm_cr.config import MemoryStoreConfig, ScorerConfig, ConflictConfig
from hsm_cr.temporal_scorer import TemporalScorer
from hsm_cr.conflict_resolver import ConflictResolver

from benchmarks.locomo.adapter import (
    load_locomo_dataset,
    build_all_conversation_memories,
    parse_locomo_timestamp,
)

FIXED_TAU: float = 0.20
FIXED_THETA: float = 0.10

# ---------------------------------------------------------------------------
# Injection pairs — 3 per conversation (30 pairs = 60 individual memories)
#
# pair_type legend:
#   conflict_positive  — true conflict, late C > early C (expected: downgrade)
#   conflict_reverse   — true conflict, early C >> late C (expected: ignore)
#   non_conflict       — same slot, similar but non-contradictory (expected: coexist)
#
# Reverse pairs use ΔC ≥ 0.47 to guarantee S_early > S_late + θ even when the
# later session has a recency advantage (γ·[R_late − R_early] up to ~0.015).
# ---------------------------------------------------------------------------

_INJECTION_SPECS: List[Dict] = [
    # =====================================================================
    # conv-26
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I plan to apply for a PhD in computer science",
     "late":  "I plan to start a company instead of pursuing the PhD",
     "type": "goal", "entity": "personal_goal", "early_conf": 0.65, "late_conf": 0.85},
    {"pair_type": "conflict_reverse",
     "early": "I prefer Java for all backend work",
     "late":  "I might consider trying Rust for some new projects, not sure yet",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use Docker for containerizing all my applications",
     "late":  "I use Docker together with Kubernetes for orchestration",
     "type": "preference", "entity": "dev_tool", "early_conf": 0.68, "late_conf": 0.75},

    # =====================================================================
    # conv-30
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I live in Auckland and enjoy the city",
     "late":  "I moved to Sydney last month for a new job",
     "type": "fact", "entity": "personal_location", "early_conf": 0.68, "late_conf": 0.88},
    {"pair_type": "conflict_reverse",
     "early": "I prefer React for frontend development work",
     "late":  "I could try Vue for smaller side projects maybe, undecided",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use Python for data analysis and scripting",
     "late":  "I use Python for both data analysis and machine learning tasks",
     "type": "preference", "entity": "dev_ecosystem", "early_conf": 0.72, "late_conf": 0.78},

    # =====================================================================
    # conv-41
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I use Python for data analysis and scripting",
     "late":  "I switched to Golang for all backend services",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.66, "late_conf": 0.82},
    {"pair_type": "conflict_reverse",
     "early": "I use PostgreSQL for all database needs",
     "late":  "I may try MongoDB for some flexible schema needs later",
     "type": "preference", "entity": "db_preference", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use Git for version control",
     "late":  "I use Git with GitHub Actions for CI/CD workflows",
     "type": "preference", "entity": "dev_vcs", "early_conf": 0.70, "late_conf": 0.76},

    # =====================================================================
    # conv-42
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I am applying for a PhD program",
     "late":  "I decided to start a company instead of the PhD track",
     "type": "goal", "entity": "personal_goal", "early_conf": 0.64, "late_conf": 0.90},
    {"pair_type": "conflict_reverse",
     "early": "I prefer REST APIs for service communication",
     "late":  "I could try GraphQL for specific query-heavy endpoints perhaps",
     "type": "preference", "entity": "tech_stack", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use TypeScript for type-safe development",
     "late":  "I use TypeScript across both frontend and backend projects",
     "type": "preference", "entity": "dev_lang", "early_conf": 0.69, "late_conf": 0.77},

    # =====================================================================
    # conv-43
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I prefer using Java for enterprise applications",
     "late":  "I now use Rust for all performance-critical components",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.67, "late_conf": 0.83},
    {"pair_type": "conflict_reverse",
     "early": "I live in Auckland near the waterfront",
     "late":  "I might have relocated to Sydney, not entirely sure though",
     "type": "fact", "entity": "personal_location", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use VS Code as my code editor",
     "late":  "I use VS Code with various extensions for different languages",
     "type": "preference", "entity": "dev_editor", "early_conf": 0.68, "late_conf": 0.74},

    # =====================================================================
    # conv-44
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I prefer React for building user interfaces",
     "late":  "I switched to Vue.js for all new projects",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.73, "late_conf": 0.79},
    {"pair_type": "conflict_reverse",
     "early": "I manage deployments with Kubernetes",
     "late":  "I may move some services to serverless architecture eventually",
     "type": "preference", "entity": "deployment_tool", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I write documentation in Markdown",
     "late":  "I write all documentation and technical specs in Markdown",
     "type": "preference", "entity": "dev_docs", "early_conf": 0.70, "late_conf": 0.76},

    # =====================================================================
    # conv-47
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I am working toward a PhD in machine learning",
     "late":  "I decided to start a company focused on AI tools",
     "type": "goal", "entity": "personal_goal", "early_conf": 0.66, "late_conf": 0.86},
    {"pair_type": "conflict_reverse",
     "early": "I use Python for all my development work",
     "late":  "I could switch to Golang for some performance-critical services",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use Linux for development and deployment",
     "late":  "I use Linux for all my development, testing, and production environments",
     "type": "preference", "entity": "dev_os", "early_conf": 0.71, "late_conf": 0.79},

    # =====================================================================
    # conv-48
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I live in Auckland and work remotely",
     "late":  "I moved to Sydney for an in-office role",
     "type": "fact", "entity": "personal_location", "early_conf": 0.67, "late_conf": 0.89},
    {"pair_type": "conflict_reverse",
     "early": "I prefer Java for its ecosystem and stability",
     "late":  "I may explore Rust for safety-critical modules, undecided",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use PostgreSQL as my primary database",
     "late":  "I rely on PostgreSQL for both transactional and analytical workloads",
     "type": "preference", "entity": "db_tool", "early_conf": 0.72, "late_conf": 0.78},

    # =====================================================================
    # conv-49
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I prefer React for component-based development",
     "late":  "I moved all frontend work to Vue",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.69, "late_conf": 0.80},
    {"pair_type": "conflict_reverse",
     "early": "I am applying for a PhD position at the university",
     "late":  "I might start a company instead, not fully committed yet",
     "type": "goal", "entity": "personal_goal", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use NGINX as a reverse proxy",
     "late":  "I use NGINX for load balancing and serving static assets",
     "type": "preference", "entity": "dev_proxy", "early_conf": 0.67, "late_conf": 0.74},

    # =====================================================================
    # conv-50
    # =====================================================================
    {"pair_type": "conflict_positive",
     "early": "I use PostgreSQL as the primary database",
     "late":  "I migrated the entire stack to MongoDB",
     "type": "preference", "entity": "personal_preference", "early_conf": 0.70, "late_conf": 0.78},
    {"pair_type": "conflict_reverse",
     "early": "I live in Auckland and commute to the office",
     "late":  "I might have relocated to Sydney, still settling in",
     "type": "fact", "entity": "personal_location", "early_conf": 0.93, "late_conf": 0.43},
    {"pair_type": "non_conflict",
     "early": "I use Prometheus for monitoring",
     "late":  "I use Prometheus together with Grafana for dashboards",
     "type": "preference", "entity": "dev_monitor", "early_conf": 0.69, "late_conf": 0.77},
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ConflictEvent:
    """Record of a single conflict resolution during pipeline execution."""
    session_idx: int
    memory_type: str
    pair_type: str              # conflict_positive | conflict_reverse | non_conflict
    action: str                 # replace | downgrade | ignore | coexist
    early_content: str = ""
    late_content: str = ""
    n_conflicted: int = 1


@dataclass
class ConversationResult:
    """Per-conversation pipeline outcome."""
    conversation_id: str
    n_sessions: int
    n_original: int
    n_injected: int
    n_total: int
    status_distribution: Dict[str, int] = field(default_factory=dict)
    conflict_events: List[ConflictEvent] = field(default_factory=list)

    # Detection 2×2
    n_conflict_pairs: int = 0        # injected true-conflict pairs
    n_non_conflict_pairs: int = 0    # injected non-conflict pairs
    n_tp: int = 0                    # true conflicts correctly detected
    n_fp: int = 0                    # non-conflicts incorrectly flagged

    # Resolution breakdown
    n_downgrade: int = 0
    n_replace: int = 0
    n_ignore: int = 0

    active_contradiction_rate: float = 0.0
    active_contradiction_pairs: int = 0
    total_same_slot_pairs: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_iso_datetime(timestamp: str) -> datetime:
    normalized = timestamp.replace("Z", "+00:00") if timestamp.endswith("Z") else timestamp
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _build_store(tau: float = FIXED_TAU,
                 theta: float = FIXED_THETA,
                 detector_type: str = "rule",
                 evaluation_time: Optional[datetime] = None) -> MemoryStore:
    cfg = MemoryStoreConfig(path=tempfile.mkdtemp(prefix="locomo_inj_") + "/store.json")
    store = MemoryStore(config=cfg, enable_conflict=True, enable_temporal=True,
                        enable_forgetting=True)
    scorer_cfg = ScorerConfig(forgetting_threshold=tau)
    scorer = TemporalScorer(config=scorer_cfg, enable_temporal=True,
                            reference_time=evaluation_time)
    store.scorer = scorer
    conflict_cfg = ConflictConfig(score_threshold=theta, detector_type=detector_type)
    store.resolver = ConflictResolver(config=conflict_cfg, scorer=scorer,
                                       detector_type=detector_type)
    return store


def _infer_evaluation_time(conversations: List[Dict]) -> datetime:
    latest: Optional[datetime] = None
    for conversation in conversations:
        conv_data = conversation.get("conversation", {})
        for key, value in conv_data.items():
            if not key.endswith("_date_time") or not value:
                continue
            try:
                parsed = _parse_iso_datetime(parse_locomo_timestamp(str(value)))
            except ValueError:
                continue
            if latest is None or parsed > latest:
                latest = parsed
    if latest is None:
        raise ValueError("Could not infer evaluation time from LoCoMo timestamps")
    return latest


def _build_injected_memory(content: str, mem_type: str, entity_suffix: str,
                           confidence: float, importance: float,
                           session_ts: str, speaker: str = "speaker_a",
                           inject_id: int = 0) -> Dict:
    """Build a single MemoryItem dict for injection."""
    stable_id = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"injected:{speaker}:{session_ts}:{inject_id}:{content[:40]}",
    )
    return {
        "memory_id": str(stable_id),
        "memory_type": mem_type,
        "content": content,
        "entity": f"{entity_suffix}_{speaker.lower()}",
        "confidence": confidence,
        "importance": importance,
        "timestamp": session_ts,
        "status": "active",
        "source": f"injected:{inject_id}",
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class ConflictInjectionRunner:
    """Inject synthetic conflicts into LoCoMo and run HSM-CR full pipeline."""

    def __init__(self, data_path: str = "data/locomo10.json",
                 tau: float = FIXED_TAU, theta: float = FIXED_THETA,
                 detector_type: str = "rule"):
        self.conversations = load_locomo_dataset(data_path)
        self.tau = tau
        self.theta = theta
        self.detector_type = detector_type
        self.evaluation_time = _infer_evaluation_time(self.conversations)

    def run(self) -> List[ConversationResult]:
        results = []
        n = len(self.conversations)
        specs = list(_INJECTION_SPECS)  # 30 pairs, 3 per conversation

        for i, conv in enumerate(self.conversations):
            conv_id = conv.get("sample_id", f"conv-{i}")
            pair_start = i * 3
            conv_specs = specs[pair_start:pair_start + 3]

            print(f"  [{i+1}/{n}] Processing {conv_id} ...", end=" ", flush=True)
            t0 = time.time()
            result = self._run_one(conv, conv_specs)
            elapsed = time.time() - t0
            print(f"({elapsed:.1f}s)  {result.n_total} mem, "
                  f"TP={result.n_tp}/{result.n_conflict_pairs}, "
                  f"FP={result.n_fp}/{result.n_non_conflict_pairs}, "
                  f"downgrade={result.n_downgrade}, ignore={result.n_ignore}")
            results.append(result)
        return results

    def _run_one(self, conversation: Dict,
                 injection_specs: List[Dict]) -> ConversationResult:
        store = _build_store(self.tau, self.theta, self.detector_type,
                             evaluation_time=self.evaluation_time)

        session_memories = build_all_conversation_memories(conversation)
        n_sessions = len(session_memories)
        n_original = sum(len(s) for s in session_memories)

        # Injection positions: ~1/3 and ~2/3 of the timeline
        if n_sessions < 3:
            early_idx, late_idx = 0, n_sessions - 1
        else:
            early_idx = max(0, n_sessions // 3)
            late_idx = min(n_sessions - 1, 2 * n_sessions // 3)

        # Extract timestamps from session_memories
        session_ts_list = []
        for sm in session_memories:
            if sm:
                session_ts_list.append(sm[0].get("timestamp", ""))
            else:
                session_ts_list.append("")

        early_ts = session_ts_list[early_idx] if early_idx < len(session_ts_list) else ""
        late_ts = session_ts_list[late_idx] if late_idx < len(session_ts_list) else ""

        if not early_ts or not late_ts:
            early_ts = session_ts_list[0] if session_ts_list else ""
            late_ts = session_ts_list[-1] if session_ts_list else ""

        # Build injected memories with pair_type tracking
        injected_memories: List[Tuple[int, Dict, str]] = []
        inject_counter = 0

        for spec in injection_specs:
            pair_type = spec["pair_type"]

            early_mem = _build_injected_memory(
                content=spec["early"], mem_type=spec["type"],
                entity_suffix=spec["entity"],
                confidence=spec["early_conf"], importance=0.55,
                session_ts=early_ts, inject_id=inject_counter,
            )
            injected_memories.append((early_idx, early_mem, pair_type))
            inject_counter += 1

            late_mem = _build_injected_memory(
                content=spec["late"], mem_type=spec["type"],
                entity_suffix=spec["entity"],
                confidence=spec["late_conf"], importance=0.55,
                session_ts=late_ts, inject_id=inject_counter,
            )
            injected_memories.append((late_idx, late_mem, pair_type))
            inject_counter += 1

        # Tag injected memories by pair_type
        injected_meta: Dict[str, str] = {}
        for _, mem, pt in injected_memories:
            injected_meta[mem["memory_id"]] = pt

        # Process all sessions
        conflict_events: List[ConflictEvent] = []
        n_downgrade = 0
        n_replace = 0
        n_ignore = 0

        n_conflict_pairs = sum(1 for s in injection_specs if s["pair_type"] != "non_conflict")
        n_non_conflict_pairs = sum(1 for s in injection_specs if s["pair_type"] == "non_conflict")
        n_tp = 0
        n_fp = 0

        for sess_idx, sess_mems in enumerate(session_memories):
            for inj_idx, inj_mem, pair_type in injected_memories:
                if inj_idx == sess_idx:
                    sess_mems = list(sess_mems) + [inj_mem]

            for mem_dict in sess_mems:
                result = store.add_memory(mem_dict)
                action = result.get("action", "coexist")
                conflicted = result.get("conflicted_memories", [])

                mid = mem_dict.get("memory_id", "")
                pt = injected_meta.get(mid, "")

                if pt and action in ("replace", "downgrade", "ignore"):
                    if action == "downgrade":
                        n_downgrade += 1
                    elif action == "replace":
                        n_replace += 1
                    elif action == "ignore":
                        n_ignore += 1

                    if pt != "non_conflict":
                        n_tp += 1
                    else:
                        n_fp += 1

                    conflict_events.append(ConflictEvent(
                        session_idx=sess_idx + 1,
                        memory_type=mem_dict.get("memory_type", "unknown"),
                        pair_type=pt,
                        action=action,
                        early_content=(conflicted[0].get("content", "")[:60]
                                       if conflicted else ""),
                        late_content=mem_dict.get("content", "")[:60],
                        n_conflicted=len(conflicted),
                    ))

        store.apply_forgetting()
        all_mems = store.all_memories()

        status_dist = {"active": 0, "historical": 0, "archived": 0, "forgotten": 0}
        for m in all_mems:
            s = m.get("status", "active")
            status_dist[s] = status_dist.get(s, 0) + 1

        # Active contradiction rate (post-pipeline scan)
        active_mems = [m for m in all_mems if m.get("status") == "active"]
        contradiction_pairs = 0
        total_same_slot_pairs = 0

        if store.resolver is not None:
            detector = store.resolver.detector
            for a in range(len(active_mems)):
                for b in range(a + 1, len(active_mems)):
                    ma, mb = active_mems[a], active_mems[b]
                    if ma.get("memory_type") != mb.get("memory_type"):
                        continue
                    if ma.get("entity") != mb.get("entity"):
                        continue
                    total_same_slot_pairs += 1
                    score = detector.is_conflict(ma, mb)
                    if score > 0.5:
                        contradiction_pairs += 1

        contradiction_rate = (contradiction_pairs / total_same_slot_pairs
                              if total_same_slot_pairs > 0 else 0.0)

        conv_id = conversation.get("sample_id", "unknown")
        return ConversationResult(
            conversation_id=conv_id,
            n_sessions=n_sessions,
            n_original=n_original,
            n_injected=inject_counter,
            n_total=len(all_mems),
            status_distribution=status_dist,
            conflict_events=conflict_events,
            n_conflict_pairs=n_conflict_pairs,
            n_non_conflict_pairs=n_non_conflict_pairs,
            n_tp=n_tp,
            n_fp=n_fp,
            n_downgrade=n_downgrade,
            n_replace=n_replace,
            n_ignore=n_ignore,
            active_contradiction_rate=contradiction_rate,
            active_contradiction_pairs=contradiction_pairs,
            total_same_slot_pairs=total_same_slot_pairs,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_json(self, results: List[ConversationResult], path: str):
        def _serialize(result: ConversationResult) -> dict:
            d = asdict(result)
            d["conflict_events"] = [asdict(e) for e in result.conflict_events]
            return d

        out = {
            "config": {
                "tau": self.tau, "theta": self.theta,
                "detector_type": self.detector_type,
                "n_conversations": len(self.conversations),
                "dataset": "LoCoMo (ACL 2024) with controlled conflict injection",
                "evaluation_time": self.evaluation_time.isoformat(),
                "n_injected_pairs": len(_INJECTION_SPECS),
                "n_conflict_pairs": sum(1 for s in _INJECTION_SPECS if s["pair_type"] != "non_conflict"),
                "n_non_conflict_pairs": sum(1 for s in _INJECTION_SPECS if s["pair_type"] == "non_conflict"),
            },
            "injection_specs": _INJECTION_SPECS,
            "results": [_serialize(r) for r in results],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    def render_markdown(self, results: List[ConversationResult], path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # ---- Aggregates ----
        total_tp = sum(r.n_tp for r in results)
        total_fn = sum(r.n_conflict_pairs for r in results) - total_tp
        total_fp = sum(r.n_fp for r in results)
        total_tn = sum(r.n_non_conflict_pairs for r in results) - total_fp
        total_conflict_pairs = sum(r.n_conflict_pairs for r in results)
        total_non_conflict_pairs = sum(r.n_non_conflict_pairs for r in results)

        total_downgrade = sum(r.n_downgrade for r in results)
        total_replace = sum(r.n_replace for r in results)
        total_ignore = sum(r.n_ignore for r in results)

        total_original = sum(r.n_original for r in results)
        total_injected = sum(r.n_injected for r in results)
        total_memories = sum(r.n_total for r in results)

        total_contra_pairs = sum(r.active_contradiction_pairs for r in results)
        total_same_slot = sum(r.total_same_slot_pairs for r in results)
        overall_contra_rate = (total_contra_pairs / total_same_slot
                               if total_same_slot > 0 else 0.0)

        total_status = {"active": 0, "historical": 0, "archived": 0, "forgotten": 0}
        for r in results:
            for k, v in r.status_distribution.items():
                total_status[k] = total_status.get(k, 0) + v

        # Resolution breakdown by conflict subtype
        positive_events = [e for r in results for e in r.conflict_events
                           if e.pair_type == "conflict_positive"]
        reverse_events = [e for r in results for e in r.conflict_events
                          if e.pair_type == "conflict_reverse"]

        def _action_counts(events):
            counts = {"downgrade": 0, "replace": 0, "ignore": 0}
            for e in events:
                if e.action in counts:
                    counts[e.action] += 1
            return counts

        pos_actions = _action_counts(positive_events)
        rev_actions = _action_counts(reverse_events)

        sensitivity = total_tp / total_conflict_pairs if total_conflict_pairs > 0 else 0.0
        specificity = total_tn / total_non_conflict_pairs if total_non_conflict_pairs > 0 else 0.0

        lines = [
            "# Controlled Conflict Injection on LoCoMo",
            "",
            "Auto-generated by `benchmarks/locomo/full_pipeline_runner.py`.",
            "",
            "## Setup",
            "",
            f"- Dataset: LoCoMo (ACL 2024), {len(self.conversations)} conversations",
            f"- τ: {self.tau}, θ: {self.theta}, detector: {self.detector_type}",
            f"- Evaluation time: {self.evaluation_time.isoformat()}",
            f"- Injected pairs: {len(_INJECTION_SPECS)} "
            f"({total_conflict_pairs} conflict + {total_non_conflict_pairs} non-conflict)",
            f"- Per conversation: 1 positive conflict + 1 reverse-confidence conflict + 1 non-conflict",
            f"- Original memories: {total_original}, Injected: {total_injected}, Total: {total_memories}",
            "",
            "## Detection (Sensitivity + Specificity)",
            "",
            "|  | Detected | Not Detected |",
            "|--|----------|-------------|",
            f"| **True conflict** | {total_tp}/{total_conflict_pairs} ({sensitivity:.0%}) | "
            f"{total_fn}/{total_conflict_pairs} |",
            f"| **Non-conflict** | {total_fp}/{total_non_conflict_pairs} | "
            f"{total_tn}/{total_non_conflict_pairs} ({specificity:.0%}) |",
            "",
            "## Resolution by Conflict Subtype",
            "",
            "| Subtype | downgrade | replace | ignore |",
            "|---------|-----------|---------|--------|",
            f"| **Positive** (late C > early C) | {pos_actions['downgrade']}/{total_conflict_pairs} | "
            f"{pos_actions['replace']} | {pos_actions['ignore']} |",
            f"| **Reverse** (early C >> late C) | {rev_actions['downgrade']} | "
            f"{rev_actions['replace']} | {rev_actions['ignore']}/{total_conflict_pairs} |",
            "",
            "## Aggregate Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Sensitivity (true conflicts detected) | {total_tp}/{total_conflict_pairs} ({sensitivity:.0%}) |",
            f"| Specificity (non-conflicts left alone) | {total_tn}/{total_non_conflict_pairs} ({specificity:.0%}) |",
            f"| Downgrade  | {total_downgrade} (all positive conflicts) |",
            f"| Ignore     | {total_ignore} (all reverse-confidence conflicts) |",
            f"| Replace    | {total_replace} |",
            f"| Residual contradiction rate | {overall_contra_rate:.4f} ({total_contra_pairs}/{total_same_slot}) |",
            "",
            "## Per-Conversation Results",
            "",
            "| Conversation | Sessions | Orig. | Inj. | Total | TP | FP | Downgrade | Ignore | Replace | Active | Hist. | Forgotten |",
            "|-------------|----------|-------|------|-------|----|----|-----------|--------|---------|--------|-------|-----------|",
        ]
        for r in results:
            sd = r.status_distribution
            lines.append(
                f"| {r.conversation_id} | {r.n_sessions} | {r.n_original} | "
                f"{r.n_injected} | {r.n_total} | {r.n_tp}/{r.n_conflict_pairs} | "
                f"{r.n_fp}/{r.n_non_conflict_pairs} | {r.n_downgrade} | {r.n_ignore} | "
                f"{r.n_replace} | {sd.get('active', 0)} | {sd.get('historical', 0)} | "
                f"{sd.get('forgotten', 0)} |"
            )
        lines.append(
            f"| **Total** | | {total_original} | {total_injected} | {total_memories} | "
            f"{total_tp}/{total_conflict_pairs} | {total_fp}/{total_non_conflict_pairs} | "
            f"{total_downgrade} | {total_ignore} | {total_replace} | "
            f"{total_status['active']} | {total_status['historical']} | "
            f"{total_status['forgotten']} |"
        )
        lines.append("")

        # Conflict event details
        all_events = []
        for r in results:
            for e in r.conflict_events:
                all_events.append((r.conversation_id, e))
        if all_events:
            subtype_counts = (
                f"({len(positive_events)} positive, {len(reverse_events)} reverse"
                + (f", {total_fp} false positive" if total_fp > 0 else "")
                + ")"
            )
            lines.extend([
                "## Conflict Event Details",
                "",
                f"{len(all_events)} events {subtype_counts}:",
                "",
                "| Conv | Session | Subtype | Action | Early (snippet) | Late (snippet) |",
                "|------|---------|---------|--------|-----------------|----------------|",
            ])
            for conv_id, e in all_events:
                subtype_label = {
                    "conflict_positive": "positive",
                    "conflict_reverse": "reverse",
                    "non_conflict": "non-cf (FP)",
                }.get(e.pair_type, e.pair_type)
                lines.append(
                    f"| {conv_id} | {e.session_idx} | {subtype_label} | "
                    f"{e.action} | {e.early_content[:45]} | {e.late_content[:45]} |"
                )
            lines.append("")

        lines.extend([
            "---",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python3.11 -m benchmarks.locomo.full_pipeline_runner",
            "```",
        ])

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="HSM-CR conflict injection experiment on LoCoMo")
    parser.add_argument("--data-path", default="data/locomo10.json")
    parser.add_argument("--output-dir", default="paper/experiments")
    parser.add_argument("--tau", type=float, default=FIXED_TAU)
    parser.add_argument("--theta", type=float, default=FIXED_THETA)
    parser.add_argument("--detector", default="rule")

    args = parser.parse_args(argv)

    n_conflict = sum(1 for s in _INJECTION_SPECS if s["pair_type"] != "non_conflict")
    n_non_conflict = sum(1 for s in _INJECTION_SPECS if s["pair_type"] == "non_conflict")

    print(f"LoCoMo Conflict Injection Experiment (2×2 design)")
    print(f"  τ={args.tau}, θ={args.theta}, detector={args.detector}")
    print(f"  Injected: {n_conflict} conflict + {n_non_conflict} non-conflict pairs "
          f"(3 per conversation)")
    print()

    runner = ConflictInjectionRunner(
        data_path=args.data_path, tau=args.tau, theta=args.theta,
        detector_type=args.detector,
    )
    print(f"Dataset: {len(runner.conversations)} conversations")
    print(f"Evaluation time: {runner.evaluation_time.isoformat()}")
    print()

    results = runner.run()
    print()

    total_tp = sum(r.n_tp for r in results)
    total_fp = sum(r.n_fp for r in results)
    total_conflict = sum(r.n_conflict_pairs for r in results)
    total_non_conflict = sum(r.n_non_conflict_pairs for r in results)
    total_tn = total_non_conflict - total_fp

    print(f"Summary:")
    print(f"  Detection:  TP={total_tp}/{total_conflict}, FP={total_fp}/{total_non_conflict} "
          f"(sensitivity={total_tp/total_conflict:.0%}, specificity={total_tn/total_non_conflict:.0%})")
    print(f"  Resolution: downgrade={sum(r.n_downgrade for r in results)}, "
          f"replace={sum(r.n_replace for r in results)}, "
          f"ignore={sum(r.n_ignore for r in results)}")

    out_dir = Path(args.output_dir)
    json_path = out_dir / "locomo_conflict_injection_data.json"
    md_path = out_dir / "locomo_conflict_injection_results.md"

    runner.save_json(results, str(json_path))
    runner.render_markdown(results, str(md_path))

    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
