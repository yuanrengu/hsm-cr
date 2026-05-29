# detector_comparison.py
"""
Compare conflict detectors (rule, embedding, NLI, LLM-Judge) on PAB ground truth.

For each scenario, we:
  1. Iterate sessions in order, extracting memories with the same extractor
     used by HSM-CR.
  2. For each new memory, generate pairs with all prior memories that share
     the same memory_type AND entity (the same pre-check the real
     ConflictResolver applies).
  3. Run each detector on each pair, time it, and record TP/FP/FN/TN by
     comparing against PAB's `expected_conflicts` ground truth.
  4. Capture concrete FP/FN examples for failure-mode analysis.

LLM-Judge is opt-in via `--with-llm`. Without `--with-llm` no API calls are made.
Requires LLM_JUDGE_API_KEY (configured via .env or env var).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow running as a script from the repo root or from the package itself
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hsm_cr.conflict_resolver import (
    BaseConflictDetector,
    ConflictResolver,
)
from hsm_cr.config import ConflictConfig, ExtractorConfig
from hsm_cr.symbolic_extractor import SymbolicExtractor
from benchmarks.pab.schema import PABScenario, load_scenarios


CONFLICT_THRESHOLD = 0.5  # matches ConflictResolver.resolve()
MAX_FAILURE_EXAMPLES_PER_DETECTOR = 20  # cap log size while still giving plenty to analyze
LLM_BATCH_SIZE = 20  # pairs per LLM API call (batched for efficiency)


@dataclass
class DetectorResult:
    """Per-detector aggregate results across all PAB scenarios."""

    detector: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    latencies_ms: List[float] = field(default_factory=list)
    api_calls: int = 0  # nonzero only for LLM-Judge
    false_positives: List[Dict] = field(default_factory=list)
    false_negatives: List[Dict] = field(default_factory=list)

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def latency_p50_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def latency_p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lat = sorted(self.latencies_ms)
        idx = max(0, int(len(sorted_lat) * 0.95) - 1)
        return sorted_lat[idx]

    @property
    def total_pairs(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def to_dict(self) -> Dict:
        return {
            "detector": self.detector,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p95_ms": round(self.latency_p95_ms, 3),
            "total_pairs": self.total_pairs,
            "api_calls": self.api_calls,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
        }


class DetectorComparisonRunner:
    """Runs every detector against every PAB scenario and aggregates results."""

    BASE_DETECTORS = ["rule", "embedding", "nli", "hybrid_router"]

    def __init__(
        self,
        with_llm: bool = False,
        with_hybrid_llm: bool = False,
        scenarios: Optional[List[PABScenario]] = None,
        extractor: Optional[SymbolicExtractor] = None,
    ):
        self.with_llm = with_llm
        self.with_hybrid_llm = with_hybrid_llm
        self.detector_types = list(self.BASE_DETECTORS)
        if with_llm:
            self.detector_types.append("llm_judge")
        if with_hybrid_llm:
            self.detector_types.append("hybrid_router_llm")

        self.scenarios = scenarios if scenarios is not None else load_scenarios()
        self.extractor = extractor or SymbolicExtractor(ExtractorConfig(use_llm=False))

    def _build_detector(self, detector_type: str) -> BaseConflictDetector:
        config = ConflictConfig()
        if detector_type == "llm_judge":
            config.llm_judge_enabled = True
        if detector_type == "hybrid_router_llm":
            config.hybrid_use_llm = True
            config.llm_judge_enabled = True
        resolver = ConflictResolver(config=config, detector_type=detector_type)
        return resolver.detector

    @staticmethod
    def _is_expected_conflict(
        scenario: PABScenario, new_session: int, old_session: int
    ) -> bool:
        """Return True if the (old_session, new_session) pair is in ground truth."""
        for ec in scenario.expected_conflicts:
            if ec.session != new_session:
                continue
            if old_session in ec.conflicting_memories:
                return True
        return False

    def _record_outcome(
        self,
        result: DetectorResult,
        detected: bool,
        expected: bool,
        scenario_name: str,
        new_dict: Dict,
        new_session: int,
        old_dict: Dict,
        old_session: int,
        score: float,
    ) -> None:
        if detected and expected:
            result.tp += 1
        elif detected and not expected:
            result.fp += 1
            if len(result.false_positives) < MAX_FAILURE_EXAMPLES_PER_DETECTOR:
                result.false_positives.append({
                    "scenario": scenario_name,
                    "new_session": new_session,
                    "old_session": old_session,
                    "memory_type": new_dict.get("memory_type"),
                    "entity": new_dict.get("entity"),
                    "old_content": (old_dict.get("content") or "")[:120],
                    "new_content": (new_dict.get("content") or "")[:120],
                    "score": round(score, 4),
                })
        elif not detected and expected:
            result.fn += 1
            if len(result.false_negatives) < MAX_FAILURE_EXAMPLES_PER_DETECTOR:
                result.false_negatives.append({
                    "scenario": scenario_name,
                    "new_session": new_session,
                    "old_session": old_session,
                    "memory_type": new_dict.get("memory_type"),
                    "entity": new_dict.get("entity"),
                    "old_content": (old_dict.get("content") or "")[:120],
                    "new_content": (new_dict.get("content") or "")[:120],
                    "score": round(score, 4),
                })
        else:
            result.tn += 1

    def _run_scenario(
        self,
        detector: BaseConflictDetector,
        detector_type: str,
        scenario: PABScenario,
        result: DetectorResult,
    ) -> None:
        # extracted: list of (memory_dict, session_idx) in extraction order
        extracted: List[Tuple[Dict, int]] = []

        for session_idx, session_text in enumerate(scenario.sessions):
            new_mems = self.extractor.extract(session_text)
            for new_mem in new_mems:
                new_dict = dict(new_mem.__dict__)

                # Compare against all prior memories that share entity+type.
                # This matches what ConflictResolver does in production: the
                # detector itself also short-circuits when entity/type differ,
                # but skipping early avoids wasted detector work and gives a
                # more meaningful pair count.
                for old_dict, old_session_idx in extracted:
                    if old_dict.get("entity") != new_dict.get("entity"):
                        continue
                    if old_dict.get("memory_type") != new_dict.get("memory_type"):
                        continue

                    start = time.perf_counter()
                    score = float(detector.is_conflict(new_dict, old_dict))
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    result.latencies_ms.append(elapsed_ms)

                    if detector_type == "llm_judge":
                        result.api_calls += 1

                    detected = score > CONFLICT_THRESHOLD
                    expected = self._is_expected_conflict(
                        scenario, session_idx, old_session_idx
                    )
                    self._record_outcome(
                        result, detected, expected,
                        scenario.name, new_dict, session_idx,
                        old_dict, old_session_idx, score,
                    )

                extracted.append((new_dict, session_idx))

    # -- LLM batch judging (avoids 1601 individual API calls) ----------

    @staticmethod
    def _build_batch_prompt(batch: List[Tuple[Dict, Dict, int, int]]) -> str:
        """Build a single prompt for judging multiple memory pairs at once."""
        parts = []
        for i, (new_dict, old_dict, _new_sess, _old_sess, _scenario) in enumerate(batch):
            parts.append(
                f"Pair {i + 1}:\n"
                f"  Type: {new_dict.get('memory_type', '')}\n"
                f"  Entity: {new_dict.get('entity', '')}\n"
                f"  Statement A (earlier): \"{old_dict.get('content', '')}\"\n"
                f"  Statement B (later): \"{new_dict.get('content', '')}\""
            )
        prompt = (
            "Determine whether each pair of user statements conflicts in long-term memory.\n"
            "A \"conflict\" means A and B cannot both be true about the user's CURRENT state.\n"
            "Examples:\n"
            "- \"I prefer Java\" vs \"I prefer Rust\" (same slot, different value) -> conflict=true\n"
            "- \"I prefer Java\" vs \"I like Spring Boot\" (related but compatible) -> conflict=false\n\n"
            + "\n\n".join(parts)
            + "\n\nRespond with JSON array only, no markdown fences:\n"
            "[{\"conflict\": true|false, \"confidence\": 0.0-1.0}, ...]"
        )
        return prompt

    @staticmethod
    def _parse_batch_response(text: str, expected_count: int) -> List[float]:
        """Parse the LLM's JSON array response into a list of conflict scores."""
        text = text.strip()
        # Strip markdown fences if present
        if text.startswith("```"):
            parts = text.split("```")
            if len(parts) >= 2:
                inner = parts[1]
                if inner.startswith("json"):
                    inner = inner[4:]
                text = inner.strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Fallback: try to extract JSON array from text
            import re
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                # Failed to parse — return all zeros (fail closed)
                return [0.0] * expected_count

        scores = []
        for item in data:
            if isinstance(item, dict) and item.get("conflict") is True:
                try:
                    confidence = float(item.get("confidence", 0.5))
                except (TypeError, ValueError):
                    confidence = 0.5
                scores.append(max(0.0, min(1.0, confidence)))
            else:
                scores.append(0.0)

        # Pad or truncate to expected count
        while len(scores) < expected_count:
            scores.append(0.0)
        return scores[:expected_count]

    def _run_llm_batched(
        self, detector: "BaseConflictDetector", result: DetectorResult
    ) -> None:
        """Run LLM-Judge across all scenarios with batched API calls."""
        # Collect all candidate pairs across all scenarios
        all_pairs: List[Tuple[Dict, Dict, int, int, PABScenario]] = []
        for scenario in self.scenarios:
            extracted: List[Tuple[Dict, int]] = []
            for session_idx, session_text in enumerate(scenario.sessions):
                new_mems = self.extractor.extract(session_text)
                for new_mem in new_mems:
                    new_dict = dict(new_mem.__dict__)
                    for old_dict, old_session_idx in extracted:
                        if old_dict.get("entity") != new_dict.get("entity"):
                            continue
                        if old_dict.get("memory_type") != new_dict.get("memory_type"):
                            continue
                        all_pairs.append(
                            (new_dict, old_dict, session_idx, old_session_idx, scenario)
                        )
                    extracted.append((new_dict, session_idx))

        # Get client from detector
        client_type, client = detector._get_client()
        model = detector.config.llm_judge_model

        # Batch judge
        total_batches = (len(all_pairs) + LLM_BATCH_SIZE - 1) // LLM_BATCH_SIZE
        for batch_idx in range(0, len(all_pairs), LLM_BATCH_SIZE):
            batch = all_pairs[batch_idx : batch_idx + LLM_BATCH_SIZE]
            bnum = batch_idx // LLM_BATCH_SIZE + 1
            print(
                f"  [llm_judge] batch {bnum}/{total_batches} "
                f"({len(batch)} pairs) ...", end=" ", flush=True
            )
            batch_start = time.perf_counter()

            prompt = self._build_batch_prompt(batch)
            try:
                if client_type == "anthropic":
                    response = client.messages.create(
                        model=model,
                        max_tokens=min(4096, 300 * len(batch)),
                        messages=[{"role": "user", "content": prompt}],
                    )
                    text = response.content[0].text
                else:
                    response = client.chat.completions.create(
                        model=model,
                        max_tokens=min(4096, 300 * len(batch)),
                        temperature=0.0,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    text = response.choices[0].message.content or ""
                scores = self._parse_batch_response(text, len(batch))
            except Exception as e:
                print(f"FAILED ({e}) — marking all as no-conflict")
                scores = [0.0] * len(batch)

            elapsed = time.perf_counter() - batch_start
            print(f"done in {elapsed:.1f}s")

            # Record outcomes
            result.api_calls += len(batch)
            batch_latency_ms = elapsed * 1000.0 / len(batch)  # per-pair estimate
            for pair_data, score in zip(batch, scores):
                new_dict, old_dict, new_session, old_session, scenario = pair_data
                result.latencies_ms.append(batch_latency_ms)
                detected = score > CONFLICT_THRESHOLD
                expected = self._is_expected_conflict(scenario, new_session, old_session)
                self._record_outcome(
                    result, detected, expected,
                    scenario.name, new_dict, new_session,
                    old_dict, old_session, score,
                )

    def run_one_detector(self, detector_type: str) -> DetectorResult:
        detector = self._build_detector(detector_type)
        result = DetectorResult(detector=detector_type)

        # LLM-Judge uses batched API calls for efficiency (1601 pairs → ~80 batches)
        if detector_type == "llm_judge":
            # Force-enable LLM Judge if needed
            detector.config.llm_judge_enabled = True
            self._run_llm_batched(detector, result)
            return result

        # Non-LLM detectors: warmup + per-pair loop
        warmup = getattr(detector, "warmup", None)
        if callable(warmup):
            tiers = warmup()
            print(f"  [{detector_type}] tiers available: {tiers}")
        for scenario in self.scenarios:
            self._run_scenario(detector, detector_type, scenario, result)
        return result

    def run_all(self) -> Dict[str, DetectorResult]:
        results: Dict[str, DetectorResult] = {}
        for detector_type in self.detector_types:
            print(f"[{detector_type}] running across {len(self.scenarios)} scenarios...")
            t0 = time.perf_counter()
            results[detector_type] = self.run_one_detector(detector_type)
            elapsed = time.perf_counter() - t0
            r = results[detector_type]
            print(
                f"[{detector_type}] done in {elapsed:.1f}s | "
                f"P={r.precision:.3f} R={r.recall:.3f} F1={r.f1:.3f} "
                f"(TP={r.tp} FP={r.fp} FN={r.fn} TN={r.tn})"
            )
        return results

    # -- Output helpers -----------------------------------------------------

    def save_json(self, results: Dict[str, DetectorResult], path: Path) -> None:
        payload = {
            "scenarios_count": len(self.scenarios),
            "detectors": {name: r.to_dict() for name, r in results.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def render_markdown(
        self, results: Dict[str, DetectorResult], path: Path
    ) -> None:
        lines = []
        lines.append("# Conflict Detection: A Comparative Study (PR2 raw results)")
        lines.append("")
        lines.append(
            "Auto-generated by `benchmarks/pab/detector_comparison.py`. "
            "This document holds the *quantitative* results and concrete "
            "FP/FN examples; the qualitative failure-mode case studies "
            "(distilling structural patterns from these examples) live in "
            "the companion section of this file and are written by hand."
        )
        lines.append("")
        lines.append("## Setup")
        lines.append("")
        lines.append(f"- PAB scenarios: {len(self.scenarios)}")
        total_conflicts = sum(len(s.expected_conflicts) for s in self.scenarios)
        lines.append(f"- Expected conflict groups (ground truth): {total_conflicts}")
        lines.append(f"- Conflict threshold: score > {CONFLICT_THRESHOLD}")
        lines.append(
            "- Pre-check: only memory pairs sharing `memory_type` AND `entity` "
            "are sent to the detector (matches production behavior)."
        )
        lines.append("")
        lines.append("## Quantitative results")
        lines.append("")
        lines.append(
            "| Detector | TP | FP | FN | TN | Precision | Recall | F1 | "
            "Latency p50 (ms) | Latency p95 (ms) | API calls |"
        )
        lines.append(
            "|----------|----|----|----|----|-----------|--------|----|"
            "------------------|------------------|-----------|"
        )
        for name in self.detector_types:
            r = results[name]
            lines.append(
                f"| {name} | {r.tp} | {r.fp} | {r.fn} | {r.tn} | "
                f"{r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} | "
                f"{r.latency_p50_ms:.2f} | {r.latency_p95_ms:.2f} | {r.api_calls} |"
            )
        lines.append("")

        # Failure example dumps
        lines.append("## Concrete failure examples")
        lines.append("")
        lines.append(
            "These are raw FP/FN examples (capped at "
            f"{MAX_FAILURE_EXAMPLES_PER_DETECTOR} per detector). The "
            "structural patterns synthesized from these examples are written "
            "up separately in the qualitative analysis."
        )
        lines.append("")
        for name in self.detector_types:
            r = results[name]
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"**False positives** ({len(r.false_positives)} shown of {r.fp} total):")
            lines.append("")
            if not r.false_positives:
                lines.append("_(none)_")
            else:
                for ex in r.false_positives:
                    lines.append(
                        f"- *{ex['scenario']}* (sess {ex['old_session']}→{ex['new_session']}, "
                        f"score={ex['score']}): "
                        f"OLD: \"{ex['old_content']}\" / NEW: \"{ex['new_content']}\""
                    )
            lines.append("")
            lines.append(f"**False negatives** ({len(r.false_negatives)} shown of {r.fn} total):")
            lines.append("")
            if not r.false_negatives:
                lines.append("_(none)_")
            else:
                for ex in r.false_negatives:
                    lines.append(
                        f"- *{ex['scenario']}* (sess {ex['old_session']}→{ex['new_session']}, "
                        f"score={ex['score']}): "
                        f"OLD: \"{ex['old_content']}\" / NEW: \"{ex['new_content']}\""
                    )
            lines.append("")

        # Preserve any hand-written analysis that already lives in the file.
        # We split on a fixed marker so reruns of the runner do not clobber
        # the qualitative section.
        QUALITATIVE_MARKER = "## Qualitative analysis"
        existing_qualitative = ""
        if path.exists():
            try:
                old = path.read_text(encoding="utf-8")
                idx = old.find(QUALITATIVE_MARKER)
                if idx != -1:
                    existing_qualitative = old[idx:]
            except OSError:
                existing_qualitative = ""

        if existing_qualitative:
            # Make sure there's exactly one blank line before the qualitative
            # block (we already appended a trailing blank above).
            lines.append("---")
            lines.append("")
            # The existing block already starts with "## Qualitative analysis";
            # split into lines so that joining keeps consistent separators.
            for q_line in existing_qualitative.splitlines():
                lines.append(q_line)

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")


def _default_output_dir() -> Path:
    return _REPO_ROOT / "paper" / "experiments"


def main(argv: Optional[List[str]] = None) -> int:
    # ---- Load .env (shell env vars take precedence) ----
    _env_path = _REPO_ROOT / ".env"
    if _env_path.exists():
        with _env_path.open() as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                if key and key not in os.environ:
                    os.environ[key] = val.strip().strip('"').strip("'")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Include LLM-Judge detector (standalone, requires LLM_JUDGE_API_KEY)",
    )
    parser.add_argument(
        "--with-hybrid-llm",
        action="store_true",
        help="Include HybridRouter+LLM tier detector (requires LLM_JUDGE_API_KEY)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(),
        help="Where to write conflict_detector_comparison.{md,json}",
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        default=None,
        help=(
            "Override the list of detectors (default: rule, embedding, nli; "
            "+llm_judge if --with-llm). Mainly for smoke testing."
        ),
    )
    args = parser.parse_args(argv)

    if args.with_llm or args.with_hybrid_llm:
        api_key = os.environ.get("LLM_JUDGE_API_KEY", "")
        if not api_key:
            print(
                "WARNING: --with-llm/--with-hybrid-llm passed but LLM_JUDGE_API_KEY is not set. "
                "Create a .env file with: LLM_JUDGE_API_KEY=your-key",
                file=sys.stderr,
            )
        else:
            provider = os.environ.get("LLM_JUDGE_PROVIDER", "deepseek")
            model = os.environ.get("LLM_JUDGE_MODEL", "deepseek-chat")
            print(f"[llm_judge] provider={provider}  model={model}")

    runner = DetectorComparisonRunner(
        with_llm=args.with_llm, with_hybrid_llm=args.with_hybrid_llm
    )
    if args.detectors:
        runner.detector_types = list(args.detectors)

    results = runner.run_all()

    json_path = args.output_dir / "conflict_detector_comparison_data.json"
    md_path = args.output_dir / "conflict_detector_comparison.md"
    runner.save_json(results, json_path)
    runner.render_markdown(results, md_path)

    print()
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
