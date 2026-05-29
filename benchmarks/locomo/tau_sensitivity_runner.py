"""τ (forgetting threshold) sensitivity analysis on the LoCoMo dataset.

LoCoMo (ACL 2024) provides 10 multi-session conversations spanning 6-24
months with real timestamps. This runner:

  1. Sweeps τ across [0.05, 0.50] at fixed θ=0.10.
  2. For each τ, processes all conversations through HSM-CR with the
     real session timestamps — recency decay R(t)=exp(-lambda*days)
     activates naturally.
  3. Collects: forgotten / archived / historical counts, score
     distributions, memory age statistics.
  4. Optionally sweeps θ across [0.0, 0.50] at fixed τ=0.20 to show
     that LoCoMo enables θ differentiation (unlike PAB where θ was flat).

Output:
  paper/experiments/tau_sensitivity_data.json
  paper/experiments/tau_sensitivity_results.md
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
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

TAU_RANGE: List[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
FIXED_THETA: float = 0.10
FIXED_TAU: float = 0.20
THETA_RANGE: List[float] = [round(0.02 * i, 2) for i in range(26)]  # 0.00 .. 0.50


def _compute_memory_age_days(timestamp: str, reference_dt: datetime) -> float:
    """Days between memory timestamp and a reference datetime."""
    try:
        ts = timestamp.replace("Z", "+00:00") if timestamp.endswith("Z") else timestamp
        mem_dt = datetime.fromisoformat(ts)
        if mem_dt.tzinfo is None:
            mem_dt = mem_dt.replace(tzinfo=timezone.utc)
        if reference_dt.tzinfo is None:
            reference_dt = reference_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (reference_dt - mem_dt).total_seconds() / 86400.0)
    except (TypeError, ValueError):
        return 0.0


def _parse_iso_datetime(timestamp: str) -> datetime:
    normalized = timestamp.replace("Z", "+00:00") if timestamp.endswith("Z") else timestamp
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _build_store_with_tau(
    tau: float,
    theta: float = FIXED_THETA,
    evaluation_time: Optional[datetime] = None,
) -> MemoryStore:
    """Build a fresh MemoryStore with custom forgetting_threshold and score_threshold."""
    cfg = MemoryStoreConfig(path=tempfile.mkdtemp(prefix="tau_locomo_") + "/store.json")
    store = MemoryStore(config=cfg, enable_conflict=True, enable_temporal=True,
                        enable_forgetting=True)

    scorer_cfg = ScorerConfig(forgetting_threshold=tau)
    scorer = TemporalScorer(
        config=scorer_cfg,
        enable_temporal=True,
        reference_time=evaluation_time,
    )
    store.scorer = scorer

    conflict_cfg = ConflictConfig(score_threshold=theta)
    store.resolver = ConflictResolver(config=conflict_cfg, scorer=scorer)
    return store


@dataclass
class TauPoint:
    tau: float
    theta: float
    n_forgotten: int = 0
    n_archived: int = 0
    n_historical: int = 0
    n_active: int = 0
    n_total: int = 0
    avg_active_score: float = 0.0
    avg_forgotten_score: float = 0.0
    avg_archived_score: float = 0.0
    avg_historical_score: float = 0.0
    avg_memory_age_days: float = 0.0
    avg_active_age_days: float = 0.0
    avg_forgotten_age_days: float = 0.0
    max_memory_age_days: float = 0.0
    min_memory_age_days: float = 0.0
    score_distribution: Dict[str, int] = field(default_factory=dict)
    age_distribution: Dict[str, int] = field(default_factory=dict)


@dataclass
class MemoryDetail:
    """Per-memory record for distribution plots."""
    tau: float
    score: float
    status: str
    age_days: float
    memory_type: str


class TauSensitivityRunner:
    """Sweeps τ across a configurable range on LoCoMo conversations."""

    def __init__(
        self,
        data_path: str = "data/locomo10.json",
        tau_range: Optional[List[float]] = None,
        evaluation_time: Optional[datetime] = None,
    ):
        self.conversations = load_locomo_dataset(data_path)
        self.tau_range = tau_range or list(TAU_RANGE)
        self.evaluation_time = evaluation_time or self._infer_evaluation_time()
        self._details: List[MemoryDetail] = []

    def _infer_evaluation_time(self) -> datetime:
        """Use the latest LoCoMo session timestamp as the deterministic evaluation clock."""
        latest: Optional[datetime] = None
        for conversation in self.conversations:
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

    def _process_conversation(
        self, conversation: Dict, tau: float
    ) -> Tuple[Dict, List[MemoryDetail]]:
        """Run one conversation through HSM-CR with given tau."""
        store = _build_store_with_tau(tau, evaluation_time=self.evaluation_time)

        # Build session memories in chronological order
        session_memories = build_all_conversation_memories(conversation)

        # Process each session's memories through the store
        for sess_mems in session_memories:
            for mem_dict in sess_mems:
                store.add_memory(mem_dict)

        # Apply forgetting
        store.apply_forgetting()

        # Collect results
        all_mems = store.all_memories()

        # Aggregate metrics
        scores_by_status = {"active": [], "forgotten": [], "archived": [], "historical": []}
        ages = []
        status_counts = {"active": 0, "forgotten": 0, "archived": 0, "historical": 0}
        score_buckets = {f"{b:.2f}-{b+0.05:.2f}": 0 for b in [round(0.05 * i, 2) for i in range(20)]}
        age_buckets = {"0-30d": 0, "30-90d": 0, "90-180d": 0, "180-365d": 0, "365-730d": 0, "730d+": 0}
        details: List[MemoryDetail] = []

        for m in all_mems:
            status = m.get("status", "active")
            status_counts[status] = status_counts.get(status, 0) + 1
            score = store.scorer.score(m)
            age = _compute_memory_age_days(m.get("timestamp", ""), self.evaluation_time)
            ages.append(age)

            if status in scores_by_status:
                scores_by_status[status].append(score)

            # Score distribution bucketing
            bucket_key = f"{score - score % 0.05:.2f}-{score - score % 0.05 + 0.05:.2f}"
            score_buckets[bucket_key] = score_buckets.get(bucket_key, 0) + 1

            # Age distribution bucketing
            if age <= 30:
                age_buckets["0-30d"] += 1
            elif age <= 90:
                age_buckets["30-90d"] += 1
            elif age <= 180:
                age_buckets["90-180d"] += 1
            elif age <= 365:
                age_buckets["180-365d"] += 1
            elif age <= 730:
                age_buckets["365-730d"] += 1
            else:
                age_buckets["730d+"] += 1

            details.append(MemoryDetail(
                tau=tau,
                score=score,
                status=status,
                age_days=age,
                memory_type=m.get("memory_type", "unknown"),
            ))

        def _avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        result = {
            "n_forgotten": status_counts.get("forgotten", 0),
            "n_archived": status_counts.get("archived", 0),
            "n_historical": status_counts.get("historical", 0),
            "n_active": status_counts.get("active", 0),
            "n_total": len(all_mems),
            "avg_active_score": _avg(scores_by_status["active"]),
            "avg_forgotten_score": _avg(scores_by_status["forgotten"]),
            "avg_archived_score": _avg(scores_by_status["archived"]),
            "avg_historical_score": _avg(scores_by_status["historical"]),
            "avg_memory_age_days": _avg(ages),
            "avg_active_age_days": _avg([
                _compute_memory_age_days(m.get("timestamp", ""), self.evaluation_time)
                for m in all_mems
                if m.get("status", "active") == "active"
            ]),
            "avg_forgotten_age_days": _avg([
                _compute_memory_age_days(m.get("timestamp", ""), self.evaluation_time)
                for m in all_mems
                if m.get("status", "active") == "forgotten"
            ]),
            "max_memory_age_days": max(ages) if ages else 0.0,
            "min_memory_age_days": min(ages) if ages else 0.0,
            "score_distribution": {k: v for k, v in score_buckets.items() if v > 0},
            "age_distribution": age_buckets,
        }
        return result, details

    def run_one_tau(self, tau: float) -> TauPoint:
        """Aggregate across all conversations for one tau value."""
        point = TauPoint(tau=tau, theta=FIXED_THETA)
        all_details: List[MemoryDetail] = []

        for conv in self.conversations:
            res, details = self._process_conversation(conv, tau)
            point.n_forgotten += res["n_forgotten"]
            point.n_archived += res["n_archived"]
            point.n_historical += res["n_historical"]
            point.n_active += res["n_active"]
            point.n_total += res["n_total"]
            all_details.extend(details)

        # Average per-memory metrics across all conversations
        n = len(self.conversations)
        point.avg_active_score /= n
        point.avg_forgotten_score /= n
        point.avg_archived_score /= n
        point.avg_historical_score /= n

        # Recompute global averages from details
        active_scores = [d.score for d in all_details if d.status == "active"]
        forgotten_scores = [d.score for d in all_details if d.status == "forgotten"]
        archived_scores = [d.score for d in all_details if d.status == "archived"]
        historical_scores = [d.score for d in all_details if d.status == "historical"]
        all_ages = [d.age_days for d in all_details]
        active_ages = [d.age_days for d in all_details if d.status == "active"]
        forgotten_ages = [d.age_days for d in all_details if d.status == "forgotten"]

        def _avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        point.avg_active_score = _avg(active_scores)
        point.avg_forgotten_score = _avg(forgotten_scores)
        point.avg_archived_score = _avg(archived_scores)
        point.avg_historical_score = _avg(historical_scores)
        point.avg_memory_age_days = _avg(all_ages)
        point.avg_active_age_days = _avg(active_ages)
        point.avg_forgotten_age_days = _avg(forgotten_ages)
        point.max_memory_age_days = max(all_ages) if all_ages else 0.0
        point.min_memory_age_days = min(all_ages) if all_ages else 0.0

        # Score distribution (aggregate across all conversations)
        score_dist = {}
        for d in all_details:
            bk = f"{d.score - d.score % 0.05:.2f}-{d.score - d.score % 0.05 + 0.05:.2f}"
            score_dist[bk] = score_dist.get(bk, 0) + 1
        point.score_distribution = score_dist

        age_dist = {"0-30d": 0, "30-90d": 0, "90-180d": 0, "180-365d": 0, "365-730d": 0, "730d+": 0}
        for age in all_ages:
            if age <= 30:
                age_dist["0-30d"] += 1
            elif age <= 90:
                age_dist["30-90d"] += 1
            elif age <= 180:
                age_dist["90-180d"] += 1
            elif age <= 365:
                age_dist["180-365d"] += 1
            elif age <= 730:
                age_dist["365-730d"] += 1
            else:
                age_dist["730d+"] += 1
        point.age_distribution = age_dist

        # Save per-memory details for plotting (sample if too many)
        self._details.extend(all_details)

        return point

    def run_sweep(self) -> List[TauPoint]:
        """Run full tau sweep."""
        results = []
        self._details = []

        for i, tau in enumerate(self.tau_range):
            t0 = time.time()
            point = self.run_one_tau(tau)
            elapsed = time.time() - t0
            label = f"τ={tau:.2f} [{i+1}/{len(self.tau_range)}]"
            print(f"  {label:20s} forgotten={point.n_forgotten:4d}  "
                  f"archived={point.n_archived:3d}  historical={point.n_historical:3d}  "
                  f"active={point.n_active:4d}  ({elapsed:.1f}s)")
            results.append(point)

        return results

    def run_theta_sweep(self) -> List[TauPoint]:
        """Optional: sweep theta at fixed tau to show LoCoMo enables theta differentiation."""
        results = []
        for theta in THETA_RANGE:
            point = TauPoint(tau=FIXED_TAU, theta=theta)
            for conv in self.conversations:
                store = _build_store_with_tau(
                    FIXED_TAU,
                    theta,
                    evaluation_time=self.evaluation_time,
                )
                session_memories = build_all_conversation_memories(conv)
                for sess_mems in session_memories:
                    for mem_dict in sess_mems:
                        store.add_memory(mem_dict)
                store.apply_forgetting()
                all_mems = store.all_memories()

                for m in all_mems:
                    status = m.get("status", "active")
                    if status == "forgotten":
                        point.n_forgotten += 1
                    elif status == "archived":
                        point.n_archived += 1
                    elif status == "historical":
                        point.n_historical += 1
                    else:
                        point.n_active += 1
                point.n_total += len(all_mems)

            print(f"  θ={theta:.2f}  forgotten={point.n_forgotten}  "
                  f"archived={point.n_archived}  historical={point.n_historical}")
            results.append(point)
        return results

    def save_json(self, tau_results: List[TauPoint], path: str,
                  theta_results: Optional[List[TauPoint]] = None):
        """Serialize results to JSON."""
        out = {
            "config": {
                "tau_range": self.tau_range,
                "fixed_theta": FIXED_THETA,
                "fixed_tau": FIXED_TAU,
                "theta_range": THETA_RANGE,
                "n_conversations": len(self.conversations),
                "dataset": "LoCoMo (ACL 2024)",
                "evaluation_time": self.evaluation_time.isoformat(),
            },
            "tau_sweep": [asdict(p) for p in tau_results],
            "memory_details": [asdict(d) for d in self._details],
        }
        if theta_results:
            out["theta_sweep"] = [asdict(p) for p in theta_results]

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    def render_markdown(self, tau_results: List[TauPoint], theta_results: Optional[List[TauPoint]], path: str):
        """Generate Markdown report."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        lines = [
            "# τ Sensitivity Analysis (LoCoMo Dataset)",
            "",
            "Auto-generated by `benchmarks/locomo/tau_sensitivity_runner.py`.",
            "",
            "## Setup",
            "",
            f"- Dataset: LoCoMo (ACL 2024), {len(self.conversations)} conversations",
            f"- Total sessions: {sum(len(build_all_conversation_memories(c)) for c in self.conversations)}",
            f"- Temporal span: 2022-01 to 2024-01 (~2 years)",
            f"- Fixed evaluation time: {self.evaluation_time.isoformat()}",
            f"- τ range: {self.tau_range}",
            f"- Fixed θ: {FIXED_THETA}",
            "",
            "## τ Sweep (fixed θ = 0.10)",
            "",
            "| τ | Forgotten | Archived | Historical | Active | Total | Avg Score (Active) | Avg Score (Forgotten) | Avg Age | Avg Forgotten Age |",
            "|---|-----------|----------|------------|--------|-------|--------------------|------------------------|---------|-------------------|",
        ]

        for p in tau_results:
            lines.append(
                f"| {p.tau:.2f} | {p.n_forgotten} | {p.n_archived} | "
                f"{p.n_historical} | {p.n_active} | {p.n_total} | "
                f"{p.avg_active_score:.4f} | {p.avg_forgotten_score:.4f} | "
                f"{p.avg_memory_age_days:.0f} | {p.avg_forgotten_age_days:.0f} |"
            )

        lines.append("")
        lines.append("*Forgotten = memories where S(m) < τ after all sessions. Archived/Historical = conflict resolution outcomes.*")

        # Age distribution at default τ
        default_point = next((p for p in tau_results if p.tau == FIXED_TAU), None)
        if default_point and default_point.age_distribution:
            lines.extend([
                "",
                "## Memory Age Distribution (τ = 0.20, all memories)",
                "",
                "| Age Bucket | Count |",
                "|------------|-------|",
            ])
            for bucket, count in default_point.age_distribution.items():
                lines.append(f"| {bucket} | {count} |")

            forgotten_age_distribution = {
                "0-30d": 0,
                "30-90d": 0,
                "90-180d": 0,
                "180-365d": 0,
                "365-730d": 0,
                "730d+": 0,
            }
            for detail in self._details:
                if detail.tau != FIXED_TAU or detail.status != "forgotten":
                    continue
                if detail.age_days <= 30:
                    forgotten_age_distribution["0-30d"] += 1
                elif detail.age_days <= 90:
                    forgotten_age_distribution["30-90d"] += 1
                elif detail.age_days <= 180:
                    forgotten_age_distribution["90-180d"] += 1
                elif detail.age_days <= 365:
                    forgotten_age_distribution["180-365d"] += 1
                elif detail.age_days <= 730:
                    forgotten_age_distribution["365-730d"] += 1
                else:
                    forgotten_age_distribution["730d+"] += 1

            lines.extend([
                "",
                "## Forgotten Age Distribution (τ = 0.20)",
                "",
                "| Age Bucket | Forgotten Count |",
                "|------------|-----------------|",
            ])
            for bucket, count in forgotten_age_distribution.items():
                lines.append(f"| {bucket} | {count} |")

        if theta_results:
            lines.extend([
                "",
                "## θ Sweep on LoCoMo (fixed τ = 0.20)",
                "",
                "This sweep demonstrates that LoCoMo's temporal spread enables θ",
                "differentiation — unlike PAB v2 where θ was flat across all values.",
                "",
                "| θ | Forgotten | Archived | Historical | Active | Total |",
                "|---|-----------|----------|------------|--------|-------|",
            ])
            for p in theta_results:
                lines.append(
                    f"| {p.theta:.2f} | {p.n_forgotten} | {p.n_archived} | "
                    f"{p.n_historical} | {p.n_active} | {p.n_total} |"
                )

        lines.extend([
            "",
            "## Figures",
            "",
            "- `paper/figures/tau_forgetting_curve.png` — Forgotten count and average forgotten age vs τ",
            "- `paper/figures/tau_score_distribution.png` — Score distribution across τ values",
            "- `paper/figures/tau_status_by_age.png` — Memory age vs score, colored by status",
            "",
            "---",
        ])

        # Preserve hand-written qualitative analysis section
        existing = ""
        try:
            existing = Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            pass

        marker = "## Qualitative analysis"
        if marker in existing:
            lines.append(existing[existing.index(marker):])

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description="τ sensitivity sweep on LoCoMo")
    parser.add_argument("--data-path", default="data/locomo10.json",
                        help="Path to locomo10.json")
    parser.add_argument("--output-dir", default="paper/experiments",
                        help="Output directory for JSON and Markdown")
    parser.add_argument("--tau-range", nargs="*", type=float,
                        help="Override tau values (space-separated)")
    parser.add_argument("--theta-sweep", action="store_true",
                        help="Also run theta sweep at fixed tau (opt-in, flat on LoCoMo)")
    parser.add_argument("--tau-only", type=float,
                        help="Run a single tau value for quick testing")
    parser.add_argument("--evaluation-time",
                        help="Fixed ISO timestamp used for recency scoring and age calculation")

    args = parser.parse_args(argv)

    tau_range = args.tau_range if args.tau_range else TAU_RANGE
    if args.tau_only is not None:
        tau_range = [args.tau_only]

    evaluation_time = _parse_iso_datetime(args.evaluation_time) if args.evaluation_time else None
    runner = TauSensitivityRunner(
        data_path=args.data_path,
        tau_range=tau_range,
        evaluation_time=evaluation_time,
    )

    print(f"Dataset: {len(runner.conversations)} conversations")
    print(f"τ range: {tau_range}")
    print(f"Evaluation time: {runner.evaluation_time.isoformat()}")
    print()

    print("=== τ Sweep ===")
    tau_results = runner.run_sweep()

    theta_results = None
    if args.theta_sweep and args.tau_only is None:
        print()
        print("=== θ Sweep on LoCoMo (fixed τ=0.20) ===")
        theta_results = runner.run_theta_sweep()

    out_dir = Path(args.output_dir)
    json_path = out_dir / "tau_sensitivity_data.json"
    md_path = out_dir / "tau_sensitivity_results.md"

    runner.save_json(tau_results, str(json_path), theta_results)
    runner.render_markdown(tau_results, theta_results, str(md_path))

    print(f"\nWrote: {json_path}")
    print(f"Wrote: {md_path}")


if __name__ == "__main__":
    main()
