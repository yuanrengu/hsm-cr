"""Sensitivity analysis for the state-transition threshold θ (Issue #14).

θ lives at `ConflictConfig.score_threshold` (default 0.1). It controls how
much higher the new memory's salience must be than the old memory's
salience for the resolver to take the *replace* branch instead of
*downgrade* / *ignore*. Picking it badly has predictable failure modes:

  - θ too small ⇒ over-eager replacement on minor score wobble (thrash).
  - θ too large ⇒ real conflicts get ignored, contradictions accumulate.

This runner answers two questions Issue #14 asks:

  (1) Sweep θ across [0.0, 0.5] step 0.02 on PAB v2 and plot CRA-F1 / PCS
      vs θ. Locate the robust interval where both metrics stay within
      ε of their max.
  (2) Inject paraphrase-style noise (extra same-slot sessions whose
      content varies only lexically) and re-run the sweep. Show that the
      robust interval shifts upward with noise.

Output:
  paper/experiments/theta_sensitivity_data.json — full sweep results
    keyed by noise level.
  paper/experiments/theta_sensitivity_results.md — auto-generated
    markdown table; preserves any hand-written `## Qualitative analysis`
    section across reruns.

The companion plot_theta_sensitivity.py renders Figures 6 and 7 from
the JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

# Allow running as a script from the repo root.
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hsm_cr.conflict_resolver import ConflictResolver
from hsm_cr.config import ConflictConfig, ExtractorConfig, MemoryStoreConfig
from hsm_cr.memory_store import MemoryStore
from hsm_cr.symbolic_extractor import SymbolicExtractor

from benchmarks.pab.metrics import calculate_cra, calculate_pcs
from benchmarks.pab.schema import PABScenario, load_scenarios


THETA_RANGE: List[float] = [round(0.02 * i, 2) for i in range(26)]  # 0.00 .. 0.50
NOISE_LEVELS: List[float] = [0.0, 0.05, 0.10, 0.20]


@dataclass
class ThetaPoint:
    """One row of the sweep: results at a particular (θ, noise_level)."""

    theta: float
    noise_level: float
    cra_precision: float
    cra_recall: float
    cra_f1: float
    pcs: float
    n_archived: int
    n_historical: int
    n_state_transitions: int  # archived + historical
    total_pairs_seen: int


# Noise injection: same-entity, same-type *paraphrases* — the rule-based
# detector should NOT flag these as conflicts (no opposite-pair hit), so
# they exercise the resolver's tolerance to surface variation rather than
# its detector. We keep the lexical noise small so the existing extractor
# still picks them up as the same-slot preference.
_PARAPHRASE_TEMPLATES = [
    "I prefer Java for backend systems.",
    "I prefer Java in production.",
    "I prefer Java for server-side code.",
    "I really prefer Java for backends.",
    "I prefer Java for backend services.",
]


def _inject_paraphrase_noise(sessions: List[str], noise_level: float) -> List[str]:
    """Append `int(noise_level * len(sessions))` paraphrase sessions to the
    front of the scenario.

    These extra sessions create same-entity/type pairs whose value is
    *not* contradictory; if the resolver is over-eager (small θ) it may
    still demote one of them in favour of another. The number of
    state transitions here is the noise-sensitivity signal.
    """
    n_noise = int(round(noise_level * len(sessions)))
    if n_noise == 0:
        return sessions
    noisy = []
    for i in range(n_noise):
        noisy.append(_PARAPHRASE_TEMPLATES[i % len(_PARAPHRASE_TEMPLATES)])
    # Front-load noise so it interacts with the real conflict pairs that follow.
    return noisy + list(sessions)


def _build_store_with_theta(theta: float) -> MemoryStore:
    """Build a fresh MemoryStore with `score_threshold = theta`.

    MemoryStore's constructor builds its own ConflictResolver with the
    default ConflictConfig, so we replace `store.resolver` with one that
    carries the per-run θ. The arbitration code at
    hsm_cr/conflict_resolver.py:608 reads `self.config.score_threshold`,
    so this is the correct injection point.
    """
    import tempfile

    cfg = MemoryStoreConfig(path=tempfile.mkdtemp(prefix="theta_") + "/store.json")
    store = MemoryStore(config=cfg, enable_conflict=True, enable_temporal=True)

    # Swap in a resolver carrying the custom threshold but reusing the
    # store's existing scorer so we keep S(m) identical across runs.
    custom_cfg = ConflictConfig(score_threshold=theta)
    store.resolver = ConflictResolver(config=custom_cfg, scorer=store.scorer)
    return store


class ThetaSensitivityRunner:
    """Sweeps θ across a configurable range and noise levels."""

    def __init__(
        self,
        scenarios_dir: Optional[Path] = None,
        scenarios: Optional[List[PABScenario]] = None,
        theta_range: Optional[List[float]] = None,
        noise_levels: Optional[List[float]] = None,
    ):
        self.scenarios = (
            scenarios if scenarios is not None else load_scenarios(scenarios_dir)
        )
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))
        self.theta_range = theta_range if theta_range is not None else list(THETA_RANGE)
        self.noise_levels = (
            noise_levels if noise_levels is not None else list(NOISE_LEVELS)
        )

    # ------------------------------------------------------------------
    # Synthetic-pair sweep — controlled S(m_new) − S(m_old) gap
    # ------------------------------------------------------------------
    #
    # PAB scenarios go through the rule-based extractor which assigns
    # uniform importance/confidence per memory_type. That means
    # S(m_new) − S(m_old) is dominated by the (small) recency difference
    # between two adjacent sessions, and the gap rarely crosses any θ
    # boundary in [0, 0.5]. So a θ sweep on raw PAB shows almost no θ
    # dependence — not because θ doesn't matter, but because the input
    # distribution doesn't exercise it.
    #
    # To probe θ's actual effect we synthesize conflicting memory pairs
    # at controlled score gaps. For each gap value Δ ∈ {0.00, 0.05, ...,
    # 0.30}, we feed `n_pairs` synthetic conflict pairs into the
    # resolver and count how many take which arbitration branch (replace
    # / downgrade / ignore). The expected behaviour:
    #
    #   - Δ < θ ⇒ ALL pairs go to the *downgrade* branch (close scores).
    #   - Δ > θ ⇒ ALL pairs go to the *replace* branch.
    #   - Δ ≈ θ ⇒ a flip from one to the other — this is where θ shows up.
    #
    # By holding Δ fixed and varying θ, we get a crisp `n_replace(θ)` and
    # `n_downgrade(θ)` curve. By holding θ fixed and varying Δ, we get
    # the reverse view. The combination tells the noise-sensitivity
    # story directly: a noisier domain produces smaller real Δ on
    # average, so it benefits from a smaller θ to keep the replace/
    # downgrade boundary in the right place.

    SCORE_GAPS: List[float] = [round(0.05 * i, 2) for i in range(7)]  # 0.0..0.30
    SYNTHETIC_PAIRS_PER_GAP: int = 30

    def run_synthetic_sweep(self) -> List[Dict]:
        """Return a list of dicts, one per (θ, Δ) pair, with arbitration counts."""
        rows = []
        for theta in self.theta_range:
            for gap in self.SCORE_GAPS:
                rows.append(self._evaluate_theta_at_gap(theta, gap))
        return rows

    def _evaluate_theta_at_gap(self, theta: float, gap: float) -> Dict:
        """Build N synthetic same-slot pairs whose S(m_new) − S(m_old) ≈ gap,
        run them through a resolver with `score_threshold = theta`, and
        report how many took each arbitration branch.
        """
        custom_cfg = ConflictConfig(score_threshold=theta)
        # Keep the scorer at default ConflictResolver-internal weights so
        # importance maps directly to S(m).
        resolver = ConflictResolver(config=custom_cfg)

        n_replace = 0
        n_downgrade = 0
        n_ignore = 0
        n_coexist = 0

        for i in range(self.SYNTHETIC_PAIRS_PER_GAP):
            # Anchor S(m_old) at importance 0.20 so the new memory has
            # plenty of room to exceed it by `gap` even when gap is large.
            # With α = 0.35 (importance weight in the default scorer) and
            # β = 0.30 (confidence), the importance bump needed for a
            # salience delta of `gap` is `gap / 0.35`. We cap at 1.0 and
            # accept that gaps above ≈0.28 saturate; the SCORE_GAPS grid
            # is set so this rarely matters.
            #
            # Subtract a micro-epsilon from `gap` before converting to
            # importance. Without it, floating-point arithmetic in the
            # scorer's independent recency / frequency / importance paths
            # can make the effective salience gap Δ a few ULPs above the
            # nominal `gap`, so the boundary cell (Δ = θ) flips to
            # *replace* for some pairs — a precision artefact, not a
            # property of the resolver. The epsilon must be large enough
            # to survive the scorer's rounding to 4 decimal places.
            eps = 1e-4
            old_importance = 0.20
            new_importance = min(1.0, old_importance + (gap - eps) / 0.35)
            old = self._make_synthetic_memory(
                content=f"I prefer Java for backend (variant {i}).",
                memory_id=f"old-{i}",
                importance=old_importance,
                confidence=0.80,
            )
            new = self._make_synthetic_memory(
                content=f"Now I prefer Rust for backend (variant {i}).",
                memory_id=f"new-{i}",
                importance=new_importance,
                confidence=0.80,
            )
            result = resolver.resolve(new, [old])
            action = result["action"]
            if action == "replace":
                n_replace += 1
            elif action == "downgrade":
                n_downgrade += 1
            elif action == "ignore":
                n_ignore += 1
            else:
                n_coexist += 1

        return {
            "theta": theta,
            "gap": gap,
            "n_pairs": self.SYNTHETIC_PAIRS_PER_GAP,
            "n_replace": n_replace,
            "n_downgrade": n_downgrade,
            "n_ignore": n_ignore,
            "n_coexist": n_coexist,
        }

    @staticmethod
    def _make_synthetic_memory(
        content: str,
        memory_id: str,
        importance: float,
        confidence: float,
    ) -> Dict:
        from datetime import datetime, timezone
        return {
            "memory_id": memory_id,
            "memory_type": "preference",
            "entity": "user_preference_language",
            "content": content,
            "confidence": confidence,
            "importance": importance,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "active",
            "source": "synthetic-theta-sweep",
            "frequency": 1,
        }

    # ------------------------------------------------------------------
    # One scenario, one θ
    # ------------------------------------------------------------------

    def _process_scenario(
        self, scenario: PABScenario, theta: float, noise_level: float
    ) -> Dict:
        """Run one scenario through HSM-CR with the given θ + noise level.

        Returns dict with keys: cra_p, cra_r, cra_f1, pcs, n_archived,
        n_historical, total_pairs (memories with same entity+type).
        """
        sessions = _inject_paraphrase_noise(scenario.sessions, noise_level)
        store = _build_store_with_theta(theta)

        for session in sessions:
            for mem_item in self.extractor.extract(session):
                store.add_memory(dict(mem_item.__dict__))

        all_memories = store.all_memories()
        active = [m for m in all_memories if m.get("status") == "active"]

        # PAB ground truth references original session indices; if we
        # injected noise, those indices shift. The CRA / MLA metrics in
        # benchmarks/pab/metrics.py treat memory_index as a position in
        # the all_memories list, so under noise the GT indices no longer
        # align — we report cra_f1 only when noise_level == 0.0. With
        # noise we focus on the state-transition counts (the actual
        # signal Issue #14 asks for under noise).
        if noise_level == 0.0:
            gt_list = [asdict(g) for g in scenario.ground_truth]
            cra = calculate_cra(all_memories, gt_list)
        else:
            cra = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                   "tp": 0, "fp": 0, "fn": 0}

        pcs = calculate_pcs(active)

        n_archived = sum(1 for m in all_memories if m.get("status") == "archived")
        n_historical = sum(1 for m in all_memories if m.get("status") == "historical")

        return {
            "cra_precision": cra["precision"],
            "cra_recall": cra["recall"],
            "cra_f1": cra["f1"],
            "pcs": pcs / 100.0,
            "n_archived": n_archived,
            "n_historical": n_historical,
            "total_pairs": len(all_memories),
        }

    # ------------------------------------------------------------------
    # Aggregate over all scenarios
    # ------------------------------------------------------------------

    def run_one_theta(self, theta: float, noise_level: float = 0.0) -> ThetaPoint:
        per_scenario = [
            self._process_scenario(s, theta, noise_level) for s in self.scenarios
        ]
        n = max(len(per_scenario), 1)
        cra_p = sum(r["cra_precision"] for r in per_scenario) / n
        cra_r = sum(r["cra_recall"] for r in per_scenario) / n
        cra_f1 = sum(r["cra_f1"] for r in per_scenario) / n
        pcs = sum(r["pcs"] for r in per_scenario) / n
        n_archived = sum(r["n_archived"] for r in per_scenario)
        n_historical = sum(r["n_historical"] for r in per_scenario)
        total_pairs = sum(r["total_pairs"] for r in per_scenario)
        return ThetaPoint(
            theta=theta,
            noise_level=noise_level,
            cra_precision=round(cra_p, 4),
            cra_recall=round(cra_r, 4),
            cra_f1=round(cra_f1, 4),
            pcs=round(pcs, 4),
            n_archived=n_archived,
            n_historical=n_historical,
            n_state_transitions=n_archived + n_historical,
            total_pairs_seen=total_pairs,
        )

    def run_sweep(self, noise_level: float = 0.0) -> List[ThetaPoint]:
        return [self.run_one_theta(t, noise_level) for t in self.theta_range]

    def run_noise_grid(self) -> Dict[str, List[ThetaPoint]]:
        out: Dict[str, List[ThetaPoint]] = {}
        for nl in self.noise_levels:
            print(f"[noise={nl:.2f}] sweeping θ across {len(self.theta_range)} values "
                  f"× {len(self.scenarios)} scenarios...")
            t0 = time.perf_counter()
            out[f"{nl:.2f}"] = self.run_sweep(noise_level=nl)
            print(f"  done in {time.perf_counter() - t0:.1f}s")
        return out

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def save_json(
        self,
        results: Dict[str, List[ThetaPoint]],
        path: Path,
        synthetic: Optional[List[Dict]] = None,
    ) -> None:
        payload = {
            "config": {
                "theta_range": self.theta_range,
                "noise_levels": self.noise_levels,
                "scenarios": len(self.scenarios),
                "score_gaps": self.SCORE_GAPS,
                "synthetic_pairs_per_gap": self.SYNTHETIC_PAIRS_PER_GAP,
            },
            "noise_levels": {
                nl: [asdict(point) for point in points]
                for nl, points in results.items()
            },
            "synthetic_arbitration_grid": synthetic if synthetic is not None else [],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def render_markdown(
        self,
        results: Dict[str, List[ThetaPoint]],
        path: Path,
        synthetic: Optional[List[Dict]] = None,
    ) -> None:
        QUAL_MARKER = "## Qualitative analysis"
        existing_qualitative = ""
        if path.exists():
            try:
                old = path.read_text(encoding="utf-8")
                idx = old.find(QUAL_MARKER)
                if idx != -1:
                    existing_qualitative = old[idx:]
            except OSError:
                existing_qualitative = ""

        lines = []
        lines.append("# θ Sensitivity Analysis (Issue #14)")
        lines.append("")
        lines.append(
            "Auto-generated by `benchmarks/theta_sensitivity_runner.py`. The "
            "quantitative tables below refresh on rerun; any hand-written "
            "`## Qualitative analysis` section is preserved."
        )
        lines.append("")
        lines.append("## Setup")
        lines.append("")
        lines.append(f"- θ sweep: {self.theta_range[0]:.2f} → {self.theta_range[-1]:.2f}, "
                     f"{len(self.theta_range)} points")
        lines.append(f"- Noise levels: {self.noise_levels}")
        lines.append(f"- Scenarios: {len(self.scenarios)} (full PAB v2)")
        lines.append(
            f"- Synthetic arbitration grid: {len(self.SCORE_GAPS)} score gaps "
            f"× {len(self.theta_range)} θ values × {self.SYNTHETIC_PAIRS_PER_GAP} pairs each."
        )
        lines.append("")

        # Synthetic arbitration grid — the cleanest view of θ's effect.
        if synthetic:
            lines.append("## Synthetic arbitration grid (controlled S(m_new) − S(m_old) gap)")
            lines.append("")
            lines.append(
                "Each row: with `score_threshold = θ` and synthetic pairs whose "
                "salience gap is Δ, what fraction of the resolver's three-way "
                "decisions go to *replace* vs *downgrade* vs *ignore*? This is "
                "the cleanest empirical signature of θ — when Δ < θ all pairs "
                "go to *downgrade*, when Δ > θ they flip to *replace*."
            )
            lines.append("")
            # Collapse to a θ × Δ matrix of `n_replace / n_pairs`.
            theta_vals = sorted({row["theta"] for row in synthetic})
            gap_vals = sorted({row["gap"] for row in synthetic})
            header = "| θ \\ Δ | " + " | ".join(f"{g:.2f}" for g in gap_vals) + " |"
            sep = "|" + "---|" * (len(gap_vals) + 1)
            lines.append(header)
            lines.append(sep)
            by_pair = {(r["theta"], r["gap"]): r for r in synthetic}
            for t in theta_vals:
                cells = []
                for g in gap_vals:
                    r = by_pair.get((t, g))
                    if r and r["n_pairs"] > 0:
                        frac = r["n_replace"] / r["n_pairs"]
                        cells.append(f"{frac:.2f}")
                    else:
                        cells.append("—")
                lines.append(f"| {t:.2f} | " + " | ".join(cells) + " |")
            lines.append("")
            lines.append(
                "*Cell value = fraction of pairs that took the* replace *branch. "
                "Cells near 1.00 mean θ is below Δ (resolver replaces); cells near "
                "0.00 mean θ is above Δ (resolver downgrades). The diagonal is "
                "where θ ≈ Δ — that's the boundary the practitioner needs to "
                "stay above for noisy domains.*"
            )
            lines.append("")

        # Per-noise-level summary table.
        for nl, points in results.items():
            lines.append(f"## Noise level = {nl}")
            lines.append("")
            # Find peak CRA-F1 (only meaningful when noise == 0.0)
            peak = max(points, key=lambda p: p.cra_f1)
            robust_lo, robust_hi = self._robust_interval(points)
            if float(nl) == 0.0:
                lines.append(
                    f"**Peak CRA-F1 = {peak.cra_f1:.3f} at θ = {peak.theta:.2f}**. "
                    f"Robust interval (CRA-F1 ≥ 0.95 × peak): "
                    f"[{robust_lo:.2f}, {robust_hi:.2f}]."
                )
            else:
                # Under noise we report state-transition count instead of cra_f1
                # because GT indices are no longer aligned (see _process_scenario).
                lines.append(
                    f"State-transition counts at this noise level — sensitivity to θ "
                    f"shows up as how aggressively the resolver demotes paraphrases."
                )
            lines.append("")
            lines.append("| θ | CRA-F1 | PCS | Archived | Historical | State transitions |")
            lines.append("|---|--------|-----|----------|------------|-------------------|")
            for p in points:
                lines.append(
                    f"| {p.theta:.2f} | {p.cra_f1:.3f} | {p.pcs:.3f} | "
                    f"{p.n_archived} | {p.n_historical} | {p.n_state_transitions} |"
                )
            lines.append("")

        lines.append("## Figures")
        lines.append("")
        lines.append("- `paper/figures/theta_vs_cra_pcs.png` — CRA-F1 and PCS vs θ at noise=0.")
        lines.append("- `paper/figures/theta_noise_grid.png` — state transitions vs θ across noise levels.")
        lines.append("")

        if existing_qualitative:
            lines.append("---")
            lines.append("")
            lines.extend(existing_qualitative.splitlines())

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _robust_interval(points: List[ThetaPoint]) -> tuple:
        """Range of θ where CRA-F1 stays within 0.95 × peak.

        For noise > 0 the cra_f1 column is zeroed out (see
        `_process_scenario`), so this returns (peak.theta, peak.theta) as
        a degenerate interval. Use the figure for the noise-sensitivity
        story; the tabular interval is meaningful only at noise == 0.0.
        """
        if not points:
            return (0.0, 0.0)
        peak = max(p.cra_f1 for p in points)
        if peak == 0.0:
            return (0.0, 0.0)
        cutoff = 0.95 * peak
        within = [p.theta for p in points if p.cra_f1 >= cutoff]
        if not within:
            return (0.0, 0.0)
        return (min(within), max(within))


def _default_output_dir() -> Path:
    return _REPO_ROOT / "paper" / "experiments"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=None,
        help="Override the PAB v2 scenarios directory (mainly for tests).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_default_output_dir(),
        help="Where to write theta_sensitivity_{data.json,results.md}.",
    )
    parser.add_argument(
        "--no-noise",
        action="store_true",
        help="Run only noise=0.0; skip the noise grid (used by smoke tests).",
    )
    parser.add_argument(
        "--theta-range",
        type=float,
        nargs="+",
        default=None,
        help="Override θ values (smoke tests pass a 3-element list).",
    )
    args = parser.parse_args(argv)

    runner = ThetaSensitivityRunner(
        scenarios_dir=args.scenarios_dir,
        theta_range=args.theta_range,
        noise_levels=[0.0] if args.no_noise else None,
    )

    print(f"Running synthetic-pair arbitration grid (θ × Δ) ...")
    t0 = time.perf_counter()
    synthetic = runner.run_synthetic_sweep()
    print(f"  done in {time.perf_counter() - t0:.1f}s ({len(synthetic)} grid points)")

    print(f"Running PAB sweep across {len(runner.theta_range)} θ × "
          f"{len(runner.noise_levels)} noise levels × {len(runner.scenarios)} scenarios ...")
    results = runner.run_noise_grid()

    json_path = args.output_dir / "theta_sensitivity_data.json"
    md_path = args.output_dir / "theta_sensitivity_results.md"
    runner.save_json(results, json_path, synthetic=synthetic)
    runner.render_markdown(results, md_path, synthetic=synthetic)

    print()
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
