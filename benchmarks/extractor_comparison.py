"""Extractor coverage comparison: rule-based vs LLM-based on PAB v2.

Measures how many ground-truth memory indices each extractor surfaces.
Rule-based currently covers 40/61 (65%). LLM-based should be higher.

Output:
  paper/experiments/extractor_comparison.md
  paper/experiments/extractor_comparison.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hsm_cr.config import ExtractorConfig
from hsm_cr.symbolic_extractor import SymbolicExtractor, RuleBasedExtractor, LLMExtractor
from benchmarks.pab.schema import PABScenario, load_scenarios


def _count_covered_gt(
    scenario: PABScenario, extractor
) -> tuple[int, int, list[str]]:
    """Count how many GT memory indices the extractor surfaces.

    Returns (covered, total, missed_details).
    """
    extracted: List[dict] = []
    for session in scenario.sessions:
        for mem in extractor.extract(session):
            extracted.append(dict(mem.__dict__))

    total_gt = len(scenario.ground_truth)
    covered = 0
    missed = []

    for gt in scenario.ground_truth:
        idx = gt.memory_index
        if idx < len(extracted):
            covered += 1
        else:
            missed.append(
                f"  [{scenario.name}] idx={idx}: '{gt.reason}'"
                f" (triggered_by_session={gt.triggered_by_session})"
            )
    return covered, total_gt, missed


def run_comparison(
    scenarios: List[PABScenario], extractors: Dict[str, object]
) -> Dict:
    results = {}
    for name, ext in extractors.items():
        print(f"[{name}] extracting across {len(scenarios)} scenarios...")
        t0 = time.perf_counter()
        total_cov = 0
        total_gt = 0
        all_missed = []
        per_scenario = []

        for sc in scenarios:
            cov, gt_count, missed = _count_covered_gt(sc, ext)
            total_cov += cov
            total_gt += gt_count
            all_missed.extend(missed)
            per_scenario.append({
                "scenario": sc.name,
                "category": sc.category,
                "covered": cov,
                "total": gt_count,
                "rate": round(cov / max(gt_count, 1), 3),
            })

        elapsed = time.perf_counter() - t0
        rate = total_cov / max(total_gt, 1)
        results[name] = {
            "covered": total_cov,
            "total": total_gt,
            "rate": round(rate, 4),
            "elapsed_s": round(elapsed, 1),
            "per_scenario": per_scenario,
            "missed": all_missed,
        }
        print(f"  {total_cov}/{total_gt} ({rate:.1%}) in {elapsed:.1f}s")
    return results


def _default_output_dir() -> Path:
    return _REPO_ROOT / "paper" / "experiments"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=_default_output_dir(),
        help="Where to write extractor_comparison.{md,json}",
    )
    args = parser.parse_args(argv)

    scenarios = load_scenarios()

    results = run_comparison(scenarios, {
        "rule": RuleBasedExtractor(),
        "llm": SymbolicExtractor(ExtractorConfig(use_llm=True)),
    })

    # Save JSON
    json_path = args.output_dir / "extractor_comparison.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({
        "scenarios": len(scenarios),
        "total_gt": results["rule"]["total"],
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render markdown
    md_path = args.output_dir / "extractor_comparison.md"
    lines = [
        "# Extractor Coverage Comparison on PAB v2",
        "",
        f"Scenarios: {len(scenarios)} | Ground-truth items: {results['rule']['total']}",
        "",
        "## Results",
        "",
        "| Extractor | Covered | Total | Rate | Time |",
        "|-----------|---------|-------|------|------|",
    ]
    for name in ("rule", "llm"):
        r = results[name]
        lines.append(
            f"| {name} | {r['covered']} | {r['total']} | "
            f"{r['rate']:.1%} | {r['elapsed_s']}s |"
        )
    lines.append("")

    improvement = results["llm"]["rate"] - results["rule"]["rate"]
    lines.append(
        f"**Improvement:** LLM extractor covers "
        f"{results['llm']['covered'] - results['rule']['covered']} more "
        f"ground-truth items than rule-based (+{improvement:.1%})."
    )
    lines.append("")

    if results["llm"]["missed"]:
        lines.append("## Remaining gaps (LLM extractor)")
        lines.append("")
        for m in results["llm"]["missed"][:10]:
            lines.append(m)
        if len(results["llm"]["missed"]) > 10:
            lines.append(f"  ... and {len(results['llm']['missed']) - 10} more")
        lines.append("")

    lines.append("## Per-scenario detail")
    lines.append("")
    lines.append("| Scenario | Category | Rule | LLM |")
    lines.append("|----------|----------|------|-----|")
    for i, sc in enumerate(scenarios):
        r_rule = results["rule"]["per_scenario"][i]
        r_llm = results["llm"]["per_scenario"][i]
        lines.append(
            f"| {sc.name} | {sc.category} | "
            f"{r_rule['covered']}/{r_rule['total']} | "
            f"{r_llm['covered']}/{r_llm['total']} |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
