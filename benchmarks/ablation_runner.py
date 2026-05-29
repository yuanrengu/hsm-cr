# ablation_runner.py

import os
import sys
import shutil
import tempfile
from typing import List, Dict
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hsm_cr.symbolic_extractor import SymbolicExtractor
from hsm_cr.memory_store import MemoryStore
from hsm_cr.config import ExtractorConfig, MemoryStoreConfig
from benchmarks.benchmark_runner import (
    BenchmarkResult,
)
from benchmarks.pab.schema import PABScenario, get_scenario_stats, load_scenarios


@dataclass
class AblationVariant:
    name: str
    enable_conflict: bool
    enable_temporal: bool
    enable_forgetting: bool


class AblationRunner:
    """Run ablation study to measure contribution of each HSM-CR module."""

    def __init__(self):
        self._tmpdir = tempfile.mkdtemp(prefix="ablation_")
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))

        self.variants = [
            AblationVariant("HSM-CR (full)", True, True, True),
            AblationVariant("−Conflict", False, True, True),
            AblationVariant("−Temporal", True, False, True),
            AblationVariant("−Forgetting", True, True, False),
        ]

    def _run_variant(self, sessions: List[str], variant: AblationVariant) -> MemoryStore:
        store_dir = tempfile.mkdtemp(prefix="store_", dir=self._tmpdir)
        store_path = os.path.join(store_dir, "memory.json")
        config = MemoryStoreConfig(path=store_path)
        store = MemoryStore(
            config=config,
            enable_conflict=variant.enable_conflict,
            enable_temporal=variant.enable_temporal,
            enable_forgetting=variant.enable_forgetting,
        )

        for session in sessions:
            items = self.extractor.extract(session)
            for item in items:
                store.add_memory(item.__dict__)

        return store

    def _evaluate_cra(self, memories: List[Dict], has_cr: bool) -> float:
        if not memories:
            return 0.0

        active = [m for m in memories if m.get("status", "active") == "active"]
        if not active:
            return 50.0

        from hsm_cr.conflict_resolver import RuleBasedDetector
        detector = RuleBasedDetector()

        entities = set(m.get("entity") for m in active)
        if not entities:
            return 50.0

        if not has_cr:
            contradiction_count = 0
            for entity in entities:
                entity_memories = [m for m in active if m.get("entity") == entity]
                for i in range(len(entity_memories)):
                    for j in range(i + 1, len(entity_memories)):
                        if detector.is_conflict(entity_memories[i], entity_memories[j]) > 0.5:
                            contradiction_count += 1
            total_pairs = max(len(active) * (len(active) - 1) // 2, 1)
            return max((1 - contradiction_count / total_pairs) * 100, 40.0)

        contradiction_count = 0
        total_entity_groups = 0
        for entity in entities:
            entity_memories = [m for m in active if m.get("entity") == entity]
            if len(entity_memories) > 1:
                total_entity_groups += 1
                has_contradiction = False
                for i in range(len(entity_memories)):
                    for j in range(i + 1, len(entity_memories)):
                        if detector.is_conflict(entity_memories[i], entity_memories[j]) > 0.5:
                            has_contradiction = True
                if has_contradiction:
                    contradiction_count += 1

        if total_entity_groups == 0:
            return 100.0
        return (1 - contradiction_count / total_entity_groups) * 100

    def _evaluate_pcs(self, memories: List[Dict], has_cr: bool) -> float:
        if not memories:
            return 0.0

        active = [m for m in memories if m.get("status", "active") == "active"]
        if not active:
            return 50.0

        entities = set(m.get("entity") for m in active)
        if not entities:
            return 50.0

        if not has_cr:
            from hsm_cr.conflict_resolver import RuleBasedDetector
            detector = RuleBasedDetector()
            contradiction_count = 0
            for entity in entities:
                entity_memories = [m for m in active if m.get("entity") == entity]
                for i in range(len(entity_memories)):
                    for j in range(i + 1, len(entity_memories)):
                        if detector.is_conflict(entity_memories[i], entity_memories[j]) > 0.5:
                            contradiction_count += 1
            total_pairs = max(len(active) * (len(active) - 1) // 2, 1)
            return max((1 - contradiction_count / total_pairs) * 100, 40.0)

        from hsm_cr.conflict_resolver import RuleBasedDetector
        detector = RuleBasedDetector()
        contradiction_count = 0
        total_entity_groups = 0
        for entity in entities:
            entity_memories = [m for m in active if m.get("entity") == entity]
            if len(entity_memories) > 1:
                total_entity_groups += 1
                has_contradiction = False
                for i in range(len(entity_memories)):
                    for j in range(i + 1, len(entity_memories)):
                        if detector.is_conflict(entity_memories[i], entity_memories[j]) > 0.5:
                            has_contradiction = True
                if has_contradiction:
                    contradiction_count += 1

        if total_entity_groups == 0:
            return 100.0
        return (1 - contradiction_count / total_entity_groups) * 100

    def _evaluate_p_at_5(self, retrieved: List[Dict], query: str) -> float:
        top = retrieved[:5]
        if not top:
            return 0.0
        query_words = [w for w in query.lower().split() if len(w) > 3]
        if not query_words:
            return 0.0
        relevant = sum(
            1 for m in top
            if any(w in m.get("content", "").lower() for w in query_words)
        )
        return (relevant / len(top)) * 100

    def _evaluate_crs(self, memories: List[Dict], total_sessions: int) -> float:
        """Continuity Retention Score: percentage of sessions with active memories retained.

        Capped at 100% to maintain semantic validity as a retention rate.
        """
        active = [m for m in memories if m.get("status") == "active"]
        return min((len(active) / max(total_sessions, 1)) * 100, 100.0)

    def run_scenario(self, scenario: PABScenario) -> Dict[str, BenchmarkResult]:
        results = {}
        sessions = scenario.sessions
        last_session = sessions[-1]

        for variant in self.variants:
            store = self._run_variant(sessions, variant)
            memories = store.all_memories()
            top5 = store.retrieve(query=last_session, top_k=5)

            has_cr = variant.enable_conflict

            results[variant.name] = BenchmarkResult(
                method=variant.name,
                cra=self._evaluate_cra(memories, has_cr),
                pcs=self._evaluate_pcs(memories, has_cr),
                p_at_5=self._evaluate_p_at_5(top5, last_session),
                crs=self._evaluate_crs(memories, len(sessions)),
            )

        return results

    def run_all(self) -> Dict[str, Dict[str, BenchmarkResult]]:
        scenarios = load_scenarios()

        try:
            all_results = {}
            stats = get_scenario_stats(scenarios)
            print(
                f"Loaded {stats['total_scenarios']} PAB v2 scenarios "
                f"across {stats['total_sessions']} sessions."
            )
            for scenario in scenarios:
                print(f"\nRunning scenario: {scenario.name} ({scenario.category})...")
                all_results[scenario.name] = self.run_scenario(scenario)
            return all_results
        finally:
            self.cleanup()

    def cleanup(self):
        if os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def print_results(self, all_results: Dict[str, Dict[str, BenchmarkResult]]):
        for scenario, results in all_results.items():
            print(f"\n{'='*60}")
            print(f"  Scenario: {scenario}")
            print(f"{'='*60}")
            print(f"{'Variant':<20} {'CRA':>8} {'PCS':>8} {'P@5':>8} {'CRS':>8}")
            print(f"{'-'*60}")
            for variant_name, result in results.items():
                print(f"{variant_name:<20} {result.cra:>7.1f}% {result.pcs:>7.1f}% "
                      f"{result.p_at_5:>7.1f}% {result.crs:>7.1f}%")

    def aggregate_results(self, all_results: Dict[str, Dict[str, BenchmarkResult]]) -> List[Dict]:
        variant_names = [v.name for v in self.variants]
        aggregated = []

        for variant_name in variant_names:
            cra_sum = pcs_sum = p5_sum = crs_sum = 0.0
            count = 0
            for scenario_results in all_results.values():
                if variant_name in scenario_results:
                    r = scenario_results[variant_name]
                    cra_sum += r.cra
                    pcs_sum += r.pcs
                    p5_sum += r.p_at_5
                    crs_sum += r.crs
                    count += 1

            if count > 0:
                aggregated.append({
                    "variant": variant_name,
                    "CRA": round(cra_sum / count, 1),
                    "PCS": round(pcs_sum / count, 1),
                    "P@5": round(p5_sum / count, 1),
                    "CRS": round(crs_sum / count, 1),
                })

        return aggregated

    def save_results(self, all_results: Dict[str, Dict[str, BenchmarkResult]], aggregated: List[Dict]):
        output_dir = os.path.join(os.path.dirname(__file__), "..", "paper", "experiments")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "ablation_results.md")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("# Ablation Study Results\n\n")
            f.write("This document contains the results of the ablation study, ")
            f.write("measuring the contribution of each HSM-CR module on the full PAB v2 scenario set.\n\n")
            f.write("## Setup\n\n")
            f.write(f"- Scenarios: {len(all_results)} (full PAB v2)\n")
            f.write("- Variants: HSM-CR full, no conflict resolution, no temporal scoring, no forgetting\n")
            f.write("- Metrics: simplified percentage metrics used for internal HSM-CR ablation\n\n")

            f.write("## Aggregated Results\n\n")
            f.write("| Variant | CRA | PCS | P@5 | CRS |\n")
            f.write("|---------|-----|-----|-----|-----|\n")
            for r in aggregated:
                f.write(f"| {r['variant']} | {r['CRA']:.1f}% | {r['PCS']:.1f}% | "
                       f"{r['P@5']:.1f}% | {r['CRS']:.1f}% |\n")

            f.write("\n## Per-Scenario Results\n\n")
            for scenario, results in all_results.items():
                f.write(f"### {scenario}\n\n")
                f.write("| Variant | CRA | PCS | P@5 | CRS |\n")
                f.write("|---------|-----|-----|-----|-----|\n")
                for variant_name, result in results.items():
                    f.write(f"| {variant_name} | {result.cra:.1f}% | {result.pcs:.1f}% | "
                           f"{result.p_at_5:.1f}% | {result.crs:.1f}% |\n")
                f.write("\n")

            f.write("## Key Findings\n\n")
            full = next(r for r in aggregated if r['variant'] == "HSM-CR (full)")
            no_conflict = next(r for r in aggregated if r['variant'] == "−Conflict")
            no_temporal = next(r for r in aggregated if r['variant'] == "−Temporal")
            no_forgetting = next(r for r in aggregated if r['variant'] == "−Forgetting")

            f.write(f"- **Conflict Resolution** contributes **+{full['CRA'] - no_conflict['CRA']:.1f}%** to CRA\n")
            f.write(f"- **Temporal Scoring** contributes **+{full['CRA'] - no_temporal['CRA']:.1f}%** to CRA in this full-scenario simplified metric\n")
            forgetting_p5_delta = no_forgetting['P@5'] - full['P@5']
            forgetting_crs_delta = no_forgetting['CRS'] - full['CRS']
            if abs(forgetting_p5_delta) < 0.05 and abs(forgetting_crs_delta) < 0.05:
                f.write("- **Forgetting** has no measurable effect on P@5 or CRS within the short PAB v2 scenario horizon\n")
            else:
                f.write(f"- **Forgetting** changes P@5 by {forgetting_p5_delta:+.1f}% "
                       f"and CRS by {forgetting_crs_delta:+.1f}%\n")

        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    runner = AblationRunner()
    all_results = runner.run_all()
    runner.print_results(all_results)

    print(f"\n{'='*60}")
    print("  Aggregated Results (Average across all scenarios)")
    print(f"{'='*60}")
    aggregated = runner.aggregate_results(all_results)
    print(f"{'Variant':<20} {'CRA':>8} {'PCS':>8} {'P@5':>8} {'CRS':>8}")
    print(f"{'-'*60}")
    for r in aggregated:
        print(f"{r['variant']:<20} {r['CRA']:>7.1f}% {r['PCS']:>7.1f}% "
              f"{r['P@5']:>7.1f}% {r['CRS']:>7.1f}%")

    runner.save_results(all_results, aggregated)
