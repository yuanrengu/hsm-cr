# long_horizon_runner.py
"""
Long-horizon experiment runner for testing memory governance over 150+ rounds.

Collects per-round metrics to demonstrate:
1. Active memory pool growth control (HSM-CR converges, baselines grow linearly)
2. Persona consistency maintenance (HSM-CR stable, baselines degrade)
3. Memory governance activity (archived/historical/forgotten transitions)
"""

import os
import json
import tempfile
import shutil
from typing import List, Dict, Any
from dataclasses import dataclass, asdict

from hsm_cr.symbolic_extractor import SymbolicExtractor
from hsm_cr.memory_store import MemoryStore
from hsm_cr.temporal_scorer import TemporalScorer
from hsm_cr.config import ExtractorConfig, MemoryStoreConfig

from benchmarks.scenarios.long_horizon_scenario import (
    ULTRA_LONG_HORIZON_SESSIONS,
    CONFLICT_ROUNDS,
    CONFLICT_DESCRIPTIONS,
)


@dataclass
class RoundMetrics:
    """Metrics collected at a specific round."""
    round: int
    active_count: int
    historical_count: int
    archived_count: int
    forgotten_count: int
    avg_active_score: float
    pcs: float
    p_at_5: float


class VectorMemoryBaseline:
    """Vector memory baseline: flat storage, no conflict resolution."""

    def __init__(self):
        self.memories: List[Dict] = []
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))

    def add(self, session: str):
        extracted = self.extractor.extract(session)
        for m in extracted:
            mem_dict = m.__dict__.copy()
            mem_dict["status"] = "active"
            self.memories.append(mem_dict)

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        if not query:
            return self.memories[:top_k]

        query_lower = query.lower()
        scored = []
        for m in self.memories:
            content_lower = m.get("content", "").lower()
            relevance = 1.0 if query_lower in content_lower else 0.0
            query_words = set(query_lower.split())
            content_words = set(content_lower.split())
            overlap = len(query_words & content_words) / max(len(query_words), 1)
            relevance = max(relevance, overlap)
            scored.append((m, relevance))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in scored[:top_k]]

    def all_memories(self) -> List[Dict]:
        return self.memories

    def active_memories(self) -> List[Dict]:
        return [m for m in self.memories if m.get("status") == "active"]


class HierarchicalMemoryBaseline:
    """Hierarchical memory baseline: temporal scoring, no conflict resolution."""

    def __init__(self):
        self.memories: List[Dict] = []
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))
        self.scorer = TemporalScorer()

    def add(self, session: str):
        extracted = self.extractor.extract(session)
        for m in extracted:
            mem_dict = m.__dict__.copy()
            mem_dict["status"] = "active"
            if "frequency" not in mem_dict:
                mem_dict["frequency"] = 1
            self.memories.append(mem_dict)

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        for m in self.memories:
            score = self.scorer.score(m)
            m["_score"] = score

        ranked = sorted(self.memories, key=lambda x: x.get("_score", 0), reverse=True)
        return ranked[:top_k]

    def all_memories(self) -> List[Dict]:
        return self.memories

    def active_memories(self) -> List[Dict]:
        return [m for m in self.memories if m.get("status") == "active"]


class LongHorizonRunner:
    """Runs long-horizon experiment comparing HSM-CR against baselines."""

    def __init__(self):
        self.temp_dir = tempfile.mkdtemp(prefix="long_horizon_")
        self.sample_interval = 10  # Collect metrics every N rounds

    def __del__(self):
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _fresh_hsm_cr_store(self) -> MemoryStore:
        """Create a fresh HSM-CR memory store."""
        path = os.path.join(self.temp_dir, f"hsm_cr_{os.urandom(4).hex()}.json")
        config = MemoryStoreConfig(path=path)
        return MemoryStore(config=config, use_embedding=False)

    def _evaluate_pcs(self, memories: List[Dict]) -> float:
        """Persona Consistency Score: checks for contradictions in active memories."""
        active = [m for m in memories if m.get("status") == "active"]
        if len(active) <= 1:
            return 100.0

        conflict_count = 0
        total_pairs = 0

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                m1, m2 = active[i], active[j]
                if m1.get("memory_type") != m2.get("memory_type"):
                    continue
                if m1.get("entity") != m2.get("entity"):
                    continue

                total_pairs += 1
                c1 = m1.get("content", "").lower()
                c2 = m2.get("content", "").lower()

                # Simple contradiction detection
                opposite_pairs = [
                    ("java", "rust"), ("python", "golang"), ("react", "vue"),
                    ("phd", "startup"), ("auckland", "sydney"), ("typescript", "java"),
                    ("postgresql", "mongodb"), ("rest", "graphql"), ("kubernetes", "serverless"),
                ]

                for w1, w2 in opposite_pairs:
                    if (w1 in c1 and w2 in c2) or (w2 in c1 and w1 in c2):
                        conflict_count += 1
                        break

        if total_pairs == 0:
            return 100.0

        return ((total_pairs - conflict_count) / total_pairs) * 100

    def _evaluate_p_at_5(self, retrieved: List[Dict], query: str) -> float:
        """Precision@5: relevance of top-5 retrieved memories."""
        if not retrieved:
            return 0.0

        query_lower = query.lower()
        relevant_count = 0

        for m in retrieved[:5]:
            content = m.get("content", "").lower()
            if query_lower in content or any(word in content for word in query_lower.split()):
                relevant_count += 1

        return (relevant_count / min(len(retrieved), 5)) * 100

    def _collect_metrics(
        self,
        round_num: int,
        store_or_baseline: Any,
        last_session: str,
    ) -> RoundMetrics:
        """Collect metrics for a given round."""
        all_mems = store_or_baseline.all_memories()
        active_mems = store_or_baseline.active_memories()

        active_count = len(active_mems)
        historical_count = len([m for m in all_mems if m.get("status") == "historical"])
        archived_count = len([m for m in all_mems if m.get("status") == "archived"])
        forgotten_count = len([m for m in all_mems if m.get("status") == "forgotten"])

        # Average active score
        if active_mems and hasattr(store_or_baseline, 'scorer'):
            scores = [store_or_baseline.scorer.score(m) for m in active_mems]
            avg_active_score = sum(scores) / len(scores) if scores else 0.0
        else:
            avg_active_score = 0.0

        # PCS
        pcs = self._evaluate_pcs(all_mems)

        # P@5
        retrieved = store_or_baseline.retrieve(query=last_session, top_k=5)
        p_at_5 = self._evaluate_p_at_5(retrieved, last_session)

        return RoundMetrics(
            round=round_num,
            active_count=active_count,
            historical_count=historical_count,
            archived_count=archived_count,
            forgotten_count=forgotten_count,
            avg_active_score=avg_active_score,
            pcs=pcs,
            p_at_5=p_at_5,
        )

    def run_experiment(self, sessions: List[str]) -> Dict[str, List[RoundMetrics]]:
        """Run the long-horizon experiment."""
        print(f"Running long-horizon experiment with {len(sessions)} rounds...")
        print(f"Conflict injection points: {CONFLICT_ROUNDS}")
        print()

        # Initialize systems
        hsm_cr_store = self._fresh_hsm_cr_store()
        hsm_cr_extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))

        vector_baseline = VectorMemoryBaseline()
        hierarchical_baseline = HierarchicalMemoryBaseline()

        results = {
            "HSM-CR": [],
            "Vector Memory": [],
            "Hierarchical Memory": [],
        }

        # Process each round
        for round_idx, session in enumerate(sessions):
            round_num = round_idx + 1

            # Add to HSM-CR
            memories = hsm_cr_extractor.extract(session)
            for m in memories:
                hsm_cr_store.add_memory(m.__dict__)

            # Add to baselines
            vector_baseline.add(session)
            hierarchical_baseline.add(session)

            # Collect metrics every N rounds
            if round_num % self.sample_interval == 0:
                print(f"Collecting metrics at round {round_num}...")

                hsm_metrics = self._collect_metrics(round_num, hsm_cr_store, session)
                vec_metrics = self._collect_metrics(round_num, vector_baseline, session)
                hier_metrics = self._collect_metrics(round_num, hierarchical_baseline, session)

                results["HSM-CR"].append(hsm_metrics)
                results["Vector Memory"].append(vec_metrics)
                results["Hierarchical Memory"].append(hier_metrics)

        print(f"\nExperiment complete! Collected {len(results['HSM-CR'])} sample points.")
        return results

    def export_json(self, results: Dict[str, List[RoundMetrics]], output_path: str):
        """Export results to JSON."""
        json_data = {}
        for method, metrics_list in results.items():
            json_data[method] = [asdict(m) for m in metrics_list]

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

        print(f"Results exported to: {output_path}")


def main():
    """Run the long-horizon experiment."""
    runner = LongHorizonRunner()

    # Run experiment
    results = runner.run_experiment(ULTRA_LONG_HORIZON_SESSIONS)

    # Export JSON
    json_path = "paper/experiments/long_horizon_data.json"
    runner.export_json(results, json_path)

    # Print summary
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    for method, metrics_list in results.items():
        print(f"\n{method}:")
        final = metrics_list[-1]
        print(f"  Final active count: {final.active_count}")
        print(f"  Final PCS: {final.pcs:.1f}%")
        print(f"  Final P@5: {final.p_at_5:.1f}%")

        if method == "HSM-CR":
            print(f"  Total archived: {final.archived_count}")
            print(f"  Total historical: {final.historical_count}")
            print(f"  Total forgotten: {final.forgotten_count}")

    print("\n" + "=" * 60)
    print(f"Data saved to: {json_path}")
    print("Next step: Run plot_long_horizon.py to generate visualizations")
    print("=" * 60)


if __name__ == "__main__":
    main()
