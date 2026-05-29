"""
PAB Benchmark Runner

Runs PAB scenarios against HSM-CR and baseline methods, evaluating with ground truth metrics.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import asdict

from hsm_cr.memory_store import MemoryStore
from hsm_cr.symbolic_extractor import SymbolicExtractor
from hsm_cr.config import ExtractorConfig, ScorerConfig, ConflictConfig

from benchmarks.pab.schema import load_scenarios, PABScenario, get_scenario_stats
from benchmarks.pab.metrics import (
    calculate_mla, calculate_stt, calculate_nrr,
    calculate_cra, calculate_pcs, calculate_p_at_5, calculate_crs
)


class PromptOnlyBaseline:
    """Baseline that keeps only last k sessions in prompt (no memory system)."""

    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self.sessions = []

    def add_session(self, session: str):
        self.sessions.append(session)

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        # Return last k sessions as "memories"
        recent = self.sessions[-self.window_size:]
        return [
            {'content': s, 'status': 'active', 'memory_type': 'observation', 'entity': 'user'}
            for s in recent
        ]

    def get_all_memories(self) -> List[Dict]:
        return self.retrieve()


class VectorMemoryBaseline:
    """Baseline with keyword-based retrieval, no conflict resolution."""

    def __init__(self):
        self.memories = []

    def add_session(self, session: str):
        # Simple keyword extraction (split on spaces)
        self.memories.append({
            'content': session,
            'status': 'active',
            'memory_type': 'observation',
            'entity': 'user',
            'keywords': set(session.lower().split())
        })

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        if not query:
            return self.memories[:top_k]

        query_words = set(query.lower().split())

        # Score by keyword overlap
        scored = []
        for mem in self.memories:
            overlap = len(query_words & mem['keywords'])
            scored.append((overlap, mem))

        scored.sort(reverse=True, key=lambda x: x[0])
        return [mem for _, mem in scored[:top_k]]

    def get_all_memories(self) -> List[Dict]:
        return self.memories


class HierarchicalMemoryBaseline:
    """Baseline with temporal scoring but no conflict resolution."""

    def __init__(self):
        from hsm_cr.memory_store import MemoryStoreConfig
        config = MemoryStoreConfig(path=tempfile.mkdtemp() + "/memory.json")
        self.store = MemoryStore(
            config=config,
            enable_conflict=False,
            enable_temporal=True
        )
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))

    def add_session(self, session: str):
        memories = self.extractor.extract(session)
        for mem in memories:
            self.store.add_memory(dict(mem.__dict__))

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        return self.store.retrieve(query=query, top_k=top_k)

    def get_all_memories(self) -> List[Dict]:
        return self.store.all_memories()


class LatestWinsBaseline:
    """Same entity+type: newest memory overwrites old. Industry-standard state update.

    This is the simplest baseline that CAN score on GT-MLA and GT-CRA because it
    actually transitions memory status (old -> historical) rather than blindly
    appending. It answers: "Is HSM-CR better than just taking the newest value?"
    """

    def __init__(self):
        self.memories: List[Dict] = []
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))

    def add_session(self, session: str):
        extracted = self.extractor.extract(session)
        for mem in extracted:
            mem_dict = dict(mem.__dict__)
            # Same entity + type: newest overwrites old
            for existing in self.memories:
                if (existing.get('status') == 'active'
                        and existing.get('entity') == mem_dict['entity']
                        and existing.get('memory_type') == mem_dict['memory_type']):
                    existing['status'] = 'historical'
            mem_dict['status'] = 'active'
            self.memories.append(mem_dict)

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        active = [m for m in self.memories if m.get('status') == 'active']
        return active[:top_k]

    def get_all_memories(self) -> List[Dict]:
        return self.memories


class VMLLMClassifierBaseline:
    """Append-only storage + post-hoc LLM state classification.

    Memories are stored unconditionally (like Vector Memory). After all sessions
    complete, same-entity groups are sent to an LLM for state classification
    (current / outdated / historical). This probes: "Why not let an LLM figure
    out state at retrieval time instead of governance at insertion time?"
    """

    CLASSIFIER_PROMPT = """You are evaluating an LLM agent's memory store. Below are memories about the same topic. Classify each memory's lifecycle status.

Status must be exactly one of: "active", "historical", "archived"
- "active": This is the user's CURRENT state or preference
- "historical": Was true in the past, superseded but still relevant as context
- "archived": Clearly outdated and no longer relevant

Rules:
- At least one memory MUST be "active" (the current state)
- Memories directly contradicting the current state should be "historical" or "archived"
- Compatible supplementary memories can also be "active"

You MUST respond with ONLY this exact JSON structure, no markdown fences, no extra text:
{"classifications":[{"index":0,"status":"active","reason":"current preference"},{"index":1,"status":"historical","reason":"superseded"}]}"""

    def __init__(self):
        self.memories: List[Dict] = []
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))
        self._classified = False

    def add_session(self, session: str):
        extracted = self.extractor.extract(session)
        for mem in extracted:
            mem_dict = dict(mem.__dict__)
            mem_dict['status'] = 'active'
            self.memories.append(mem_dict)

    def _build_groups(self) -> Dict[str, List[int]]:
        """Group memory indices by (entity, memory_type)."""
        groups: Dict[str, List[int]] = {}
        for i, mem in enumerate(self.memories):
            key = f"{mem.get('entity', '')}|{mem.get('memory_type', '')}"
            if key not in groups:
                groups[key] = []
            groups[key].append(i)
        return groups

    def _classify_group(self, group_indices: List[int]) -> Dict[int, str]:
        """Call LLM to classify one entity group. Returns {index: status}."""

        memories_in_group = [
            {"index": i, "content": self.memories[i].get('content', '')}
            for i in group_indices
        ]

        # Skip single-memory groups — trivially active
        if len(memories_in_group) <= 1:
            return {group_indices[0]: 'active'}

        user_message = "Memories:\n" + json.dumps(memories_in_group, indent=2, ensure_ascii=False)

        # Load .env if available (consistent with LLMJudgeDetector / LLMExtractor)
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass

        api_key = os.environ.get('DEEPSEEK_API_KEY') or os.environ.get('LLM_JUDGE_API_KEY') or ''
        base_url = (os.environ.get('DEEPSEEK_BASE_URL')
                    or os.environ.get('LLM_JUDGE_BASE_URL')
                    or 'https://api.deepseek.com/v1')
        model = (os.environ.get('LLM_CLASSIFIER_MODEL')
                 or os.environ.get('LLM_JUDGE_MODEL')
                 or 'deepseek-chat')

        if not api_key:
            # Fallback: treat newest as active, rest as historical
            result = {}
            for idx in group_indices[:-1]:
                result[idx] = 'historical'
            result[group_indices[-1]] = 'active'
            return result

        try:
            import openai
            client = openai.OpenAI(api_key=api_key, base_url=base_url)
            response = client.chat.completions.create(
                model=model,
                max_tokens=500,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": self.CLASSIFIER_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            text = response.choices[0].message.content or ""
            # Strip markdown fences if present
            text = text.strip()
            if text.startswith("```"):
                parts = text.split("```")
                text = parts[1] if len(parts) >= 2 else text
                if text.startswith("json"):
                    text = text[4:]
            data = json.loads(text.strip())
        except Exception:
            # Fallback on any error: newest active, rest historical
            result = {}
            for idx in group_indices[:-1]:
                result[idx] = 'historical'
            result[group_indices[-1]] = 'active'
            return result

        # Parse response — LLM may return a dict with "classifications" key or a plain list
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get('classifications', [])
        else:
            items = []

        result = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            idx = item.get('index', -1)
            if idx < 0:
                continue
            raw_status = item.get('status') or item.get('state') or item.get('label') or 'historical'
            # Normalize: map common LLM outputs to our status vocabulary
            status_map = {
                'active': 'active', 'current': 'active', 'new': 'active',
                'historical': 'historical', 'old': 'historical', 'outdated': 'historical',
                'superseded': 'historical', 'past': 'historical',
                'archived': 'archived', 'irrelevant': 'archived', 'deprecated': 'archived',
            }
            status = status_map.get(raw_status.lower(), 'historical')
            result[idx] = status
        # Ensure all indices are covered — any not classified retains active status
        for idx in group_indices:
            if idx not in result:
                result[idx] = 'active'
        return result

    def _run_classification(self):
        """Classify all memories via LLM. Idempotent — runs at most once."""
        if self._classified:
            return
        groups = self._build_groups()
        for key, indices in groups.items():
            statuses = self._classify_group(indices)
            for idx, status in statuses.items():
                self.memories[idx]['status'] = status
        self._classified = True

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        self._run_classification()
        active = [m for m in self.memories if m.get('status') == 'active']
        return active[:top_k]

    def get_all_memories(self) -> List[Dict]:
        self._run_classification()
        return self.memories


class HSMCRMethod:
    """HSM-CR with full conflict resolution."""

    def __init__(self):
        from hsm_cr.memory_store import MemoryStoreConfig
        config = MemoryStoreConfig(path=tempfile.mkdtemp() + "/memory.json")
        self.store = MemoryStore(
            config=config,
            enable_conflict=True,
            enable_temporal=True
        )
        self.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))
        self.session_count = 0

    def add_session(self, session: str):
        memories = self.extractor.extract(session)
        for mem in memories:
            mem_dict = dict(mem.__dict__)
            mem_dict["added_at_session"] = self.session_count
            self.store.add_memory(mem_dict)
        self.session_count += 1

    def retrieve(self, query: str = "", top_k: int = 5) -> List[Dict]:
        return self.store.retrieve(query=query, top_k=top_k)

    def get_all_memories(self) -> List[Dict]:
        return self.store.all_memories()


class PABRunner:
    """Runs PAB benchmark with ground truth evaluation."""

    def __init__(self, scenarios_dir: Optional[Path] = None):
        self.scenarios = load_scenarios(scenarios_dir)
        self.results = {}

    def run_scenario(self, scenario: PABScenario, method_name: str, method) -> Dict:
        """Run a single scenario with a method and evaluate metrics."""

        # Process all sessions
        for session in scenario.sessions:
            method.add_session(session)

        # Get final memory state
        all_memories = method.get_all_memories()

        # Calculate metrics
        metrics = {}

        # MLA (Memory Lifecycle Accuracy)
        gt_list = [asdict(gt) for gt in scenario.ground_truth]
        mla = calculate_mla(all_memories, gt_list)
        metrics['MLA'] = mla

        # STT (State Transition Timeliness)
        stt = calculate_stt(all_memories, gt_list, len(scenario.sessions))
        metrics['STT'] = stt

        # NRR (No-Regret Rate)
        nrr = calculate_nrr(all_memories, scenario.sessions)
        metrics['NRR'] = nrr

        # CRA (Conflict Resolution Accuracy)
        cra = calculate_cra(all_memories, gt_list)
        metrics['CRA'] = cra

        # PCS (Persona Consistency Score)
        active_memories = [m for m in all_memories if m.get('status') == 'active']
        pcs = calculate_pcs(active_memories)
        metrics['PCS'] = pcs

        # P@5 (Precision at 5) - use last session as query
        if scenario.sessions:
            p_at_5 = calculate_p_at_5(method.retrieve(scenario.sessions[-1], top_k=5), scenario.sessions[-1])
            metrics['P@5'] = p_at_5

        # CRS (Continuity Retention Score)
        crs = calculate_crs(len(active_memories), len(scenario.sessions))
        metrics['CRS'] = crs

        return {
            'scenario': scenario.name,
            'category': scenario.category,
            'method': method_name,
            'metrics': metrics,
            'memory_counts': {
                'total': len(all_memories),
                'active': len(active_memories),
                'historical': len([m for m in all_memories if m.get('status') == 'historical']),
                'archived': len([m for m in all_memories if m.get('status') == 'archived']),
            }
        }

    def run_all(self) -> Dict:
        """Run all scenarios with all methods."""

        methods = {
            'Prompt-Only': lambda: PromptOnlyBaseline(window_size=3),
            'Vector Memory': lambda: VectorMemoryBaseline(),
            'Hierarchical Memory': lambda: HierarchicalMemoryBaseline(),
            'Latest-Wins': lambda: LatestWinsBaseline(),
            'VM+LLM': lambda: VMLLMClassifierBaseline(),
            'HSM-CR': lambda: HSMCRMethod(),
        }

        results = []

        for scenario in self.scenarios:
            print(f"\nRunning scenario: {scenario.name} ({scenario.category})")

            for method_name, method_factory in methods.items():
                print(f"  - {method_name}...", end=' ')
                method = method_factory()
                result = self.run_scenario(scenario, method_name, method)
                results.append(result)
                print("Done")

        self.results = results
        return self.aggregate_results()

    def aggregate_results(self) -> Dict:
        """Aggregate results by method and category."""

        aggregated = {}

        for result in self.results:
            method = result['method']
            category = result['category']

            if method not in aggregated:
                aggregated[method] = {
                    'overall': {},
                    'by_category': {}
                }

            if category not in aggregated[method]['by_category']:
                aggregated[method]['by_category'][category] = []

            aggregated[method]['by_category'][category].append(result)

        # Calculate averages
        for method in aggregated:
            all_results = []
            for category_results in aggregated[method]['by_category'].values():
                all_results.extend(category_results)

            # Average metrics across all scenarios
            aggregated[method]['overall'] = self._average_metrics(all_results)

            # Average metrics by category
            for category in aggregated[method]['by_category']:
                category_results = aggregated[method]['by_category'][category]
                aggregated[method]['by_category'][category] = self._average_metrics(category_results)

        return aggregated

    def _average_metrics(self, results: List[Dict]) -> Dict:
        """Calculate average metrics from a list of results."""

        if not results:
            return {}

        # Collect all metric values
        metric_values = {}
        for result in results:
            for metric_name, metric_value in result['metrics'].items():
                if metric_name not in metric_values:
                    metric_values[metric_name] = []

                # Handle dict metrics (MLA, CRA with P/R/F1)
                if isinstance(metric_value, dict):
                    for sub_key, sub_value in metric_value.items():
                        full_key = f"{metric_name}_{sub_key}"
                        if full_key not in metric_values:
                            metric_values[full_key] = []
                        metric_values[full_key].append(sub_value)
                else:
                    if metric_value is not None:
                        metric_values[metric_name].append(metric_value)

        # Calculate averages
        averages = {}
        for metric_name, values in metric_values.items():
            valid = [v for v in values if v is not None]
            if not valid:
                continue
            averages[metric_name] = sum(valid) / len(valid)

        return averages

    def save_results(self, output_path: Path):
        """Save results to JSON file."""

        output = {
            'scenario_stats': get_scenario_stats(self.scenarios),
            'detailed_results': self.results,
            'aggregated_results': self.aggregate_results()
        }

        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\nResults saved to {output_path}")


def main(argv=None):
    """Run PAB benchmark."""
    import argparse

    parser = argparse.ArgumentParser(description="Run PAB benchmark across the four HSM-CR baselines.")
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=None,
        help="Directory containing scenario YAML files. Defaults to benchmarks/pab/scenarios.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write results.json. Defaults to alongside this script.",
    )
    args = parser.parse_args(argv)

    print("=" * 60)
    print("PAB Benchmark - Ground Truth Evaluation")
    print("=" * 60)

    runner = PABRunner(scenarios_dir=args.scenarios_dir)

    print(f"\nLoaded {len(runner.scenarios)} scenarios")
    stats = get_scenario_stats(runner.scenarios)
    for category, count in stats['by_category'].items():
        print(f"  {category}: {count}")

    print("\nRunning benchmark...")
    aggregated = runner.run_all()

    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)

    for method, data in aggregated.items():
        print(f"\n{method}:")
        overall = data['overall']
        print(f"  MLA F1: {overall.get('MLA_f1', 0):.3f}")
        print(f"  CRA F1: {overall.get('CRA_f1', 0):.3f}")
        print(f"  PCS: {overall.get('PCS', 0):.1f}%")
        print(f"  STT: {overall.get('STT', 0):.2f} sessions")
        nrr_val = overall.get('NRR')
        if nrr_val is not None:
            print(f"  NRR: {nrr_val:.1f}%")
        else:
            print(f"  NRR: N/A")

    # Save results
    output_path = args.output if args.output else Path(__file__).parent / "results.json"
    runner.save_results(output_path)


if __name__ == "__main__":
    main()
