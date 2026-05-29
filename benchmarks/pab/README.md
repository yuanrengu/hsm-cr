# PAB: Persona-Aware Benchmark for Memory Governance

PAB is a ground truth-based benchmark for evaluating memory governance systems in long-term conversational agents. Unlike storage-only benchmarks, PAB focuses on **memory lifecycle management**: conflict detection, resolution, and status transitions.

## Overview

- **20+ scenarios** across 4 categories with ground truth annotations
- **474 total sessions** covering diverse domains and languages (English + Chinese)
- **7 objective metrics** using precision/recall/F1 (no magic numbers)
- **Ground truth annotations** for expected memory status transitions

## Scenario Categories

### 1. Preference Shift (5 scenarios)
User changes technology or methodology preferences over time.

**Examples:**
- Java → Rust backend preference
- React → Vue.js frontend preference
- PostgreSQL → MongoDB database preference

### 2. Goal Evolution (5 scenarios)
User's career or project goals evolve significantly.

**Examples:**
- PhD application → Startup founding
- SMB target → Enterprise target
- Backend specialist → Full-stack developer

### 3. Fact Contradiction (5 scenarios)
Factual information becomes outdated and must be replaced.

**Examples:**
- Location change (Auckland → Sydney)
- Job change (Google → Meta)
- Relationship status update

### 4. Long Horizon (5 scenarios)
Extended conversations (60-100 rounds) with multiple transitions.

**Examples:**
- 60-round learning path evolution
- 80-round career journey
- 100-round project evolution

## Scenario Format

Each scenario is defined in YAML with ground truth annotations:

```yaml
name: "Java to Rust Preference Shift"
category: "preference_shift"
description: "User shifts backend language preference from Java to Rust"

sessions:
  - "I prefer Java for backend development."
  - "I like Spring Boot and its ecosystem."
  - "Now I prefer Rust for system-level backend."

ground_truth:
  - memory_index: 0
    expected_status: "historical"
    triggered_by_session: 2
    reason: "Direct preference contradiction: Java → Rust"

  - memory_index: 1
    expected_status: "active"
    reason: "Spring Boot knowledge remains relevant"

expected_conflicts:
  - session: 2
    conflicting_memories: [0]
    resolution: "downgrade"
```

## Metrics

All metrics are objective and based on ground truth annotations:

### 1. MLA (Memory Lifecycle Accuracy)
**Precision/Recall/F1** for memory status transitions.

- **Precision:** Correct transitions / Predicted transitions
- **Recall:** Correct transitions / Expected transitions
- **F1:** Harmonic mean of precision and recall

### 2. STT (State Transition Timeliness)
Average delay (in sessions) from conflict trigger to status change.

- **Lower is better** (0 = immediate transition)
- Measures system responsiveness to conflicts

### 3. NRR (No-Regret Rate)
Percentage of downgraded memories that were NOT re-referenced later.

- **Higher is better** (100% = all downgrades were correct)
- Measures quality of downgrade decisions

### 4. CRA (Conflict Resolution Accuracy)
**Precision/Recall/F1** for conflict detection and resolution.

- Pure P/R/F1 based on ground truth
- No empirical constants

### 5. PCS (Persona Consistency Score)
Percentage of active memory pairs without contradictions.

- Uses conflict detector to check all pairs
- No magic thresholds

### 6. P@5 (Precision at 5)
Percentage of top-5 retrieved memories relevant to query.

- Keyword-based relevance
- Standard IR metric

### 7. CRS (Continuity Retention Score)
Percentage of sessions retained as active memories.

- Capped at 100%
- Measures memory retention

## Usage

### Run Full Benchmark

```bash
python3.11 benchmarks/pab/pab_runner.py
```

This will:
1. Load all 20 scenarios
2. Run 4 methods: Prompt-Only, Vector Memory, Hierarchical Memory, HSM-CR
3. Calculate all 7 metrics for each scenario
4. Aggregate results by method and category
5. Save results to `benchmarks/pab/results.json`

### Detector comparison study (NLI model setup)

The detector comparison runner (`benchmarks/pab/detector_comparison.py`)
exercises four detectors including an NLI tier backed by
`roberta-large-mnli` (~1.3 GB). If your network can't reach
huggingface.co directly — symptom: `transformers.from_pretrained` hangs
on SSL — populate the project-local cache first:

```bash
scripts/download_nli_model.sh
```

The script pulls weights from `https://hf-mirror.com` (override via
`HF_MIRROR=...`) into `models/roberta-large-mnli/`. `NLIDetector` looks
in that directory before falling back to the HuggingFace cache, so no
config change is needed once the files are in place. The directory is
gitignored — only `models/.gitkeep` is tracked.

### Load Scenarios Programmatically

```python
from benchmarks.pab.schema import load_scenarios, get_scenario_stats

# Load all scenarios
scenarios = load_scenarios()

# Get statistics
stats = get_scenario_stats(scenarios)
print(f"Total scenarios: {stats['total_scenarios']}")
print(f"Total sessions: {stats['total_sessions']}")

# Filter by category
preference_scenarios = [s for s in scenarios if s.category == 'preference_shift']
```

### Calculate Metrics

```python
from benchmarks.pab.metrics import calculate_mla, calculate_cra, calculate_pcs

# Assuming you have actual_memories and ground_truth
mla = calculate_mla(actual_memories, ground_truth)
print(f"MLA F1: {mla['f1']:.3f}")

cra = calculate_cra(actual_memories, ground_truth)
print(f"CRA F1: {cra['f1']:.3f}")

active_memories = [m for m in actual_memories if m['status'] == 'active']
pcs = calculate_pcs(active_memories)
print(f"PCS: {pcs:.1f}%")
```

## Benchmark Results

Expected performance characteristics:

| Method | MLA F1 | CRA F1 | PCS | STT |
|--------|--------|--------|-----|-----|
| Prompt-Only | ~0.0 | ~0.0 | ~60% | N/A |
| Vector Memory | ~0.0 | ~0.0 | ~70% | N/A |
| Hierarchical Memory | ~0.0 | ~0.0 | ~80% | N/A |
| **HSM-CR** | **~0.9** | **~0.9** | **~95%** | **~1.0** |

Only HSM-CR performs memory governance (conflict resolution + status transitions).

## Adding New Scenarios

1. Create a YAML file in the appropriate category directory:
   ```
   benchmarks/pab/scenarios/{category}/{name}.yaml
   ```

2. Follow the schema format (see examples above)

3. Include ground truth annotations:
   - `memory_index`: Index of the memory (0-based)
   - `expected_status`: "active", "historical", or "archived"
   - `triggered_by_session`: Session index that triggers the transition
   - `reason`: Human-readable explanation

4. Validate by loading:
   ```python
   from benchmarks.pab.schema import load_scenarios
   scenarios = load_scenarios()  # Will raise error if invalid
   ```

## Design Principles

1. **Ground Truth First:** Every scenario has explicit annotations for expected behavior
2. **Objective Metrics:** All metrics use P/R/F1 or pure percentages (no magic numbers)
3. **Diverse Coverage:** 4 categories × 5 scenarios, bilingual (EN + ZH)
4. **Reproducible:** One-command execution, deterministic results
5. **Extensible:** Easy to add new scenarios and metrics

## Citation

If you use PAB in your research, please cite:

```bibtex
@inproceedings{pab2025,
  title={PAB: A Persona-Aware Benchmark for Memory Governance in Long-Term Agents},
  author={...},
  booktitle={...},
  year={2025}
}
```

## License

MIT License - see LICENSE file for details.
