# HSM-CR: Conflict-Aware Lifecycle Governance for Hierarchical Symbolic Memory in Persistent LLM Agents

**A memory governance framework for persistent LLM-based agents. Not just storing memories — governing how they evolve.**

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b.svg)](paper/hsm_cr_draft.md)

---

## Overview

Most agent memory systems focus on **retention and retrieval**. HSM-CR focuses on **memory governance** — detecting contradictions, resolving conflicts, decaying stale state, and managing the lifecycle of stored memories.

When a user says *"I want to apply for a PhD"* and later says *"I want to start a company"*, a naive memory system stores both without resolution, leading to inconsistent agent behavior. HSM-CR detects the conflict, downgrades the outdated memory to `historical`, and maintains a consistent user model.

### Paradigm Shift

```
Traditional:  Input → Store → Retrieve           (passive accumulation)
HSM-CR:       Input → Symbolize → Compare → Conflict Resolve → Temporal Score → Update → Retrieve
```

HSM-CR transforms persistent memory from static recall infrastructure into **dynamic memory evolution**.

---

## Architecture

![HSM-CR Framework](paper/figures/HSM-CR.png)

HSM-CR couples four components into a single update pipeline:

| Component | Role |
|-----------|------|
| **Hierarchy (L0→L3)** | Progressively abstracts raw interactions → atomic records → episodes → persona |
| **Conflict Resolution** | Four-status lifecycle (`active`/`historical`/`archived`/`forgotten`) with replace, downgrade, coexist policies |
| **Temporal Scoring** | Unified salience score $S(m) = \alpha I + \beta C + \gamma R + \delta F$ drives both conflict arbitration and adaptive forgetting |
| **Pluggable Detectors** | Rule, Embedding, NLI, LLM-as-Judge — with a no-API routed cascade (`HybridRouterDetector`) achieving 100% recall |

---

## Key Results on PAB v2

The **Persistent Agent Benchmark (PAB v2)** is a 20-scenario, 474-turn benchmark with 61 ground-truth annotations on expected memory-state transitions.

### Headline Comparison (Table 4)

| Method | PCS ↑ | STT ↓ | P@5 ↑ | CRS ↑ | NRR ↑ | GT-MLA-F1 ↑ | GT-CRA-F1 ↑ |
|--------|-------|-------|-------|-------|-------|----------|----------|
| Prompt-Only | 81.7% | 9.45 | 78.3% | 49.7% | N/A | 0.000 | 0.000 |
| Vector Memory | 83.6% | 14.03 | 80.5% | 100.0% | N/A | 0.000 | 0.000 |
| Hierarchical Memory | 69.2% | 9.35 | 70.4% | 55.3% | N/A | 0.000 | 0.000 |
| Latest-Wins | 100.0% | 1.10 | 66.0% | 26.7% | 35.8% | 0.360 | 0.560 |
| VM+LLM Classifier | 100.0% | 1.17† | 67.0% | 31.0% | 40.8% | 0.362† | 0.496† |
| **HSM-CR** | **100.0%** | **8.90** | **71.2%** | **49.0%** | **70.0%** | **0.217** | **0.250** |

> **Counterintuitive finding:** Hierarchical Memory (69.2% PCS) scores *worse* than Vector Memory (83.6%) — layering without governance surfaces more contradictory pairs without resolving them.
>
> Storage-only baselines (Prompt-Only, Vector Memory, Hierarchical Memory) score zero on governance metrics (GT-MLA-F1, GT-CRA-F1) by construction — their update operator is set union (∪), incapable of marking any memory state transition. Latest-Wins and VM+LLM produce state transitions and score on governance metrics, but at the cost of high regret: NRR of 35.8% and 40.8% means the majority of downgraded memories were later re-referenced. HSM-CR is the only deterministic online governance system achieving 100% PCS with substantially higher NRR (70.0%) — when it downgrades a memory, it is correct most of the time. † VM+LLM is an offline baseline with full-conversation knowledge; its governance metrics represent upper-bound diagnostics rather than directly comparable online results.

### Ablation Study (Table 5)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | **90.0%** | **90.0%** | **23.8%** | 49.0% |
| − Conflict Resolution | 74.3% | 74.3% | 21.2% | **55.3%** |
| − Temporal Scoring | **90.0%** | **90.0%** | **23.8%** | 49.0% |
| − Adaptive Forgetting | **90.0%** | **90.0%** | **23.8%** | 49.0% |

Conflict resolution contributes **+15.7 percentage points** of IRA gain on the full 20-scenario PAB v2 ablation — the dominant module.

### Detector Comparison (Table 6)

1601 same-slot memory pairs on PAB v2:

| Detector | Precision | Recall | F1 | Latency p50 |
|----------|-----------|--------|-----|-------------|
| Rule | **1.000** | 0.400 | 0.571 | <1 ms |
| Embedding | 0.010 | 0.700 | 0.019 | <1 ms |
| NLI | 0.029 | 0.950 | 0.056 | 94 ms |
| LLM-Judge | 0.286 | 0.800 | 0.421 | 97 ms |
| **Hybrid Router** | 0.030 | **1.000** | 0.059 | 97 ms |

Five structurally distinct failure modes documented — no single detector covers the space. The reported routed cascade reaches 100% recall with zero API calls; LLM-Judge is evaluated separately.

### Long-Horizon (150 Turns)

HSM-CR sustains **100% Persona Consistency Score** across 150 conversational turns with 6 injected conflicts. Storage-only baselines grow linearly with no governance signal. Active pool growth is bounded with visible plateaus at conflict-injection points.

### θ Sensitivity Analysis

Two complementary studies confirm the default state-transition threshold θ = 0.10 sits in a wide robust region. A synthetic arbitration grid shows clean phase transition at Δ = θ; a PAB sweep shows GT-CRA-F1 and PCS flat across θ ∈ [0, 0.5].

### LoCoMo τ Forgetting Sweep (§5.5)

On LoCoMo's 272 real timestamped sessions (2,541 memories, 6–24 month spans), the default $\tau_\text{forget}=0.20$ forgets only 29 memories (1.1%), all at least 90 days old — confirming the forgetting mechanism is conservative but active on older low-salience records.

### LoCoMo Controlled Conflict Injection (§5.6)

A $2 \times 2$ injection design (20 conflict + 10 non-conflict pairs) achieves **100% sensitivity and 100% specificity** on real temporal data. Resolution respects confidence-driven arbitration: 10 downgrades when scores are close, 10 ignores when the older memory is substantially more confident — ruling out a concealed "newer-wins" heuristic.

---

## Project Structure

```
hsm-cr/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
│
├── hsm_cr/                            # Core framework
│   ├── __init__.py
│   ├── config.py                      # Centralized hyperparameters (HSMConfig)
│   ├── symbolic_extractor.py          # L0→L1: Rule-based & LLM extraction
│   ├── conflict_resolver.py           # Conflict detection + 4-action update policy
│   ├── temporal_scorer.py             # Time-aware salience: I, C, R, F
│   ├── episodic_memory.py             # L2 episodes & L3 persona aggregation
│   └── memory_store.py                # Persistent store with lifecycle management
│
├── benchmarks/                        # Reproducible experiments
│   ├── pab/
│   │   ├── README.md                  # PAB schema & ground-truth spec
│   │   ├── schema.py                  # YAML scenario loader
│   │   ├── metrics.py                 # MLA, STT, NRR, CRA, PCS computation
│   │   ├── pab_runner.py              # → Table 4 (headline)
│   │   ├── detector_comparison.py     # → Table 6 (detectors + hybrid router)
│   │   └── scenarios/                 # 20 YAML scenarios
│   │       ├── preference_shift/      #   5 scenarios: Java→Rust, React→Vue, etc.
│   │       ├── goal_evolution/        #   5 scenarios: PhD→Startup, SMB→Enterprise, etc.
│   │       ├── fact_contradiction/    #   5 scenarios: Location, Job, Education, etc.
│   │       └── long_horizon/          #   5 scenarios: 60–100 turns each
│   ├── locomo/
│   │   ├── adapter.py                 # LoCoMo data loader
│   │   ├── tau_sensitivity_runner.py  # → τ forgetting sweep (§5.5)
│   │   └── full_pipeline_runner.py    # → LoCoMo conflict injection (§5.6)
│   ├── ablation_runner.py             # → Table 5 (ablation)
│   ├── long_horizon_runner.py         # → Table 7 + Figures 3–5 (150-turn)
│   ├── theta_sensitivity_runner.py    # → θ sweep (Study A & B)
│   ├── extractor_comparison.py        # Symbolic extractor comparison
│   ├── plot_long_horizon.py           # Active pool / PCS / status distribution plots
│   ├── plot_theta_sensitivity.py      # Arbitration grid + CRA/PCS vs θ plots
│   ├── plot_tau_sensitivity.py        # Forgetting curve / score distribution plots
│   └── scenarios/
│       └── long_horizon_scenario.py   # Synthetic 150-turn conversation generator
│
├── tests/                             # Unit tests (8 files)
│   ├── test_extractor.py
│   ├── test_conflict_resolver.py
│   ├── test_temporal_scorer.py
│   ├── test_episodic_memory.py
│   ├── test_memory_store.py
│   ├── test_detector_comparison.py
│   ├── test_runners_smoke.py
│   └── test_locomo_adapter.py
│
├── scripts/
│   └── download_nli_model.sh          # Populate models/roberta-large-mnli/
│
├── data/
│   └── locomo10.json                  # LoCoMo dataset sample (10 conversations)
│
└── paper/                             # Research artifacts
    ├── figures/
    │   ├── HSM-CR.png                 # Framework diagram
    │   ├── active_pool_size.png       # Long-horizon active pool vs round
    │   ├── persona_consistency.png    # Long-horizon PCS vs round
    │   ├── memory_status_distribution.png  # Stacked area: active/historical/archived
    │   ├── theta_arbitration_grid.png # Synthetic arbitration heatmap
    │   ├── theta_vs_cra_pcs.png       # θ sensitivity sweep
    │   ├── tau_forgetting_curve.png   # Forgetting curve vs τ
    │   ├── tau_score_distribution.png # Score distribution by status
    │   ├── tau_status_by_age.png      # Status distribution by memory age
    │   └── architecture.mmd           # Mermaid source for framework diagram
    └── experiments/
        ├── pab_main_results.json      # Table 4 raw data
        ├── ablation_results.md        # Table 5
        ├── conflict_detector_comparison.md   # Table 6 protocol + FP/FN log
        ├── conflict_detector_comparison_data.json
        ├── long_horizon_results.md    # Table 7 + full traces
        ├── long_horizon_data.json
        ├── theta_sensitivity_results.md     # θ sweep Study A & B
        ├── theta_sensitivity_data.json
        ├── tau_sensitivity_results.md       # τ forgetting sweep
        ├── tau_sensitivity_data.json
        ├── locomo_conflict_injection_results.md  # LoCoMo injection (§5.6)
        ├── locomo_conflict_injection_data.json
        ├── extractor_comparison.md          # Extractor comparison
        └── extractor_comparison.json
```

---

## Quick Start

```bash
# Install core framework (Python 3.10+, zero required deps)
pip install -e .

# Run the headline benchmark (Table 4)
python3.11 benchmarks/pab/pab_runner.py

# Run all experiments (Tables 4–7, Figures 3–7)
python3.11 benchmarks/pab/pab_runner.py          # Table 4
python3.11 benchmarks/ablation_runner.py          # Table 5
python3.11 benchmarks/pab/detector_comparison.py --with-llm  # Table 6; requires LLM_JUDGE_API_KEY
python3.11 benchmarks/long_horizon_runner.py      # Table 7
python3.11 benchmarks/plot_long_horizon.py        # Figures 3–5
python3.11 benchmarks/theta_sensitivity_runner.py # θ sweep
python3.11 benchmarks/plot_theta_sensitivity.py   # Figures 6–7

# LoCoMo experiments (§5.5–§5.6)
python3.11 -m benchmarks.locomo.tau_sensitivity_runner   # τ forgetting sweep (Figure 8, Table 8)
python3.11 -m benchmarks.locomo.full_pipeline_runner      # Controlled conflict injection (§5.6)

# Run tests
pytest tests/ -v
```

### Optional Dependencies

```bash
pip install -e .[llm]        # Anthropic SDK — LLM-based extraction & LLM-as-judge detector
pip install -e .[embedding]  # sentence-transformers — embedding-based conflict detection
pip install -e .[nli]        # transformers + torch — NLI-based detection (roberta-large-mnli)
pip install -e .[all]        # All of the above
pip install -e .[dev]        # pytest for development
```

For NLI experiments, download the model first:
```bash
bash scripts/download_nli_model.sh    # → models/roberta-large-mnli/ (1.3 GB)
```

---

## Configuration

All hyperparameters are in `hsm_cr/config.py`:

```python
from hsm_cr import HSMConfig

config = HSMConfig()

# Salience score weights (sum to 1)
config.scorer.alpha = 0.35        # Importance
config.scorer.beta = 0.30         # Confidence
config.scorer.gamma = 0.25        # Recency
config.scorer.delta = 0.10        # Frequency

# Temporal decay (half-life ≈ 14 days)
config.scorer.decay_lambda = 0.05

# Governance thresholds
config.conflict.state_transition_threshold = 0.10   # θ
config.conflict.forgetting_threshold = 0.20         # τ_forget

# Detector selection
config.conflict.detector = "rule"   # rule | embedding | nli | llm_judge | hybrid_router
```

---

## Figures

### Long-Horizon Experiment (150 Turns)

| Active Pool Size | Persona Consistency | Status Distribution |
|:---:|:---:|:---:|
| ![Active Pool](paper/figures/active_pool_size.png) | ![PCS](paper/figures/persona_consistency.png) | ![Status](paper/figures/memory_status_distribution.png) |

HSM-CR's active pool plateaus at conflict-injection points; storage-only baselines grow linearly. PCS holds at 100% throughout.

### θ Sensitivity Analysis

| Arbitration Grid | PAB Sweep |
|:---:|:---:|
| ![Arbitration Grid](paper/figures/theta_arbitration_grid.png) | ![θ Sweep](paper/figures/theta_vs_cra_pcs.png) |

Left: Replace-fraction across the θ × Δ grid — sharp phase transition at Δ = θ. Right: GT-CRA-F1 and PCS flat across θ ∈ [0, 0.5] on PAB v2.

---

## Research Paper

**HSM-CR: Conflict-Aware Lifecycle Governance for Hierarchical Symbolic Memory in Persistent LLM Agents**

- arXiv: coming soon

---

## Metrics Reference

| Metric | Definition |
|--------|-----------|
| **CRA** | Conflict Resolution Accuracy — fraction of conflicts correctly resolved against ground truth |
| **PCS** | Persona Consistency Score — fraction of same-slot pairs with no contradiction in active pool |
| **P@5** | Precision at top-5 retrieval |
| **CRS** | Continuity Retention Score — fraction of turns retained as active memories (capped at 100%) |
| **MLA** | Memory Lifecycle Accuracy — Precision/Recall/F1 of expected state transitions |
| **STT** | State Transition Timeliness — average delay (turns) from conflict trigger to state transition |

---

## Contributing

See `paper/hsm_cr_draft.md` §7 for planned future work:
- **F1. Graph-native memory representation** for richer lineage and causal memory structures.
- **F2. Multi-agent shared memory governance** for distributed agent collaboration.
- **F3. Memory governance OS** for treating memory as a managed system resource.
- **F4. Human-annotated forgetting benchmarks** to validate when stale memories should be demoted.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
