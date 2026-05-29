# Ablation Study Results

This document contains the results of the ablation study, measuring the contribution of each HSM-CR module on the full PAB v2 scenario set.

## Setup

- Scenarios: 20 (full PAB v2)
- Variants: HSM-CR full, no conflict resolution, no temporal scoring, no forgetting
- Metrics: simplified percentage metrics used for internal HSM-CR ablation

## Aggregated Results

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 90.0% | 90.0% | 23.8% | 49.0% |
| −Conflict | 74.3% | 74.3% | 21.2% | 55.3% |
| −Temporal | 90.0% | 90.0% | 23.8% | 49.0% |
| −Forgetting | 90.0% | 90.0% | 23.8% | 49.0% |

## Per-Scenario Results

### Education Update Fact Change

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 50.0% |
| −Conflict | 100.0% | 100.0% | 0.0% | 50.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 50.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 50.0% |

### Job Change Fact Update

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 25.0% | 100.0% |
| −Conflict | 100.0% | 100.0% | 25.0% | 100.0% |
| −Temporal | 100.0% | 100.0% | 25.0% | 100.0% |
| −Forgetting | 100.0% | 100.0% | 25.0% | 100.0% |

### Location Change Fact Update

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 50.0% |
| −Conflict | 66.7% | 66.7% | 0.0% | 75.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 50.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 50.0% |

### Relationship Status Fact Update

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 75.0% |
| −Conflict | 100.0% | 100.0% | 0.0% | 75.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 75.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 75.0% |

### Tech Stack Migration Fact Update

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 100.0% | 75.0% |
| −Conflict | 100.0% | 100.0% | 100.0% | 75.0% |
| −Temporal | 100.0% | 100.0% | 100.0% | 75.0% |
| −Forgetting | 100.0% | 100.0% | 100.0% | 75.0% |

### Backend to Full-stack Goal Evolution

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 66.7% | 60.0% |
| −Conflict | 100.0% | 100.0% | 66.7% | 60.0% |
| −Temporal | 100.0% | 100.0% | 66.7% | 60.0% |
| −Forgetting | 100.0% | 100.0% | 66.7% | 60.0% |

### Freelance to Full-time Goal Evolution

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 33.3% | 60.0% |
| −Conflict | 100.0% | 100.0% | 33.3% | 60.0% |
| −Temporal | 100.0% | 100.0% | 33.3% | 60.0% |
| −Forgetting | 100.0% | 100.0% | 33.3% | 60.0% |

### PhD to Startup Goal Evolution

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 40.0% | 100.0% |
| −Conflict | 93.3% | 93.3% | 40.0% | 100.0% |
| −Temporal | 100.0% | 100.0% | 40.0% | 100.0% |
| −Forgetting | 100.0% | 100.0% | 40.0% | 100.0% |

### Research to Industry Goal Evolution

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 40.0% | 100.0% |
| −Conflict | 100.0% | 100.0% | 40.0% | 100.0% |
| −Temporal | 100.0% | 100.0% | 40.0% | 100.0% |
| −Forgetting | 100.0% | 100.0% | 40.0% | 100.0% |

### SMB to Enterprise Goal Evolution

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 50.0% | 40.0% |
| −Conflict | 100.0% | 100.0% | 50.0% | 40.0% |
| −Temporal | 100.0% | 100.0% | 50.0% | 40.0% |
| −Forgetting | 100.0% | 100.0% | 50.0% | 40.0% |

### Career Journey Evolution (80 rounds)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 20.0% | 57.3% |
| −Conflict | 100.0% | 100.0% | 20.0% | 57.3% |
| −Temporal | 100.0% | 100.0% | 20.0% | 57.3% |
| −Forgetting | 100.0% | 100.0% | 20.0% | 57.3% |

### Learning Path Evolution (60 rounds)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 60.7% |
| −Conflict | 99.9% | 99.9% | 0.0% | 62.3% |
| −Temporal | 100.0% | 100.0% | 0.0% | 60.7% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 60.7% |

### Project Evolution Journey (100 rounds)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 0.0% | 0.0% | 0.0% | 0.0% |
| −Conflict | 0.0% | 0.0% | 0.0% | 0.0% |
| −Temporal | 0.0% | 0.0% | 0.0% | 0.0% |
| −Forgetting | 0.0% | 0.0% | 0.0% | 0.0% |

### Skill Development Journey (70 rounds)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 0.0% | 0.0% | 0.0% | 0.0% |
| −Conflict | 0.0% | 0.0% | 0.0% | 0.0% |
| −Temporal | 0.0% | 0.0% | 0.0% | 0.0% |
| −Forgetting | 0.0% | 0.0% | 0.0% | 0.0% |

### Startup Growth Journey (90 rounds)

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 31.4% |
| −Conflict | 100.0% | 100.0% | 0.0% | 31.4% |
| −Temporal | 100.0% | 100.0% | 0.0% | 31.4% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 31.4% |

### Java to Rust Preference Shift

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 40.0% |
| −Conflict | 66.7% | 66.7% | 0.0% | 60.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 40.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 40.0% |

### PostgreSQL to MongoDB Preference Shift

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 20.0% |
| −Conflict | 40.0% | 40.0% | 0.0% | 40.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 20.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 20.0% |

### REST to GraphQL Preference Shift

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 100.0% | 20.0% |
| −Conflict | 40.0% | 40.0% | 50.0% | 40.0% |
| −Temporal | 100.0% | 100.0% | 100.0% | 20.0% |
| −Forgetting | 100.0% | 100.0% | 100.0% | 20.0% |

### React to Vue.js Preference Shift

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 20.0% |
| −Conflict | 40.0% | 40.0% | 0.0% | 40.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 20.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 20.0% |

### TypeScript to Java Preference Shift

| Variant | IRA | PCS | P@5 | CRS |
|---------|-----|-----|-----|-----|
| HSM-CR (full) | 100.0% | 100.0% | 0.0% | 20.0% |
| −Conflict | 40.0% | 40.0% | 0.0% | 40.0% |
| −Temporal | 100.0% | 100.0% | 0.0% | 20.0% |
| −Forgetting | 100.0% | 100.0% | 0.0% | 20.0% |

## Key Findings

- **Conflict Resolution** contributes **+15.7%** to IRA
- **Temporal Scoring** contributes **+0.0%** to IRA in this full-scenario simplified metric
- **Forgetting** has no measurable effect on P@5 or CRS within the short PAB v2 scenario horizon
