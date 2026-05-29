# Extractor Coverage Comparison on PAB v2

Scenarios: 20 | Ground-truth items: 61

## Results

| Extractor | Covered | Total | Rate | Time |
|-----------|---------|-------|------|------|
| rule | 45 | 61 | 73.8% | <1s |
| llm | 61 | 61 | 100.0% | 93s |

**Improvement:** LLM extractor covers +16 more ground-truth items than rule-based (+26.2%), achieving perfect 100% coverage.

## Implication

With LLM extraction, the GT-MLA-F1 ceiling rises from 73.8% to 100% — the governance pipeline can now operate on all ground-truth transitions instead of missing 26.2% upstream.
