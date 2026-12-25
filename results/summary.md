# Classifier comparison — Banking77 (n=300)

| Metric | llm_text (claude-sonnet-4-6) | embed_logreg (MiniLM+LR, raw) | embed_logreg (MiniLM+LR, T=0.475) | decision_model (gemini-decision-2) |
| --- | --- | --- | --- | --- |
| N examples | 300 | 300 | 300 | 300 |
| Accuracy (95% CI) | 81.7% [77.0%–86.0%] | 90.3% [87.0%–93.7%] | 90.3% [87.0%–93.7%] | 81.0% [76.7%–85.3%] |
| Macro-F1 | 0.8073 | 0.8984 | 0.8984 | 0.8028 |
| ECE (10 bins) | 0.0376 | 0.2935 | 0.0371 | 0.0525 |
| AUROC (correctness) | 0.7539 | 0.9062 | 0.9219 | 0.8985 |
| Acc @ 80% coverage | 87.8% | 96.7% | 98.3% | 92.1% |
| Mean conf — correct | 0.872 | 0.643 | 0.927 | 0.913 |
| Mean conf — wrong | 0.728 | 0.304 | 0.599 | 0.647 |
| Cost per 1k | $2.4086 | $0.00 | $0.00 | $0.1336 |
| Latency p50 | 0.820s | 0.001s† | 0.001s† | 0.495s |
| Latency p95 | 1.345s | 0.001s† | 0.001s† | 0.766s |
| Latency max | 4.872s | 0.001s | 0.001s | 85.767s |
| Calls > 10s | 0 | 0 | 0 | 5 |

## Cost breakdown

| | llm_text (claude-sonnet-4-6) | decision_model (gemini-decision-2) |
| --- | --- | --- |
| Pricing (input) | $3.00/MTok | $0.10/MTok |
| Pricing (output) | $15.00/MTok | $0.00/MTok |
| Input tokens, 300 calls | 208,442 | 400,938 |
| Output tokens, 300 calls | 6,484 | 0 |
| Total cost, 300 calls | $0.7226 | $0.0401 |
| Cost per 1k calls | $2.4086 | $0.1336 |
| Cost ratio (Claude ÷ Gemini) | 18.0× | — |

> Claude `input_tokens` includes both cached and non-cached tokens; `cache_creation_input_tokens` and `cache_read_input_tokens` were not saved, so the flat-rate formula ($3.00/MTok input) is used. It matches the observed run cost of $0.7226.

## Statistical tests

**Accuracy — McNemar test (llm_text (claude-sonnet-4-6) vs decision_model (gemini-decision-2))**
b = 13 (Claude correct, Gemini wrong),  c = 11 (Gemini correct, Claude wrong),  z = 0.20,  p = 0.8383 → not significant (p ≥ 0.05)
Paired-bootstrap Δacc = +0.7% [-2.7%, +4.0%] (95% CI)

**AUROC — paired bootstrap (llm_text (claude-sonnet-4-6) vs decision_model (gemini-decision-2))**
Δ = -0.1446  [-0.2221, -0.0707] (95% CI) → significant

**Acc @ 80% coverage — paired bootstrap (llm_text (claude-sonnet-4-6) vs decision_model (gemini-decision-2))**
Δ = -4.2%  [-7.2%, -0.9%] (95% CI) → significant


## Notes

† embed_logreg latency is batch-amortised (batch total ÷ n across 300 examples). p50/p95 are not meaningful per-query figures. Latency p50/p95 use numpy linear-interpolation percentile throughout.

Acc @ 80% coverage uses expected accuracy under uniform random tie-breaking at the boundary confidence, so values are independent of sort order.
