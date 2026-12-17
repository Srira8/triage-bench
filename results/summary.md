# Classifier comparison — Banking77 (n=300)

| Metric | llm_text (claude-sonnet-4-6) | embed_logreg (MiniLM+LR, raw) | embed_logreg (MiniLM+LR, T=0.475) |
| --- | --- | --- | --- |
| N examples | 300 | 300 | 300 |
| Accuracy (95% CI) | 81.7% [77.0%–86.0%] | 90.3% [87.0%–93.7%] | 90.3% [87.0%–93.7%] |
| Macro-F1 | 0.8073 | 0.8984 | 0.8984 |
| ECE (10 bins) | 0.0376 | 0.2935 | 0.0371 |
| AUROC (correctness) | 0.7539 | 0.9062 | 0.9219 |
| Acc @ 80% coverage | 88.3% | 96.7% | 98.3% |
| Mean conf — correct | 0.872 | 0.643 | 0.927 |
| Mean conf — wrong | 0.728 | 0.304 | 0.599 |
| Cost per 1k | $2.4086 | $0.00 | $0.00 |
| Latency p50 | 0.821s | 0.001s | 0.001s |
| Latency p95 | 1.350s | 0.001s | 0.001s |

> **Gap significance:** 95% bootstrap CIs for **llm_text (claude-sonnet-4-6)** and **embed_logreg (MiniLM+LR, T=0.475)** do **not** overlap — gap is statistically significant.
