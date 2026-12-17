# triage-bench

A minimal benchmark comparing a zero-shot LLM classifier with a locally trained
embedding + logistic regression classifier on the
[Banking77](https://huggingface.co/datasets/PolyAI/banking77) intent-classification task.

---

## Problem statement

Banking77 contains customer-support messages labelled with one of 77 fine-grained
banking intents (e.g. `card_arrival`, `exchange_via_app`, `top_up_by_bank_transfer_charge`).
This project evaluates two approaches on a stratified 300-example held-out test set sampled
from the Banking77 test split:

- **Zero-shot LLM** — `claude-sonnet-4-6` is shown all 77 label names in the system prompt
  and asked to return `{"label": "...", "confidence": 0–1}` with no labelled examples.
- **Embedding + LogisticRegression** — `all-MiniLM-L6-v2` sentence embeddings fed into a
  scikit-learn `LogisticRegression` trained on 8,002 examples (80% of the Banking77 train
  split), with temperature calibration fitted on the remaining 2,001 validation examples.

The goal is to surface the accuracy, calibration, and cost trade-offs so an engineering team
can make an informed decision about which approach to deploy for a customer-support router.

---

## Reproducing the results

**Requirements:** Python ≥ 3.10, [uv](https://github.com/astral-sh/uv).

```bash
# 1. Create venv and install all dependencies
make setup

# 2. Download Banking77, sample 300 stratified test examples, save data/test.jsonl
#    (~30 s; requires a HuggingFace internet connection)
make run

# 3. Run the LLM classifier
#    (~5 min for 300 API calls; ~$0.72 at claude-sonnet-4-6 rates)
ANTHROPIC_API_KEY=<your-key> make run-llm

# 4. Run the embedding + LR classifier (raw + temperature-calibrated outputs)
#    (~30 s on CPU; $0.00)
make run-embed

# 5. Compute all metrics, write results/summary.md and results/reliability.png
make evaluate

# 6. Run unit tests
make test
```

The LLM model can be overridden with `ANTHROPIC_MODEL=<model-id>`.
Results are written to `results/`.

---

## Results

> **Latency note for `embed_logreg`:** `latency_s` is the *amortised* per-example time
> from a single batched inference over all 300 test examples (sentence embedding + logistic
> regression forward pass), divided by 300. It **does** include the sentence-embedding step.
> It is **not** representative of single-example serving latency; a real production endpoint
> would incur higher per-request overhead depending on batching strategy and hardware.

<!-- table copied from results/summary.md, which is written by make evaluate -->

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

> 95% bootstrap CIs for **llm_text (claude-sonnet-4-6)** and **embed_logreg (MiniLM+LR, T=0.475)** do **not** overlap — gap is statistically significant.

**Reliability diagram** (bin accuracy vs mean confidence; diagonal = perfect calibration;
bar chart shows the confidence distribution per bin):

![Reliability diagram](results/reliability.png)

---

## Findings

- **The trained classifier beats the zero-shot LLM by 8.6 percentage points** (90.3% vs
  81.7%; non-overlapping 95% bootstrap CIs). It costs $0.00 per 1k examples vs $2.41 and
  has an amortised batch latency of 0.001 s p50 vs 0.821 s p50 for the LLM — though the
  embed latency figure reflects batched inference only and should not be taken as a
  single-request serving guarantee.

- **Temperature scaling (T = 0.475) corrects the raw classifier's underconfidence.**
  The raw LR's ECE is 0.2935 — it spreads probability too flatly across 77 classes.
  Scaling with T < 1 sharpens the distribution; ECE drops to 0.0371, comparable to the LLM's
  0.0376. Accuracy is unchanged (temperature never alters the argmax).

- **The LLM's confidence is calibrated on average but is a weaker signal for auto-routing.**
  Its AUROC for predicting correctness is 0.754 vs 0.922 for the calibrated local model,
  and its accuracy at 80% coverage is 88.3% vs 98.3%. Routing only the most-confident
  LLM predictions to automation while escalating the rest would leave a substantial fraction
  of wrong answers in the auto-routed set; treat LLM confidence scores with care in
  threshold-based routing.

---

## Caveats

- **This is not a like-for-like comparison.** The trained model uses 8,002 labelled
  examples; the LLM uses none. The gap measures the value of labelled data, not intrinsic
  model quality.

- **Limited evaluation scope.** Single dataset (Banking77), single prompt template, no
  few-shot examples, 300 test examples drawn from one stratified sample with a fixed seed.
  Results may not generalise to other intent taxonomies, languages, or prompt designs.

- **AUROC rests on a small failure set.** The calibrated local model is wrong on only 29
  of 300 test examples; the AUROC of 0.9219 is computed over that thin negative class and
  could shift meaningfully with a different test sample.

- **ECE is noisy at this scale.** Ten equal-width bins over 300 examples means some bins
  hold very few predictions; small bin counts amplify ECE variance. Treat the ECE figures
  as directional, not precise.

- **Banking77 labels are inherently ambiguous in places.** The LLM's most common errors
  reflect genuine label overlap: `get_physical_card → change_pin` (3×),
  `topping_up_by_card → transfer_into_account` (3×),
  `why_verify_identity → verify_my_identity` (2×). A human annotator might disagree with
  the gold label on some of these.

- **The two confidence scores are not the same kind of thing.** The LLM's confidence is
  verbalised — the model asserts a number about its own output — while the local model's
  confidence is a predicted class probability from a fitted softmax. They are computed by
  different mechanisms and should not be compared directly as calibration quantities.

- **The LLM prompt may understate LLM performance.** Label names alone were provided, with
  no descriptions, definitions, or examples. With 77 near-overlapping intents, even a brief
  description per label would likely reduce confusion errors; the accuracy gap reported here
  is probably an upper bound on what the LLM approach would yield with a better prompt.

---

## When to use which

Use the **embedding + LR (calibrated)** classifier for a throughput-sensitive or
cost-sensitive production router where you have labelled training data: it is faster,
free to run, and better at flagging its own likely errors (AUROC 0.922 vs 0.754; accuracy
at 80% coverage 98.3% vs 88.3%); the two are about equally calibrated by ECE. Switch to
the **LLM** for rapid prototyping, cold-start situations where no labelled data exists, or
when you need to handle new intents without retraining — but set confidence thresholds
conservatively, as its AUROC of 0.754 means it cannot reliably distinguish its own right
answers from wrong ones.

---

## Dataset credit

Banking77: Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders",
2020. Dataset released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
