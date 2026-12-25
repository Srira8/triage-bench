# triage-bench

A benchmark comparing three approaches to intent classification on the
[Banking77](https://huggingface.co/datasets/PolyAI/banking77) dataset:
a zero-shot LLM (Claude), a zero-shot LLM via a decisions API (Gemini),
and a locally trained embedding + logistic regression model.

---

## Problem statement

Banking77 contains customer-support messages labelled with one of 77 fine-grained
banking intents (e.g. `card_arrival`, `exchange_via_app`, `top_up_by_bank_transfer_charge`).
This project evaluates three approaches on a stratified 300-example held-out test set sampled
from the Banking77 test split:

- **Zero-shot LLM (Claude)** — `claude-sonnet-4-6` is shown all 77 label names in the system
  prompt and asked to return `{"label": "...", "confidence": 0–1}` with no labelled examples.
  Confidence is **self-reported** by the model in its text output.

- **Decisions API (Gemini)** — `gemini-decision-2` via Google's Decisions API with a single
  `choice` question whose 77 options are the label names. No labelled examples needed.
  Confidence is the **API's output probability** for the predicted class, not a verbalised
  number.

- **Embedding + LogisticRegression** — `all-MiniLM-L6-v2` sentence embeddings fed into a
  scikit-learn `LogisticRegression` **trained on 8,002 labelled examples** (80% of the
  Banking77 train split), with temperature calibration fitted on the remaining 2,001
  validation examples.

The goal is to surface the accuracy, calibration, and cost trade-offs so an engineering team
can make an informed decision about which approach to deploy for a customer-support router.

---

## Reproducing the results

**Requirements:** Python ≥ 3.11, [uv](https://github.com/astral-sh/uv).

```bash
# 1. Create venv and install all dependencies (including google-genai>=3.2)
make setup

# 2. Download Banking77, sample 300 stratified test examples, save data/test.jsonl
#    (~30 s; requires a HuggingFace internet connection)
make run

# 3. Run the Claude classifier
#    (~5 min for 300 API calls; ~$0.72 at claude-sonnet-4-6 rates)
ANTHROPIC_API_KEY=<your-key> make run-llm

# 4. Run the Gemini Decisions API classifier
#    (~5 min for 300 API calls; ~$0.04 at gemini-decision-2 rates)
GEMINI_API_KEY=<your-key> make run-decision

# 5. Run the embedding + LR classifier (raw + temperature-calibrated outputs)
#    (~30 s on CPU; $0.00)
make run-embed

# 6. Compute all metrics, write results/summary.md and results/reliability.png
make evaluate

# 7. Run unit tests
make test
```

The Claude model can be overridden with `ANTHROPIC_MODEL=<model-id>`.
The Gemini model can be overridden with `GEMINI_MODEL=<model-id>`.
Results are written to `results/`.

---

## Results

> All numbers in this section come from `results/summary.md`, which is written by
> `make evaluate`. Run `make evaluate` to regenerate them from the saved result files
> without making any API calls.

<!-- table copied from results/summary.md -->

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

† embed_logreg latency is batch-amortised (batch total ÷ 300); p50/p95 are not
meaningful per-query figures — see Caveats.

**Reliability diagram** — all four classifiers (bin accuracy vs mean confidence; diagonal =
perfect calibration; bar chart shows the confidence distribution per bin):

![Reliability diagram](results/reliability.png)

---

## Findings

### Claude vs Gemini: statistically indistinguishable accuracy, but different confidence quality

Claude (81.7%) and Gemini (81.0%) have **statistically indistinguishable accuracy** on this
test set. McNemar's test gives b = 13, c = 11, z = 0.20, p = 0.8383; the paired-bootstrap
95% CI on the accuracy difference is +0.7% [−2.7%, +4.0%]. Neither is reliably better.

Their confidence signals tell a different story. Gemini's AUROC of 0.8985 — the ability
to rank correct answers above incorrect ones by confidence — is substantially better than
Claude's 0.7539 (Δ = −0.1446, 95% CI [−0.2221, −0.0707], significant). Similarly, Gemini's
accuracy at 80% coverage is 92.1% vs Claude's 87.8% (Δ = −4.2%, 95% CI [−7.2%, −0.9%],
significant). When you filter to the most confident predictions, Gemini's scores do a
meaningfully better job of separating good answers from bad ones.

Part of this difference may reflect the nature of each confidence score. **Claude's
confidence is self-reported**: the model verbalises a number about its own output with no
calibration objective. **Gemini's confidence is an output probability** from the Decisions
API; Google's documentation states that gemini-decision-2 is trained to produce calibrated
decision scores. Both scores can be evaluated on ECE and AUROC — which we do throughout —
but they are produced by different mechanisms. **Claude's ECE of 0.0376 is slightly lower
than Gemini's 0.0525**, meaning Claude's stated confidence is closer on average to its
actual accuracy; it is Gemini that wins on discrimination (AUROC) rather than on average
calibration (ECE).

### Cost

Claude costs $2.41 per 1k calls vs Gemini's $0.13 — an **18.0× difference** (total run costs:
$0.7226 vs $0.0401 for 300 calls). Gemini's Decisions API actually sends **more** input
tokens per call (~1,337 vs Claude's ~695); the saving comes entirely from the lower price per
token ($0.10/MTok vs $3.00/MTok), plus Gemini generates zero output tokens while Claude
averages ~22 at $15.00/MTok. Note: Claude `input_tokens` includes cached tokens;
`cache_creation_input_tokens` and `cache_read_input_tokens` were not saved, so the
flat-rate formula is used. It matches the observed run cost of $0.72.

### Gemini latency tail

Gemini's median latency is fast (p50 = 0.495s, p95 = 0.766s), but **5 of 300 calls took
over 10 seconds** (max 85.8s). All five had `retried = false`, meaning our code's retry
logic (which triggers only on 429 errors) did not activate. We cannot rule out retries
inside the SDK or at the network layer. Claude has no calls over 10s (max 4.9s).
Plan for occasional multi-second stalls if Gemini is in a latency-sensitive path.

### The trained classifier outperforms both zero-shot approaches

The calibrated embedding + LR classifier achieves 90.3% accuracy, AUROC 0.9219, and Acc@80
98.3%. It costs $0.00 per call and has a batch latency under 1 ms per example. The accuracy
gap over both LLMs is about 8.6–9.3 percentage points and the 95% bootstrap CIs do not
overlap. Its ECE of 0.0371 is essentially tied with Claude's 0.0376. The accuracy gap
reflects the value of labelled training data: **the embedding classifier used 8,002 labelled
examples; both LLMs used zero**.

### Temperature scaling

The raw LogisticRegression produces probability distributions that are too flat across 77
classes (ECE = 0.2935). Temperature scaling with T = 0.475 — fitted on a 2,001-example
validation set carved from the train split, **never touching the test set** — sharpens the
distribution and reduces ECE to 0.0371, comparable to Claude's 0.0376. Accuracy is
unchanged, since temperature never alters the argmax.

---

## Caveats

- **This is not a like-for-like comparison.** The trained model uses 8,002 labelled
  examples; the two LLMs use none. The accuracy gap measures the value of labelled data,
  not intrinsic model quality.

- **The two LLM confidence scores are produced by different mechanisms.** Claude's
  confidence is verbalised — the model asserts a number about its own output. Gemini's is
  an output probability from the Decisions API. Both can be scored on ECE and AUROC, as we
  do throughout, but results on one should not be generalised to predict behaviour on the
  other.

- **Prompt-cache token counts were not saved.** Claude uses `cache_control: ephemeral` on
  the system prompt. The saved `input_tokens` field includes both cached and non-cached
  tokens without a breakdown; `cache_creation_input_tokens` and `cache_read_input_tokens`
  were not recorded. The flat-rate formula ($3.00/MTok input, $15.00/MTok output) matches
  the observed run cost of $0.72.

- **embed_logreg latency is a batch average, not per-query.** `latency_s` is computed as
  batch inference time ÷ 300 for a single batched pass over all test examples. It includes
  the sentence-embedding step but not the per-request overhead of a real serving endpoint.
  Single-example serving latency would be higher depending on batching strategy and hardware.

- **Gemini latency has a heavy tail.** 5 of 300 calls took over 10 seconds (max 85.8s),
  with `retried = false` on all five. Our code's retry logic (triggered on 429 errors) did
  not activate on these calls; retries inside the SDK or at the network layer cannot be
  ruled out. The source of the delay cannot be determined from the saved data alone.

- **Limited evaluation scope.** Single dataset (Banking77), single prompt template,
  no few-shot examples, 300 test examples drawn from one stratified sample with a fixed
  seed. Results may not generalise to other intent taxonomies, languages, or prompt designs.

- **AUROC rests on a small failure set.** The calibrated local model is wrong on only 29
  of 300 test examples; its AUROC of 0.9219 is computed over that thin negative class and
  could shift meaningfully with a different test sample.

- **ECE is noisy at this scale.** Ten equal-width bins over 300 examples means some bins
  hold very few predictions; small bin counts amplify ECE variance. Treat ECE figures as
  directional, not precise.

- **Banking77 labels are inherently ambiguous in places.** The LLMs' most common
  confusions reflect genuine label overlap. Claude's top errors: `get_physical_card →
  change_pin` (3×), `topping_up_by_card → transfer_into_account` (3×),
  `why_verify_identity → verify_my_identity` (2×). Gemini's: `why_verify_identity →
  verify_my_identity` (3×), `beneficiary_not_allowed → failed_transfer` (3×),
  `compromised_card → lost_or_stolen_card` (2×). A human annotator might disagree with the
  gold label on some of these.

---

## When to use which

**Embedding + LR (calibrated)** — the default choice for a throughput-sensitive or
cost-sensitive production router where you have labelled training data. It has the highest
accuracy (90.3%), ECE essentially tied with Claude's (0.0371 vs 0.0376), and the best
error-discrimination on this test set (AUROC 0.9219; Acc@80 98.3%). It costs $0.00 per
call and has sub-millisecond amortised batch latency.

**Gemini (decision_model)** — the stronger zero-shot option when labelled data is
unavailable. Statistically identical accuracy to Claude (81.0% vs 81.7%, p = 0.84), but
substantially better confidence discrimination (AUROC 0.8985 vs 0.7539; Acc@80 92.1% vs
87.8%) at 18.0× lower cost ($0.13/1k vs $2.41/1k). The confidence scores are API
probabilities rather than verbalised numbers; on this test set they are more reliable for
threshold-based routing. According to Google's documentation, gemini-decision-2 is trained
to produce calibrated decision scores. Plan for occasional latency spikes (5/300 calls > 10s).

**Claude (llm_text)** — most useful for rapid prototyping or cold-start situations where
no labelled data exists. Accuracy matches Gemini,
but confidence scores are weaker for routing (AUROC 0.7539) and cost is 18.0× higher than
Gemini. Set confidence thresholds conservatively.

---

## Dataset credit

Banking77: Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders",
2020. Dataset released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
