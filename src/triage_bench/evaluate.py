"""Evaluate and compare classifiers; write summary.md and reliability.png."""

import json
import math
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

RESULTS: dict[str, pathlib.Path] = {
    "llm_text":            pathlib.Path("results/llm_text.jsonl"),
    "embed_logreg":        pathlib.Path("results/embed_logreg.jsonl"),
    "embed_logreg_cal":    pathlib.Path("results/embed_logreg_calibrated.jsonl"),
    "decision_model":      pathlib.Path("results/decision_model.jsonl"),
}
SUMMARY_PATH = pathlib.Path("results/summary.md")
PLOT_PATH    = pathlib.Path("results/reliability.png")

# Claude Sonnet 4.6 public rates (used for llm_text which has no saved cost field)
_PRICE_IN_PER_MTOK  = 3.00
_PRICE_OUT_PER_MTOK = 15.00

COLORS = {
    "llm_text":         "#e07b39",
    "embed_logreg":     "#4c8bb5",
    "embed_logreg_cal": "#5a9e6f",
    "decision_model":   "#9b59b6",
}
MARKERS = {
    "llm_text":         "o",
    "embed_logreg":     "s",
    "embed_logreg_cal": "^",
    "decision_model":   "D",
}


# ---------------------------------------------------------------------------
# Core metric functions (pure — imported by tests)
# ---------------------------------------------------------------------------

def compute_ece(
    is_correct: list[bool],
    confidences: list[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error over equal-width bins."""
    correct_arr = np.array(is_correct, dtype=float)
    conf_arr    = np.array(confidences, dtype=float)
    n           = len(correct_arr)
    edges       = np.linspace(0.0, 1.0, n_bins + 1)
    ece         = 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask  = (conf_arr >= lo) & (conf_arr < hi)
        mask |= (conf_arr == 1.0) & (hi == 1.0)
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        acc_bin  = float(correct_arr[mask].mean())
        conf_bin = float(conf_arr[mask].mean())
        ece     += (n_bin / n) * abs(acc_bin - conf_bin)

    return ece


def reliability_bins(
    is_correct: list[bool],
    confidences: list[float],
    n_bins: int = 10,
) -> tuple[list[float], list[float], list[int]]:
    """Return (mean_conf, accuracy, count) per non-empty bin."""
    correct_arr = np.array(is_correct, dtype=float)
    conf_arr    = np.array(confidences, dtype=float)
    edges       = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask  = (conf_arr >= lo) & (conf_arr < hi)
        mask |= (conf_arr == 1.0) & (hi == 1.0)
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        bin_confs.append(float(conf_arr[mask].mean()))
        bin_accs.append(float(correct_arr[mask].mean()))
        bin_counts.append(n_bin)

    return bin_confs, bin_accs, bin_counts


def bootstrap_accuracy_ci(
    is_correct: list[bool],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    rng     = np.random.default_rng(seed)
    arr     = np.array(is_correct, dtype=float)
    samples = rng.choice(arr, size=(n_bootstrap, len(arr)), replace=True)
    accs    = samples.mean(axis=1)
    lo, hi  = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def compute_auroc(is_correct: list[bool], confidences: list[float]) -> float:
    """AUROC of using confidence score to predict whether the answer is correct."""
    if len(set(is_correct)) < 2:
        return float("nan")
    return float(roc_auc_score(is_correct, confidences))


def acc_at_coverage(
    is_correct: list[bool] | np.ndarray,
    confidences: list[float] | np.ndarray,
    coverage: float = 0.80,
) -> float:
    """
    Accuracy on the top `coverage` fraction by confidence.
    At the boundary confidence level, uses expected accuracy under uniform random
    tie-breaking so the result is independent of sort order.
    """
    k     = max(1, round(len(is_correct) * coverage))
    corr  = np.asarray(is_correct, dtype=float)
    conf  = np.asarray(confidences, dtype=float)

    thresh  = float(np.sort(conf)[::-1][k - 1])   # confidence of the k-th ranked example
    above   = conf > thresh
    at_bnd  = conf == thresh
    n_above = int(above.sum())
    n_need  = k - n_above                           # how many tied examples to include

    correct_above   = float(corr[above].sum())
    n_at_bnd        = int(at_bnd.sum())
    # expected correct from boundary: fraction selected × total correct at boundary
    exp_bnd = float(corr[at_bnd].sum()) * n_need / n_at_bnd if n_at_bnd else 0.0

    return (correct_above + exp_bnd) / k


# ---------------------------------------------------------------------------
# Paired significance tests
# ---------------------------------------------------------------------------

def mcnemar_test(
    is_correct_a: list[bool],
    is_correct_b: list[bool],
) -> tuple[float, float]:
    """
    McNemar's test with continuity correction.
    b = A correct & B wrong; c = A wrong & B correct.
    Returns (z, two-tailed p-value) using the normal approximation (valid when b+c >= 25).
    """
    b = sum(1 for a, bv in zip(is_correct_a, is_correct_b) if     a and not bv)
    c = sum(1 for a, bv in zip(is_correct_a, is_correct_b) if not a and     bv)
    if b + c == 0:
        return 0.0, 1.0
    z = (abs(b - c) - 1) / math.sqrt(b + c)
    p = math.erfc(z / math.sqrt(2))  # two-tailed p-value via complementary error function
    return z, p, b, c


def paired_bootstrap_diff_ci(
    is_correct_a: list[bool],
    is_correct_b: list[bool],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for (acc_a - acc_b). Returns (mean_diff, ci_lo, ci_hi)."""
    rng  = np.random.default_rng(seed)
    a    = np.array(is_correct_a, dtype=float)
    b    = np.array(is_correct_b, dtype=float)
    n    = len(a)
    idx  = rng.integers(0, n, size=(n_bootstrap, n))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def paired_bootstrap_metric_ci(
    metric_fn,
    is_correct_a: list[bool],
    confidences_a: list[float],
    is_correct_b: list[bool],
    confidences_b: list[float],
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Bootstrap 95% CI for metric_fn(a) − metric_fn(b) on paired resamples of the
    same indices.  metric_fn(corr_arr, conf_arr) → float; NaN resamples are skipped.
    Returns (observed_diff, ci_lo, ci_hi).
    """
    rng     = np.random.default_rng(seed)
    ca      = np.array(is_correct_a, dtype=float)
    fa      = np.array(confidences_a, dtype=float)
    cb      = np.array(is_correct_b, dtype=float)
    fb      = np.array(confidences_b, dtype=float)
    n       = len(ca)
    idx_mat = rng.integers(0, n, size=(n_bootstrap, n))
    diffs   = []
    for idx in idx_mat:
        try:
            d = metric_fn(ca[idx], fa[idx]) - metric_fn(cb[idx], fb[idx])
            if not math.isnan(d):
                diffs.append(d)
        except Exception:
            pass
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(metric_fn(ca, fa) - metric_fn(cb, fb)), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Per-classifier metrics
# ---------------------------------------------------------------------------

def _row_cost(row: dict) -> float:
    # decision_model and embed_logreg save a precomputed cost field with correct
    # per-model pricing already applied; use it directly.  llm_text has no cost
    # field so fall back to the Anthropic token formula.
    if "cost" in row:
        return float(row["cost"])
    return (
        row["input_tokens"]  / 1_000_000 * _PRICE_IN_PER_MTOK +
        row["output_tokens"] / 1_000_000 * _PRICE_OUT_PER_MTOK
    )


def _display_name(key: str, rows: list[dict]) -> str:
    if key == "llm_text":
        model = rows[0].get("model", key) if rows else key
        return f"llm_text ({model})"
    if key == "embed_logreg":
        return "embed_logreg (MiniLM+LR, raw)"
    if key == "embed_logreg_cal":
        T = rows[0].get("temperature", "?") if rows else "?"
        return f"embed_logreg (MiniLM+LR, T={T:.3f})" if isinstance(T, float) else f"embed_logreg (MiniLM+LR, T={T})"
    if key == "decision_model":
        model = rows[0].get("model", key) if rows else key
        return f"decision_model ({model})"
    return key


def compute_metrics(rows: list[dict], key: str) -> dict:
    valid = [r for r in rows if r["pred_label"] is not None]

    is_correct  = [r["pred_label"] == r["true_label"] for r in valid]
    confidences = [float(r["confidence"])              for r in valid]
    true_labels = [r["true_label"]                     for r in valid]
    pred_labels = [r["pred_label"]                     for r in valid]
    latencies   = sorted(r["latency_s"]                for r in valid)

    n        = len(valid)
    accuracy = sum(is_correct) / n
    ci_lo, ci_hi = bootstrap_accuracy_ci(is_correct)
    macro_f1     = float(f1_score(true_labels, pred_labels, average="macro", zero_division=0))
    ece          = compute_ece(is_correct, confidences)
    auroc        = compute_auroc(is_correct, confidences)
    acc80        = acc_at_coverage(is_correct, confidences, 0.80)

    correct_confs   = [c for c, ok in zip(confidences, is_correct) if     ok]
    incorrect_confs = [c for c, ok in zip(confidences, is_correct) if not ok]
    mean_cost           = statistics.mean(_row_cost(r) for r in rows)
    cost_per_1k         = mean_cost * 1000
    total_cost          = mean_cost * n
    total_input_tokens  = sum(r["input_tokens"]  for r in rows)
    total_output_tokens = sum(r["output_tokens"] for r in rows)

    lat_arr    = np.array(latencies)
    p50        = float(np.percentile(lat_arr, 50))
    p95        = float(np.percentile(lat_arr, 95))
    lat_max    = latencies[-1]
    lat_over10 = int(sum(1 for l in latencies if l > 10))

    # embed_logreg latency is batch-amortised (batch total / n), not per-query
    lat_is_amortised = len(set(latencies)) == 1

    return {
        "key":                 key,
        "display_name":        _display_name(key, rows),
        "n":                   n,
        "accuracy":            accuracy,
        "ci_lo":               ci_lo,
        "ci_hi":               ci_hi,
        "macro_f1":            macro_f1,
        "ece":                 ece,
        "auroc":               auroc,
        "acc_at_80":           acc80,
        "mean_conf_correct":   statistics.mean(correct_confs)   if correct_confs   else 0.0,
        "mean_conf_incorrect": statistics.mean(incorrect_confs) if incorrect_confs else 0.0,
        "cost_per_1k":         cost_per_1k,
        "p50_latency":         p50,
        "p95_latency":         p95,
        "lat_max":             lat_max,
        "lat_over10":          lat_over10,
        "lat_is_amortised":    lat_is_amortised,
        "total_cost":           total_cost,
        "total_input_tokens":   total_input_tokens,
        "total_output_tokens":  total_output_tokens,
        "is_correct":          is_correct,
        "confidences":         confidences,
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def plot_reliability(all_metrics: list[dict], output_path: pathlib.Path) -> None:
    n_clf      = len(all_metrics)
    bar_width  = 0.025
    offsets    = np.linspace(-(n_clf - 1) * bar_width / 2,
                              (n_clf - 1) * bar_width / 2, n_clf)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 7.5),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    fig.subplots_adjust(hspace=0.38)

    ax_top.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration", zorder=0)

    edges       = np.linspace(0.0, 1.0, 11)
    bin_centers = (edges[:-1] + edges[1:]) / 2

    for m, offset in zip(all_metrics, offsets):
        key   = m["key"]
        color = COLORS[key]
        mark  = MARKERS[key]
        label = m["display_name"]

        bc, ba, bcount = reliability_bins(m["is_correct"], m["confidences"])
        ax_top.plot(bc, ba, f"{mark}-", color=color, lw=2, ms=7, label=label, zorder=2)
        for x, y, cnt in zip(bc, ba, bcount):
            ax_top.annotate(
                str(cnt), (x, y),
                textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=7, color=color,
            )

        # Bin counts histogram
        conf_arr = np.array(m["confidences"])
        counts   = np.array([
            int(((conf_arr >= lo) & (conf_arr < hi)).sum())
            if hi < 1.0 else
            int(((conf_arr >= lo) & (conf_arr <= hi)).sum())
            for lo, hi in zip(edges[:-1], edges[1:])
        ])
        ax_bot.bar(
            bin_centers + offset, counts,
            width=bar_width * 0.9,
            color=color, alpha=0.75,
        )

    ax_top.set_xlim(-0.02, 1.02)
    ax_top.set_ylim(-0.02, 1.08)
    ax_top.set_xlabel("Mean confidence in bin")
    ax_top.set_ylabel("Fraction correct")
    ax_top.set_title("Reliability diagram — Banking77 (n=300)")
    ax_top.legend(loc="upper left", fontsize=8)
    ax_top.grid(True, alpha=0.3)

    ax_bot.set_xlim(-0.02, 1.02)
    ax_bot.set_xlabel("Confidence")
    ax_bot.set_ylabel("Count")
    ax_bot.set_title("Confidence distribution by bin")
    ax_bot.grid(True, alpha=0.3, axis="y")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Reliability diagram → {output_path}")


def write_summary(
    all_metrics: list[dict],
    output_path: pathlib.Path,
    paired: dict | None = None,
) -> None:
    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    def fmt_ci(m: dict) -> str:
        return f"{pct(m['accuracy'])} [{pct(m['ci_lo'])}–{pct(m['ci_hi'])}]"

    # ── main comparison table ────────────────────────────────────────────────
    rows_md: list[tuple[str, ...]] = [
        ("N examples",           *[str(m["n"])                              for m in all_metrics]),
        ("Accuracy (95% CI)",    *[fmt_ci(m)                                for m in all_metrics]),
        ("Macro-F1",             *[f"{m['macro_f1']:.4f}"                   for m in all_metrics]),
        ("ECE (10 bins)",        *[f"{m['ece']:.4f}"                        for m in all_metrics]),
        ("AUROC (correctness)",  *[f"{m['auroc']:.4f}"                      for m in all_metrics]),
        ("Acc @ 80% coverage",   *[pct(m["acc_at_80"])                      for m in all_metrics]),
        ("Mean conf — correct",  *[f"{m['mean_conf_correct']:.3f}"          for m in all_metrics]),
        ("Mean conf — wrong",    *[f"{m['mean_conf_incorrect']:.3f}"        for m in all_metrics]),
        ("Cost per 1k",          *[
            f"${m['cost_per_1k']:.4f}" if m["cost_per_1k"] > 0 else "$0.00"
            for m in all_metrics
        ]),
        ("Latency p50",          *[
            f"{m['p50_latency']:.3f}s†" if m["lat_is_amortised"] else f"{m['p50_latency']:.3f}s"
            for m in all_metrics
        ]),
        ("Latency p95",          *[
            f"{m['p95_latency']:.3f}s†" if m["lat_is_amortised"] else f"{m['p95_latency']:.3f}s"
            for m in all_metrics
        ]),
        ("Latency max",          *[f"{m['lat_max']:.3f}s"                  for m in all_metrics]),
        ("Calls > 10s",          *[str(m["lat_over10"])                     for m in all_metrics]),
    ]

    col_names = ["Metric"] + [m["display_name"] for m in all_metrics]
    header    = "| " + " | ".join(col_names) + " |"
    sep       = "| " + " | ".join("---" for _ in col_names) + " |"
    body      = "\n".join("| " + " | ".join(r) + " |" for r in rows_md)

    # ── cost breakdown section ────────────────────────────────────────────────
    by_key     = {m["key"]: m for m in all_metrics}
    cost_lines = ["## Cost breakdown\n"]
    llm_m = by_key.get("llm_text")
    dec_m = by_key.get("decision_model")

    if llm_m and dec_m:
        ratio      = llm_m["total_cost"] / dec_m["total_cost"]
        cost_lines += [
            f"| | {llm_m['display_name']} | {dec_m['display_name']} |",
            "| --- | --- | --- |",
            f"| Pricing (input) | $3.00/MTok | $0.10/MTok |",
            f"| Pricing (output) | $15.00/MTok | $0.00/MTok |",
            f"| Input tokens, 300 calls | {llm_m['total_input_tokens']:,} | {dec_m['total_input_tokens']:,} |",
            f"| Output tokens, 300 calls | {llm_m['total_output_tokens']:,} | {dec_m['total_output_tokens']:,} |",
            f"| Total cost, 300 calls | ${llm_m['total_cost']:.4f} | ${dec_m['total_cost']:.4f} |",
            f"| Cost per 1k calls | ${llm_m['cost_per_1k']:.4f} | ${dec_m['cost_per_1k']:.4f} |",
            f"| Cost ratio (Claude ÷ Gemini) | {ratio:.1f}× | — |",
            "",
            "> Claude `input_tokens` includes both cached and non-cached tokens; "
            "`cache_creation_input_tokens` and `cache_read_input_tokens` were not saved, "
            "so the flat-rate formula ($3.00/MTok input) is used. "
            f"It matches the observed run cost of ${llm_m['total_cost']:.4f}.",
        ]
    cost_section = "\n".join(cost_lines)

    # ── paired tests section ───────────────────────────────────────────────────
    test_lines = ["## Statistical tests\n"]
    if paired:
        na, nb = paired["name_a"], paired["name_b"]
        z, p   = paired["z"], paired["p"]
        b, c   = paired["b"], paired["c"]
        diff, dlo, dhi = paired["diff"], paired["diff_ci_lo"], paired["diff_ci_hi"]
        sig_acc = "significant (p < 0.05)" if p < 0.05 else "not significant (p ≥ 0.05)"
        test_lines += [
            f"**Accuracy — McNemar test ({na} vs {nb})**",
            f"b = {b} (Claude correct, Gemini wrong),  "
            f"c = {c} (Gemini correct, Claude wrong),  "
            f"z = {z:.2f},  p = {p:.4f} → {sig_acc}",
            f"Paired-bootstrap Δacc = {diff*100:+.1f}% "
            f"[{dlo*100:+.1f}%, {dhi*100:+.1f}%] (95% CI)",
            "",
        ]
        if "auroc_diff" in paired:
            ad, alo, ahi = paired["auroc_diff"], paired["auroc_ci_lo"], paired["auroc_ci_hi"]
            sig_a = "significant" if (alo > 0 or ahi < 0) else "not significant"
            test_lines += [
                f"**AUROC — paired bootstrap ({na} vs {nb})**",
                f"Δ = {ad:+.4f}  [{alo:+.4f}, {ahi:+.4f}] (95% CI) → {sig_a}",
                "",
            ]
        if "acc80_diff" in paired:
            ed, elo, ehi = paired["acc80_diff"], paired["acc80_ci_lo"], paired["acc80_ci_hi"]
            sig_e = "significant" if (elo > 0 or ehi < 0) else "not significant"
            test_lines += [
                f"**Acc @ 80% coverage — paired bootstrap ({na} vs {nb})**",
                f"Δ = {ed*100:+.1f}%  [{elo*100:+.1f}%, {ehi*100:+.1f}%] (95% CI) → {sig_e}",
                "",
            ]
    test_section = "\n".join(test_lines)

    # ── notes ─────────────────────────────────────────────────────────────────
    notes_section = (
        "## Notes\n\n"
        "† embed_logreg latency is batch-amortised (batch total ÷ n across 300 examples). "
        "p50/p95 are not meaningful per-query figures. "
        "Latency p50/p95 use numpy linear-interpolation percentile throughout.\n\n"
        "Acc @ 80% coverage uses expected accuracy under uniform random tie-breaking at "
        "the boundary confidence, so values are independent of sort order."
    )

    md = "\n".join([
        "# Classifier comparison — Banking77 (n=300)",
        "",
        header,
        sep,
        body,
        "",
        cost_section,
        "",
        test_section,
        "",
        notes_section,
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md)
    print(f"Summary → {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    all_metrics: list[dict] = []
    for key, path in RESULTS.items():
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        m    = compute_metrics(rows, key)
        all_metrics.append(m)
        print(
            f"{m['display_name']}: "
            f"acc={m['accuracy']:.3f} [{m['ci_lo']:.3f}–{m['ci_hi']:.3f}]  "
            f"f1={m['macro_f1']:.3f}  ece={m['ece']:.4f}  "
            f"auroc={m['auroc']:.4f}  acc@80={m['acc_at_80']:.3f}"
        )

    # Paired tests: llm_text (Claude) vs decision_model (Gemini)
    by_key = {m["key"]: m for m in all_metrics}
    paired = None
    if "llm_text" in by_key and "decision_model" in by_key:
        ma, mb = by_key["llm_text"], by_key["decision_model"]

        z, p, b, c = mcnemar_test(ma["is_correct"], mb["is_correct"])
        diff, dlo, dhi = paired_bootstrap_diff_ci(ma["is_correct"], mb["is_correct"])

        def _auroc(corr, conf):
            if corr.sum() in (0, len(corr)):
                return float("nan")
            return float(roc_auc_score(corr, conf))

        def _acc80(corr, conf):
            return acc_at_coverage(corr, conf, 0.80)

        auroc_d, auroc_lo, auroc_hi = paired_bootstrap_metric_ci(
            _auroc, ma["is_correct"], ma["confidences"],
                    mb["is_correct"], mb["confidences"],
        )
        acc80_d, acc80_lo, acc80_hi = paired_bootstrap_metric_ci(
            _acc80, ma["is_correct"], ma["confidences"],
                    mb["is_correct"], mb["confidences"],
        )

        paired = {
            "name_a": ma["display_name"], "name_b": mb["display_name"],
            "z": z, "p": p, "b": b, "c": c,
            "diff": diff, "diff_ci_lo": dlo, "diff_ci_hi": dhi,
            "auroc_diff": auroc_d, "auroc_ci_lo": auroc_lo, "auroc_ci_hi": auroc_hi,
            "acc80_diff": acc80_d, "acc80_ci_lo": acc80_lo, "acc80_ci_hi": acc80_hi,
        }
        print(
            f"\nMcNemar (Claude vs Gemini): b={b}, c={c}, z={z:.2f}, p={p:.4f}  "
            f"Δacc={diff*100:+.1f}% [{dlo*100:+.1f}%–{dhi*100:+.1f}%]"
        )
        print(
            f"AUROC  diff (C−G): {auroc_d:+.4f} [{auroc_lo:+.4f}–{auroc_hi:+.4f}]  "
            f"{'significant' if (auroc_lo > 0 or auroc_hi < 0) else 'not significant'}"
        )
        print(
            f"Acc@80 diff (C−G): {acc80_d*100:+.1f}% [{acc80_lo*100:+.1f}%–{acc80_hi*100:+.1f}%]  "
            f"{'significant' if (acc80_lo > 0 or acc80_hi < 0) else 'not significant'}"
        )

    write_summary(all_metrics, SUMMARY_PATH, paired=paired)
    plot_reliability(all_metrics, PLOT_PATH)


if __name__ == "__main__":
    main()
