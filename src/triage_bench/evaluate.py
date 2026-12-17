"""Evaluate and compare classifiers; write summary.md and reliability.png."""

import json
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
}
SUMMARY_PATH = pathlib.Path("results/summary.md")
PLOT_PATH    = pathlib.Path("results/reliability.png")

# Sonnet 4.6 public rates
_PRICE_IN_PER_MTOK  = 3.00
_PRICE_OUT_PER_MTOK = 15.00

COLORS = {
    "llm_text":         "#e07b39",
    "embed_logreg":     "#4c8bb5",
    "embed_logreg_cal": "#5a9e6f",
}
MARKERS = {
    "llm_text":         "o",
    "embed_logreg":     "s",
    "embed_logreg_cal": "^",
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
    is_correct: list[bool],
    confidences: list[float],
    coverage: float = 0.80,
) -> float:
    """Accuracy on the top `coverage` fraction of examples ranked by confidence."""
    k      = max(1, round(len(is_correct) * coverage))
    paired = sorted(zip(confidences, is_correct), reverse=True)
    top_k  = [ok for _, ok in paired[:k]]
    return sum(top_k) / len(top_k)


# ---------------------------------------------------------------------------
# Per-classifier metrics
# ---------------------------------------------------------------------------

def _row_cost(row: dict) -> float:
    if row.get("cost", None) == 0.0 and row["input_tokens"] == 0:
        return 0.0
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
    cost_per_1k     = statistics.mean(_row_cost(r) for r in rows) * 1000

    p50 = latencies[int(0.50 * n)]
    p95 = latencies[int(0.95 * n)]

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


def write_summary(all_metrics: list[dict], output_path: pathlib.Path) -> None:
    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    def fmt_ci(m: dict) -> str:
        return f"{pct(m['accuracy'])} [{pct(m['ci_lo'])}–{pct(m['ci_hi'])}]"

    # CI overlap note: compare first vs last (llm_text vs best local)
    m0, mN = all_metrics[0], all_metrics[-1]
    overlap = m0["ci_hi"] > mN["ci_lo"] and mN["ci_hi"] > m0["ci_lo"]
    gap_note = (
        f"95% bootstrap CIs for **{m0['display_name']}** and **{mN['display_name']}** "
        + ("do **not** overlap — gap is statistically significant."
           if not overlap else
           "**overlap** — gap is within bootstrap noise.")
    )

    rows_md: list[tuple[str, ...]] = [
        ("N examples",           *[str(m["n"])                                    for m in all_metrics]),
        ("Accuracy (95% CI)",    *[fmt_ci(m)                                      for m in all_metrics]),
        ("Macro-F1",             *[f"{m['macro_f1']:.4f}"                         for m in all_metrics]),
        ("ECE (10 bins)",        *[f"{m['ece']:.4f}"                              for m in all_metrics]),
        ("AUROC (correctness)",  *[f"{m['auroc']:.4f}"                            for m in all_metrics]),
        ("Acc @ 80% coverage",   *[pct(m["acc_at_80"])                            for m in all_metrics]),
        ("Mean conf — correct",  *[f"{m['mean_conf_correct']:.3f}"                for m in all_metrics]),
        ("Mean conf — wrong",    *[f"{m['mean_conf_incorrect']:.3f}"              for m in all_metrics]),
        ("Cost per 1k",          *[
            f"${m['cost_per_1k']:.4f}" if m["cost_per_1k"] > 0 else "$0.00"
            for m in all_metrics
        ]),
        ("Latency p50",          *[f"{m['p50_latency']:.3f}s"                    for m in all_metrics]),
        ("Latency p95",          *[f"{m['p95_latency']:.3f}s"                    for m in all_metrics]),
    ]

    col_names = ["Metric"] + [m["display_name"] for m in all_metrics]
    header    = "| " + " | ".join(col_names) + " |"
    sep       = "| " + " | ".join("---" for _ in col_names) + " |"
    body      = "\n".join("| " + " | ".join(r) + " |" for r in rows_md)

    md = "\n".join([
        "# Classifier comparison — Banking77 (n=300)",
        "",
        header,
        sep,
        body,
        "",
        f"> **Gap significance:** {gap_note}",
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

    write_summary(all_metrics, SUMMARY_PATH)
    plot_reliability(all_metrics, PLOT_PATH)


if __name__ == "__main__":
    main()
