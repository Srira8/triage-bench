"""Embedding + LogisticRegression classifier for Banking77, with temperature calibration."""

import json
import pathlib
import time

import numpy as np
from datasets import load_dataset
from scipy.optimize import minimize_scalar
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DEFAULT_LABEL_NAMES_PATH       = pathlib.Path("data/label_names.json")
DEFAULT_EMBED_MODEL            = "all-MiniLM-L6-v2"
DEFAULT_OUTPUT_PATH            = pathlib.Path("results/embed_logreg.jsonl")
DEFAULT_CALIBRATED_OUTPUT_PATH = pathlib.Path("results/embed_logreg_calibrated.jsonl")
SEED = 42


def load_label_names(path: pathlib.Path) -> list[str]:
    return json.loads(path.read_text())


def load_train_split(train_size: int | None) -> tuple[list[str], list[int]]:
    """Return (texts, labels) from Banking77 train split, optionally stratified-subsampled."""
    ds = load_dataset("PolyAI/banking77", split="train")
    texts:  list[str] = ds["text"]
    labels: list[int] = ds["label"]

    if train_size is not None and train_size < len(texts):
        _, keep = train_test_split(
            range(len(texts)),
            test_size=train_size,
            stratify=labels,
            random_state=SEED,
        )
        texts  = [texts[i]  for i in keep]
        labels = [labels[i] for i in keep]

    return texts, labels


def check_no_leakage(test_texts: set[str], train_texts: list[str]) -> None:
    overlap = test_texts & set(train_texts)
    if overlap:
        raise RuntimeError(
            f"Data leakage: {len(overlap)} test text(s) found in training data"
        )


def fit(
    train_texts: list[str],
    train_labels: list[int],
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> tuple[SentenceTransformer, LogisticRegression, float]:
    """Embed and fit LR. Returns (embedder, clf, train_time_s)."""
    embedder = SentenceTransformer(embed_model)
    t0 = time.perf_counter()
    X = embedder.encode(train_texts, batch_size=256, show_progress_bar=False)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X, train_labels)
    return embedder, clf, time.perf_counter() - t0


def fit_temperature(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    """
    Find scalar temperature T that minimises NLL of temperature-scaled probabilities
    on the validation set.  T > 1 softens (reduces overconfidence); T < 1 sharpens.
    """
    def nll(T: float) -> float:
        log_p = np.log(val_probs + 1e-10) / T
        log_p -= log_p.max(axis=1, keepdims=True)   # numerical stability
        log_z = np.log(np.exp(log_p).sum(axis=1))
        log_p_true = log_p[np.arange(len(val_labels)), val_labels] - log_z
        return float(-log_p_true.mean())

    result = minimize_scalar(nll, bounds=(0.01, 20.0), method="bounded")
    return float(result.x)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Return temperature-scaled probability matrix; argmax is preserved."""
    log_p = np.log(probs + 1e-10) / temperature
    log_p -= log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def _write_results(
    out_path: pathlib.Path,
    examples: list[dict],
    probs: np.ndarray,
    label_names: list[str],
    per_latency: float,
    fit_size: int,
    val_size: int,
    train_time: float,
    temperature: float,
) -> int:
    """Write JSONL results; return number of correct predictions."""
    correct = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for ex, prob_row in zip(examples, probs):
            pred_id    = int(np.argmax(prob_row))
            confidence = float(prob_row[pred_id])
            pred_name  = label_names[pred_id]
            is_correct = pred_id == ex["label"]
            correct   += is_correct

            row = {
                "text":            ex["text"],
                "true_label":      ex["label"],
                "true_label_name": ex["label_name"],
                "pred_label":      pred_id,
                "pred_label_name": pred_name,
                "confidence":      round(confidence, 6),
                "latency_s":       round(per_latency, 6),
                "input_tokens":    0,
                "output_tokens":   0,
                "cost":            0.0,
                "retried":         False,
                "parse_error":     None,
                "fit_size":        fit_size,
                "val_size":        val_size,
                "train_time_s":    round(train_time, 4),
                "temperature":     round(temperature, 6),
            }
            f.write(json.dumps(row) + "\n")
    return correct


def run(
    input_path: pathlib.Path                  = pathlib.Path("data/test.jsonl"),
    output_path: pathlib.Path                 = DEFAULT_OUTPUT_PATH,
    calibrated_output_path: pathlib.Path      = DEFAULT_CALIBRATED_OUTPUT_PATH,
    label_names_path: pathlib.Path            = DEFAULT_LABEL_NAMES_PATH,
    train_size: int | None                    = None,
    embed_model: str                          = DEFAULT_EMBED_MODEL,
) -> None:
    label_names = load_label_names(label_names_path)
    examples    = [json.loads(l) for l in input_path.read_text().splitlines() if l.strip()]
    test_texts  = [ex["text"] for ex in examples]

    print("Loading Banking77 train split...")
    all_texts, all_labels = load_train_split(train_size)

    check_no_leakage(set(test_texts), all_texts)

    # Stratified 80/20 split within train (never touches the held-out test set)
    fit_idx, val_idx = train_test_split(
        range(len(all_texts)),
        test_size=0.2,
        stratify=all_labels,
        random_state=SEED,
    )
    fit_texts  = [all_texts[i]  for i in fit_idx]
    fit_labels = [all_labels[i] for i in fit_idx]
    val_texts  = [all_texts[i]  for i in val_idx]
    val_labels = [all_labels[i] for i in val_idx]

    print(f"Embedding + training on {len(fit_texts)} fit examples "
          f"({len(val_texts)} held out for calibration)...")
    embedder, clf, train_time = fit(fit_texts, fit_labels, embed_model)
    print(f"Training done in {train_time:.2f}s")

    # Fit temperature on validation
    val_emb   = embedder.encode(val_texts, batch_size=256, show_progress_bar=False)
    val_probs = clf.predict_proba(val_emb)
    temperature = fit_temperature(val_probs, np.array(val_labels))
    print(f"Fitted temperature T = {temperature:.4f}")

    # Predict on test set
    t0       = time.perf_counter()
    test_emb = embedder.encode(test_texts, batch_size=256, show_progress_bar=False)
    raw_probs = clf.predict_proba(test_emb)
    cal_probs = apply_temperature(raw_probs, temperature)
    per_latency = (time.perf_counter() - t0) / len(examples)

    # Write raw
    n_correct_raw = _write_results(
        output_path, examples, raw_probs, label_names,
        per_latency, len(fit_texts), len(val_texts), train_time, temperature=1.0,
    )
    print(f"\nRaw    accuracy: {n_correct_raw}/{len(examples)} = "
          f"{n_correct_raw/len(examples)*100:.1f}%  → {output_path}")

    # Write calibrated
    n_correct_cal = _write_results(
        calibrated_output_path, examples, cal_probs, label_names,
        per_latency, len(fit_texts), len(val_texts), train_time, temperature=temperature,
    )
    print(f"Scaled accuracy: {n_correct_cal}/{len(examples)} = "
          f"{n_correct_cal/len(examples)*100:.1f}%  → {calibrated_output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input",              default="data/test.jsonl")
    parser.add_argument("--output",             default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--calibrated-output",  default=str(DEFAULT_CALIBRATED_OUTPUT_PATH))
    parser.add_argument("--label-names",        default=str(DEFAULT_LABEL_NAMES_PATH))
    parser.add_argument("--train-size",         type=int, default=None)
    parser.add_argument("--embed-model",        default=DEFAULT_EMBED_MODEL)
    args = parser.parse_args()

    run(
        input_path             = pathlib.Path(args.input),
        output_path            = pathlib.Path(args.output),
        calibrated_output_path = pathlib.Path(args.calibrated_output),
        label_names_path       = pathlib.Path(args.label_names),
        train_size             = args.train_size,
        embed_model            = args.embed_model,
    )
