"""Gemini Decision-2 classifier for Banking77 using the Decisions API."""

import json
import os
import pathlib
import time

from google import genai

DEFAULT_MODEL = "gemini-decision-2"
DEFAULT_LABEL_NAMES_PATH = pathlib.Path("data/label_names.json")
# $0.10 per 1M input tokens; output tokens are always 0 for the Decisions API
_INPUT_COST_PER_TOKEN = 0.10 / 1_000_000


def load_label_names(path: pathlib.Path) -> list[str]:
    return json.loads(path.read_text())


def _make_client() -> genai.Client:
    api_key = os.environ["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def classify_one(
    client: genai.Client,
    model: str,
    text: str,
    true_label: int,
    true_label_name: str,
    label_names: list[str],
    label_to_id: dict[str, int],
    max_retries: int = 5,
) -> dict:
    """Classify a single example via the Decisions API. Retries on rate-limit errors."""
    question = {
        "type": "choice",
        "instructions": "What is the intent of this banking customer message?",
        "criteria": {name: name for name in label_names},
    }

    retried = False
    t0 = latency = 0.0
    result = None

    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            result = client.decisions.create(
                model=model,
                input=text,
                questions={"intent": question},
            )
            latency = time.perf_counter() - t0
            break
        except Exception as exc:
            err = str(exc)
            is_rate_limit = (
                "429" in err
                or "quota" in err.lower()
                or "rate" in err.lower()
                or "resourceexhausted" in type(exc).__name__.lower()
            )
            if is_rate_limit and attempt < max_retries - 1:
                retried = True
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"API call failed after {attempt + 1} attempt(s): {exc}") from exc

    answer = result.answers["intent"]
    pred_name = answer.choice
    pred_id = label_to_id[pred_name]
    probs = dict(answer.probabilities)
    confidence = float(probs.get(pred_name, answer.confidence))
    in_tok = result.usage.total_input_tokens
    cost = round(in_tok * _INPUT_COST_PER_TOKEN, 8)

    return {
        "text": text,
        "true_label": true_label,
        "true_label_name": true_label_name,
        "pred_label": pred_id,
        "pred_label_name": pred_name,
        "confidence": round(confidence, 6),
        "latency_s": round(latency, 4),
        "input_tokens": in_tok,
        "output_tokens": 0,
        "cost": cost,
        "retried": retried,
        "parse_error": None,
        "all_probs": {k: round(float(v), 6) for k, v in probs.items()},
    }


def run(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    label_names_path: pathlib.Path = DEFAULT_LABEL_NAMES_PATH,
    limit: int | None = None,
) -> None:
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    client = _make_client()

    label_names = load_label_names(label_names_path)
    label_to_id = {name: i for i, name in enumerate(label_names)}

    examples = [json.loads(line) for line in input_path.read_text().splitlines() if line.strip()]
    if limit is not None:
        examples = examples[:limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    correct = 0
    with output_path.open("w") as f:
        for i, ex in enumerate(examples, 1):
            result = classify_one(
                client, model,
                ex["text"], ex["label"], ex["label_name"],
                label_names, label_to_id,
            )
            result["model"] = model
            f.write(json.dumps(result) + "\n")
            f.flush()

            correct += result["pred_label"] == result["true_label"]
            status = "✓" if result["pred_label"] == result["true_label"] else "✗"
            retry_flag = " [retry]" if result["retried"] else ""
            print(
                f"[{i:>3}/{len(examples)}] {status}{retry_flag} "
                f"true={result['true_label_name']:40s} "
                f"pred={result['pred_label_name']:40s} "
                f"conf={result['confidence']:.2f}  "
                f"{result['latency_s']:.2f}s  "
                f"cost=${result['cost']:.6f}"
            )

    acc = correct / len(examples) * 100
    print(f"\nAccuracy: {correct}/{len(examples)} = {acc:.1f}%")
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--input", default="data/test.jsonl")
    parser.add_argument("--output", default="results/decision_model.jsonl")
    parser.add_argument("--label-names", default=str(DEFAULT_LABEL_NAMES_PATH))
    args = parser.parse_args()

    run(
        input_path=pathlib.Path(args.input),
        output_path=pathlib.Path(args.output),
        label_names_path=pathlib.Path(args.label_names),
        limit=args.limit,
    )
