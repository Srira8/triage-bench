"""LLM text classifier for Banking77 using the Anthropic API."""

import json
import os
import pathlib
import time

import anthropic

DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_LABEL_NAMES_PATH = pathlib.Path("data/label_names.json")


def load_label_names(path: pathlib.Path) -> list[str]:
    return json.loads(path.read_text())


def build_system_prompt(label_names: list[str]) -> str:
    label_list = "\n".join(f"- {name}" for name in label_names)
    return (
        f"You are an intent classifier for a banking assistant.\n\n"
        f"Classify customer messages into exactly one of these {len(label_names)} intents:\n"
        f"{label_list}\n\n"
        f"Respond with valid JSON only — no explanation, no markdown fence:\n"
        f'{{"label": "<intent_name>", "confidence": <float 0.0-1.0>}}'
    )


def _parse_response(text: str, label_to_id: dict[str, int]) -> dict:
    """Parse and validate a model response. Raises ValueError on bad output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```")[1]
        if stripped.startswith("json"):
            stripped = stripped[4:]
        stripped = stripped.strip()

    parsed = json.loads(stripped)

    if not isinstance(parsed, dict):
        raise ValueError("Response is not a JSON object")
    if "label" not in parsed or "confidence" not in parsed:
        raise ValueError(f"Missing required keys in: {parsed}")
    if parsed["label"] not in label_to_id:
        raise ValueError(f"Unknown label: {parsed['label']!r}")
    if not isinstance(parsed["confidence"], (int, float)):
        raise ValueError(f"confidence must be numeric, got: {parsed['confidence']!r}")

    return parsed


def classify_one(
    client: anthropic.Anthropic,
    model: str,
    text: str,
    true_label: int,
    true_label_name: str,
    system_prompt: str,
    label_to_id: dict[str, int],
) -> dict:
    """
    Classify a single example. Retries once on parse/validation failure.
    Returns a result dict with pred, confidence, latency, tokens, and retry flag.
    """
    user_prompt = f'Customer message: "{text}"'

    def _call() -> tuple[str, int, int, float]:
        t0 = time.perf_counter()
        resp = client.messages.create(
            model=model,
            max_tokens=64,
            system=[
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )
        latency = time.perf_counter() - t0
        return (
            resp.content[0].text,
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            latency,
        )

    raw, in_tok, out_tok, latency = _call()
    retried = False
    parse_error = None

    try:
        parsed = _parse_response(raw, label_to_id)
    except (json.JSONDecodeError, ValueError) as exc:
        parse_error = str(exc)
        retried = True
        raw, in_tok2, out_tok2, latency2 = _call()
        in_tok += in_tok2
        out_tok += out_tok2
        latency += latency2
        try:
            parsed = _parse_response(raw, label_to_id)
            parse_error = None
        except (json.JSONDecodeError, ValueError) as exc2:
            parsed = {"label": None, "confidence": None}
            parse_error = str(exc2)

    pred_name = parsed["label"]
    pred_id = label_to_id.get(pred_name) if pred_name else None

    return {
        "text": text,
        "true_label": true_label,
        "true_label_name": true_label_name,
        "pred_label": pred_id,
        "pred_label_name": pred_name,
        "confidence": parsed["confidence"],
        "latency_s": round(latency, 4),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "retried": retried,
        "parse_error": parse_error,
        # model is injected by run(); classify_one doesn't know it yet
    }


def run(
    input_path: pathlib.Path,
    output_path: pathlib.Path,
    label_names_path: pathlib.Path = DEFAULT_LABEL_NAMES_PATH,
    limit: int | None = None,
) -> None:
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
    client = anthropic.Anthropic()

    label_names = load_label_names(label_names_path)
    label_to_id = {name: i for i, name in enumerate(label_names)}
    system_prompt = build_system_prompt(label_names)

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
                system_prompt, label_to_id,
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
                f"pred={str(result['pred_label_name']):40s} "
                f"conf={result['confidence'] or 0:.2f}  "
                f"{result['latency_s']:.2f}s  "
                f"in={result['input_tokens']} out={result['output_tokens']}"
            )

    acc = correct / len(examples) * 100
    print(f"\nAccuracy: {correct}/{len(examples)} = {acc:.1f}%")
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--input", default="data/test.jsonl")
    parser.add_argument("--output", default="results/llm_text.jsonl")
    parser.add_argument("--label-names", default=str(DEFAULT_LABEL_NAMES_PATH))
    args = parser.parse_args()

    run(
        input_path=pathlib.Path(args.input),
        output_path=pathlib.Path(args.output),
        label_names_path=pathlib.Path(args.label_names),
        limit=args.limit,
    )
