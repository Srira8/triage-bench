"""Load Banking77 and save a stratified 300-example test split to data/test.jsonl."""

import json
import pathlib
import random

from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
N_SAMPLES = 300
OUT_PATH = pathlib.Path("data/test.jsonl")
LABEL_NAMES_PATH = pathlib.Path("data/label_names.json")


def build_test_set():
    ds = load_dataset("PolyAI/banking77", split="test")
    label_names: list[str] = ds.features["label"].names
    texts = ds["text"]
    labels = ds["label"]

    _, sample_idx = train_test_split(
        range(len(texts)),
        test_size=N_SAMPLES,
        stratify=labels,
        random_state=SEED,
    )

    rng = random.Random(SEED)
    rng.shuffle(sample_idx)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for i in sample_idx:
            f.write(json.dumps({
                "text": texts[i],
                "label": labels[i],
                "label_name": label_names[labels[i]],
            }) + "\n")

    LABEL_NAMES_PATH.write_text(json.dumps(label_names, indent=2))

    print(f"Saved {N_SAMPLES} examples to {OUT_PATH}")
    print(f"Saved {len(label_names)} label names to {LABEL_NAMES_PATH}")

    # Print 10 random rows so the mapping can be verified by eye
    rows = [json.loads(l) for l in OUT_PATH.read_text().splitlines()]
    sample = random.Random(SEED + 1).sample(rows, 10)
    print("\n--- 10 random rows (text | label | label_name) ---")
    for r in sample:
        print(f"  {r['text'][:60]:<60s} | {r['label']:>2} | {r['label_name']}")


if __name__ == "__main__":
    build_test_set()
