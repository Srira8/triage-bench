import json
import pathlib
import subprocess
import sys


def _build(tmp_path):
    subprocess.run([sys.executable, "-m", "triage_bench.data"], check=True, cwd=tmp_path)
    rows = [json.loads(l) for l in (tmp_path / "data/test.jsonl").read_text().splitlines()]
    names = json.loads((tmp_path / "data/label_names.json").read_text())
    return rows, names


def test_output_exists_and_has_required_fields(tmp_path):
    rows, names = _build(tmp_path)
    assert len(rows) == 300
    for row in rows:
        assert "text" in row
        assert "label" in row
        assert "label_name" in row


def test_first_50_rows_have_at_least_20_distinct_labels(tmp_path):
    rows, _ = _build(tmp_path)
    distinct = {r["label"] for r in rows[:50]}
    assert len(distinct) >= 20, f"Only {len(distinct)} distinct labels in first 50 rows"


def test_label_name_matches_dataset_names(tmp_path):
    rows, names = _build(tmp_path)
    for row in rows[:5]:
        assert row["label_name"] == names[row["label"]], (
            f"label={row['label']} has name {names[row['label']]!r} "
            f"but row says {row['label_name']!r}"
        )
