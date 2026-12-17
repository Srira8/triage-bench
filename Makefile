.PHONY: setup test run run-llm run-llm-pilot run-embed evaluate

setup:
	uv venv
	uv pip install -e ".[dev]"

test:
	uv run pytest tests/ -v

run:
	uv run python -m triage_bench.data

run-llm-pilot:
	uv run python -m triage_bench.classifiers.llm_text \
		--input data/test.jsonl \
		--output results/llm_text_pilot.jsonl \
		--limit 10

run-llm:
	uv run python -m triage_bench.classifiers.llm_text \
		--input data/test.jsonl \
		--output results/llm_text.jsonl

run-embed:
	uv run python -m triage_bench.classifiers.embed_logreg \
		--input data/test.jsonl \
		--output results/embed_logreg.jsonl \
		--calibrated-output results/embed_logreg_calibrated.jsonl

evaluate:
	uv run python -m triage_bench.evaluate
