.PHONY: setup test run run-llm run-llm-pilot run-embed run-decision evaluate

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

run-decision:
	uv run python -m triage_bench.classifiers.decision_model \
		--input data/test.jsonl \
		--output results/decision_model.jsonl

evaluate:
	uv run python -m triage_bench.evaluate
