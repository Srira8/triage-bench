"""Unit tests for llm_text classifier with a mocked Anthropic client."""

import json
from unittest.mock import MagicMock

from triage_bench.classifiers.llm_text import build_system_prompt, classify_one

# Small synthetic label set — no dependency on hand-written or live Banking77 names
FAKE_LABELS = [
    "activate_my_card",
    "card_arrival",
    "card_not_working",
    "change_pin",
    "exchange_rate",
    "passcode_forgotten",
    "pending_transfer",
    "top_up_failed",
]
FAKE_LABEL_TO_ID = {name: i for i, name in enumerate(FAKE_LABELS)}
FAKE_SYSTEM_PROMPT = build_system_prompt(FAKE_LABELS)


def _make_client(responses: list[str]) -> tuple[MagicMock, MagicMock]:
    """Return (client_mock, create_mock) where create_mock yields responses in order."""
    create_mock = MagicMock()
    call_iter = iter(responses)

    def _side_effect(**kwargs):
        text = next(call_iter)
        resp = MagicMock()
        resp.content = [MagicMock(text=text)]
        resp.usage.input_tokens = 100
        resp.usage.output_tokens = 20
        return resp

    create_mock.side_effect = _side_effect
    client = MagicMock()
    client.messages.create = create_mock
    return client, create_mock


def _ok(label_name: str, conf: float = 0.9) -> str:
    return json.dumps({"label": label_name, "confidence": conf})


class TestClassifyOneSuccess:
    def test_correct_prediction_fields(self):
        label_name = FAKE_LABELS[1]  # card_arrival
        client, create_mock = _make_client([_ok(label_name, 0.95)])
        result = classify_one(
            client, "test-model", "Where is my card?", 1, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )

        assert result["pred_label"] == 1
        assert result["pred_label_name"] == label_name
        assert result["confidence"] == 0.95
        assert result["true_label"] == 1
        assert result["true_label_name"] == label_name
        assert result["retried"] is False
        assert result["parse_error"] is None
        assert result["input_tokens"] == 100
        assert result["output_tokens"] == 20
        assert result["latency_s"] >= 0
        create_mock.assert_called_once()

    def test_strips_markdown_fence(self):
        label_name = FAKE_LABELS[0]
        fenced = f"```json\n{_ok(label_name)}\n```"
        client, _ = _make_client([fenced])
        result = classify_one(
            client, "test-model", "Hello", 0, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        assert result["pred_label"] == 0
        assert result["retried"] is False

    def test_model_name_passed_through(self):
        label_name = FAKE_LABELS[4]
        client, create_mock = _make_client([_ok(label_name)])
        classify_one(
            client, "my-custom-model", "text", 4, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        _, kwargs = create_mock.call_args
        assert kwargs["model"] == "my-custom-model"


class TestClassifyOneRetry:
    def test_retries_on_invalid_json(self):
        label_name = FAKE_LABELS[3]  # change_pin
        client, create_mock = _make_client(["not-valid-json{{{", _ok(label_name)])
        result = classify_one(
            client, "test-model", "I forgot my PIN", 3, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        assert result["retried"] is True
        assert result["pred_label"] == 3
        assert result["parse_error"] is None
        assert create_mock.call_count == 2

    def test_retries_on_unknown_label(self):
        label_name = FAKE_LABELS[5]  # passcode_forgotten
        client, create_mock = _make_client([
            _ok("made_up_intent"),
            _ok(label_name),
        ])
        result = classify_one(
            client, "test-model", "Forgot my passcode", 5, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        assert result["retried"] is True
        assert result["pred_label"] == 5
        assert result["parse_error"] is None
        assert create_mock.call_count == 2

    def test_records_error_after_two_failures(self):
        client, create_mock = _make_client(["garbage", "still garbage"])
        result = classify_one(
            client, "test-model", "Some text", 0, FAKE_LABELS[0],
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        assert result["retried"] is True
        assert result["pred_label"] is None
        assert result["parse_error"] is not None
        assert create_mock.call_count == 2

    def test_tokens_accumulate_across_retry(self):
        label_name = FAKE_LABELS[2]
        client, _ = _make_client(["bad json", _ok(label_name)])
        result = classify_one(
            client, "test-model", "text", 2, label_name,
            FAKE_SYSTEM_PROMPT, FAKE_LABEL_TO_ID,
        )
        assert result["input_tokens"] == 200
        assert result["output_tokens"] == 40
