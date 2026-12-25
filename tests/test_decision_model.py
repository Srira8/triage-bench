"""Unit tests for decision_model classifier with a mocked Decisions API client."""

from unittest.mock import MagicMock, patch

from triage_bench.classifiers.decision_model import classify_one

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
_INPUT_COST_PER_TOKEN = 0.10 / 1_000_000


def _make_response(label_name: str, probs: dict | None = None, in_tok: int = 500) -> MagicMock:
    if probs is None:
        rest = (1 - 0.9) / (len(FAKE_LABELS) - 1)
        probs = {name: (0.9 if name == label_name else rest) for name in FAKE_LABELS}

    answer = MagicMock()
    answer.choice = label_name
    answer.probabilities = probs
    answer.confidence = probs[label_name]

    response = MagicMock()
    response.answers = {"intent": answer}
    response.usage.total_input_tokens = in_tok
    return response


def _make_client(label_name: str, probs: dict | None = None, in_tok: int = 500) -> MagicMock:
    client = MagicMock()
    client.decisions.create.return_value = _make_response(label_name, probs, in_tok)
    return client


class TestClassifyOneSuccess:
    def test_correct_prediction_fields(self):
        label_name = FAKE_LABELS[1]  # card_arrival
        client = _make_client(label_name, in_tok=600)
        result = classify_one(
            client, "gemini-decision-2", "Where is my card?",
            1, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
        )

        assert result["pred_label"] == 1
        assert result["pred_label_name"] == label_name
        assert result["true_label"] == 1
        assert result["true_label_name"] == label_name
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["input_tokens"] == 600
        assert result["output_tokens"] == 0
        assert result["cost"] == round(600 * _INPUT_COST_PER_TOKEN, 8)
        assert result["latency_s"] >= 0
        assert result["retried"] is False
        assert result["parse_error"] is None
        assert set(result["all_probs"].keys()) == set(FAKE_LABELS)
        client.decisions.create.assert_called_once()

    def test_all_probs_present_for_all_labels(self):
        label_name = FAKE_LABELS[0]
        client = _make_client(label_name)
        result = classify_one(
            client, "gemini-decision-2", "Hello",
            0, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
        )
        assert set(result["all_probs"].keys()) == set(FAKE_LABELS)

    def test_cost_scales_with_tokens(self):
        label_name = FAKE_LABELS[2]
        client = _make_client(label_name, in_tok=1_000_000)
        result = classify_one(
            client, "gemini-decision-2", "text",
            2, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
        )
        assert abs(result["cost"] - 0.10) < 1e-9

    def test_confidence_equals_pred_probability(self):
        label_name = FAKE_LABELS[4]  # exchange_rate
        probs = {name: (0.75 if name == label_name else 0.25 / 7) for name in FAKE_LABELS}
        client = _make_client(label_name, probs=probs)
        result = classify_one(
            client, "gemini-decision-2", "What is the exchange rate?",
            4, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
        )
        assert abs(result["confidence"] - round(0.75, 6)) < 1e-6

    def test_model_passed_to_decisions_create(self):
        label_name = FAKE_LABELS[0]
        client = _make_client(label_name)
        classify_one(
            client, "gemini-decision-2", "text",
            0, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
        )
        _, kwargs = client.decisions.create.call_args
        assert kwargs["model"] == "gemini-decision-2"


class TestClassifyOneRetry:
    def test_retries_on_rate_limit_error(self):
        label_name = FAKE_LABELS[3]  # change_pin
        response = _make_response(label_name, in_tok=500)

        call_count = 0

        def _side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("429 Too Many Requests: rate limit exceeded")
            return response

        client = MagicMock()
        client.decisions.create.side_effect = _side_effect

        with patch("triage_bench.classifiers.decision_model.time.sleep"):
            result = classify_one(
                client, "gemini-decision-2", "Change my PIN",
                3, label_name, FAKE_LABELS, FAKE_LABEL_TO_ID,
            )

        assert result["retried"] is True
        assert result["pred_label"] == 3
        assert client.decisions.create.call_count == 2

    def test_raises_after_max_retries(self):
        import pytest

        client = MagicMock()
        client.decisions.create.side_effect = Exception("429 quota exceeded")

        with patch("triage_bench.classifiers.decision_model.time.sleep"):
            with pytest.raises(RuntimeError, match="API call failed"):
                classify_one(
                    client, "gemini-decision-2", "text",
                    0, FAKE_LABELS[0], FAKE_LABELS, FAKE_LABEL_TO_ID,
                    max_retries=3,
                )

        assert client.decisions.create.call_count == 3

    def test_non_rate_limit_error_raises_immediately(self):
        import pytest

        client = MagicMock()
        client.decisions.create.side_effect = Exception("500 Internal Server Error")

        with pytest.raises(RuntimeError):
            classify_one(
                client, "gemini-decision-2", "text",
                0, FAKE_LABELS[0], FAKE_LABELS, FAKE_LABEL_TO_ID,
            )

        client.decisions.create.assert_called_once()
