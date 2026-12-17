"""Unit tests for embed_logreg — no HF downloads, no sentence-transformers needed."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from triage_bench.classifiers.embed_logreg import (
    apply_temperature,
    check_no_leakage,
    fit_temperature,
)


# ---------------------------------------------------------------------------
# Probabilities sum to 1
# ---------------------------------------------------------------------------

class TestProbabilitiesSumToOne:
    def _fit_predict(self, n_classes: int) -> np.ndarray:
        rng = np.random.default_rng(42)
        X_train = rng.standard_normal((n_classes * 10, 16))
        y_train = np.repeat(np.arange(n_classes), 10)
        X_test  = rng.standard_normal((20, 16))
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)
        return clf.predict_proba(X_test)

    def test_binary_probs_sum_to_one(self):
        probs = self._fit_predict(n_classes=2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_multiclass_probs_sum_to_one(self):
        probs = self._fit_predict(n_classes=77)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_all_probs_in_unit_interval(self):
        probs = self._fit_predict(n_classes=10)
        assert (probs >= 0).all() and (probs <= 1).all()


# ---------------------------------------------------------------------------
# Leakage detection
# ---------------------------------------------------------------------------

class TestLeakageDetection:
    def test_raises_on_overlap(self):
        with pytest.raises(RuntimeError, match="Data leakage"):
            check_no_leakage(
                test_texts={"hello", "world"},
                train_texts=["foo", "hello", "bar"],
            )

    def test_passes_when_no_overlap(self):
        check_no_leakage(
            test_texts={"hello", "world"},
            train_texts=["foo", "bar", "baz"],
        )

    def test_reports_correct_overlap_count(self):
        with pytest.raises(RuntimeError, match="2 test text"):
            check_no_leakage(
                test_texts={"a", "b", "c"},
                train_texts=["a", "b", "z"],
            )


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------

class TestTemperatureScaling:
    def _random_probs(self, n: int = 50, k: int = 5, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.dirichlet([0.5] * k, size=n)

    def test_argmax_unchanged_for_all_temperatures(self):
        probs    = self._random_probs()
        original = probs.argmax(axis=1)
        for T in [0.1, 0.5, 1.0, 2.0, 10.0]:
            scaled = apply_temperature(probs, T)
            np.testing.assert_array_equal(
                scaled.argmax(axis=1), original,
                err_msg=f"argmax changed at T={T}",
            )

    def test_probabilities_sum_to_one_after_scaling(self):
        for T in [0.5, 1.0, 2.0]:
            scaled = apply_temperature(self._random_probs(), T)
            np.testing.assert_allclose(scaled.sum(axis=1), 1.0, atol=1e-6)

    def test_T_gt_1_lowers_max_confidence(self):
        probs  = self._random_probs()
        scaled = apply_temperature(probs, temperature=3.0)
        # Every row's peak probability should be ≤ original (or equal if already 1)
        assert (scaled.max(axis=1) <= probs.max(axis=1) + 1e-9).all()

    def test_T_lt_1_raises_max_confidence(self):
        probs  = self._random_probs()
        scaled = apply_temperature(probs, temperature=0.3)
        assert (scaled.max(axis=1) >= probs.max(axis=1) - 1e-9).all()

    def test_T_equals_1_is_identity(self):
        probs  = self._random_probs()
        scaled = apply_temperature(probs, temperature=1.0)
        np.testing.assert_allclose(scaled, probs, atol=1e-6)

    def test_fit_temperature_returns_positive_scalar(self):
        rng        = np.random.default_rng(0)
        val_probs  = rng.dirichlet([0.5] * 10, size=100)
        val_labels = rng.integers(0, 10, size=100)
        T = fit_temperature(val_probs, val_labels)
        assert isinstance(T, float)
        assert T > 0

    def test_fit_temperature_reduces_nll_vs_T1(self):
        """Fitted T should give lower or equal NLL than T=1 on the same val set."""
        rng        = np.random.default_rng(1)
        # Sharply peaked (overconfident) probs → T>1 expected
        raw        = rng.dirichlet([5.0] + [0.1] * 9, size=200)
        val_labels = rng.integers(0, 10, size=200)
        T = fit_temperature(raw, val_labels)

        def nll_at(probs):
            log_p = np.log(probs[np.arange(200), val_labels] + 1e-10)
            return -log_p.mean()

        scaled = apply_temperature(raw, T)
        assert nll_at(scaled) <= nll_at(raw) + 1e-6
