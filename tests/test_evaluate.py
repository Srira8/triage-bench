"""Unit tests for ECE, AUROC, coverage accuracy, and bootstrap CI."""

import numpy as np
import pytest

from triage_bench.evaluate import (
    acc_at_coverage,
    bootstrap_accuracy_ci,
    compute_auroc,
    compute_ece,
)


class TestECE:
    def test_perfectly_calibrated_single_bin(self):
        # All in bin [0.6, 0.7): conf=0.65, 65% correct → acc ≈ conf
        n = 100
        confs = [0.65] * n
        correct = [True] * 65 + [False] * 35
        ece = compute_ece(correct, confs)
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_always_overconfident(self):
        # All confidence=0.95, none correct → ECE = |0.0 - 0.95| = 0.95
        n = 20
        confs = [0.95] * n
        correct = [False] * n
        ece = compute_ece(correct, confs)
        assert ece == pytest.approx(0.95, abs=1e-9)

    def test_always_underconfident(self):
        # All confidence=0.05, all correct → ECE = |1.0 - 0.05| = 0.95
        n = 20
        confs = [0.05] * n
        correct = [True] * n
        ece = compute_ece(correct, confs)
        assert ece == pytest.approx(0.95, abs=1e-9)

    def test_ece_in_unit_interval(self):
        rng = np.random.default_rng(0)
        confs   = rng.uniform(0, 1, 200).tolist()
        correct = rng.integers(0, 2, 200).astype(bool).tolist()
        ece = compute_ece(correct, confs)
        assert 0.0 <= ece <= 1.0

    def test_two_bins_weighted_correctly(self):
        # Bin [0.1, 0.2): 10 examples, conf=0.15, 2 correct  → |0.2  - 0.15| * 0.5 = 0.025
        # Bin [0.8, 0.9): 10 examples, conf=0.85, 9 correct  → |0.9  - 0.85| * 0.5 = 0.025
        # ECE = 0.05
        correct = [True] * 2  + [False] * 8  + [True] * 9  + [False] * 1
        confs   = [0.15] * 10                + [0.85] * 10
        ece = compute_ece(correct, confs)
        assert ece == pytest.approx(0.05, abs=1e-9)

    def test_right_edge_included_in_last_bin(self):
        # confidence=1.0 should fall in the last bin, not be lost
        confs   = [1.0] * 10
        correct = [True] * 10
        ece = compute_ece(correct, confs)
        # Last bin: acc=1.0, conf=1.0 → ECE=0
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_empty_bins_do_not_affect_ece(self):
        # Only two bins populated; others empty (10 examples each)
        confs   = [0.25] * 10 + [0.75] * 10
        correct = [True] * 5 + [False] * 5 + [True] * 7 + [False] * 3
        # bin [0.2,0.3): n=10, acc=0.5,  conf=0.25 → |0.5-0.25|  * 0.5 = 0.125
        # bin [0.7,0.8): n=10, acc=0.7,  conf=0.75 → |0.7-0.75|  * 0.5 = 0.025
        ece = compute_ece(correct, confs)
        assert ece == pytest.approx(0.15, abs=1e-9)


class TestAUROC:
    def test_perfect_separation_gives_auroc_1(self):
        # All correct answers rank above all wrong ones
        is_correct  = [True]  * 10 + [False] * 10
        confidences = [0.90]  * 10 + [0.30]  * 10
        assert compute_auroc(is_correct, confidences) == pytest.approx(1.0)

    def test_worst_case_gives_auroc_0(self):
        # All wrong answers rank above all correct ones
        is_correct  = [True]  * 10 + [False] * 10
        confidences = [0.30]  * 10 + [0.90]  * 10
        assert compute_auroc(is_correct, confidences) == pytest.approx(0.0)

    def test_random_is_near_0_5(self):
        rng = np.random.default_rng(99)
        is_correct  = rng.integers(0, 2, 200).astype(bool).tolist()
        confidences = rng.uniform(0, 1, 200).tolist()
        auroc = compute_auroc(is_correct, confidences)
        assert 0.3 < auroc < 0.7   # random should be near 0.5

    def test_all_correct_returns_nan(self):
        import math
        is_correct  = [True] * 20
        confidences = [0.8]  * 20
        assert math.isnan(compute_auroc(is_correct, confidences))


class TestAccAtCoverage:
    def test_top_80_pct_all_correct(self):
        # 10 examples: 8 high-confidence correct, 2 low-confidence wrong
        is_correct  = [True]  * 8 + [False] * 2
        confidences = [0.9]   * 8 + [0.2]   * 2
        assert acc_at_coverage(is_correct, confidences, 0.80) == pytest.approx(1.0)

    def test_full_coverage_equals_accuracy(self):
        is_correct  = [True, False, True, True, False]
        confidences = [0.9,  0.8,   0.7,  0.6,  0.5]
        assert acc_at_coverage(is_correct, confidences, 1.0) == pytest.approx(0.6)

    def test_sorted_by_confidence_not_order(self):
        # The two most confident are wrong; accurate answer is lower-confidence
        is_correct  = [False, False, True, True]
        confidences = [0.95,  0.90,  0.60, 0.55]
        # 50% coverage keeps top 2 → both wrong → 0.0
        assert acc_at_coverage(is_correct, confidences, 0.50) == pytest.approx(0.0)


class TestBootstrapCI:
    def test_ci_width_shrinks_with_more_data(self):
        rng = np.random.default_rng(1)
        correct_small = rng.integers(0, 2, 50).astype(bool).tolist()
        correct_large = rng.integers(0, 2, 500).astype(bool).tolist()
        lo_s, hi_s = bootstrap_accuracy_ci(correct_small)
        lo_l, hi_l = bootstrap_accuracy_ci(correct_large)
        assert (hi_s - lo_s) > (hi_l - lo_l)

    def test_ci_contains_true_accuracy(self):
        # All correct → true accuracy = 1.0; CI should contain 1.0
        correct = [True] * 100
        lo, hi = bootstrap_accuracy_ci(correct)
        assert lo <= 1.0 <= hi

    def test_ci_is_ordered(self):
        rng = np.random.default_rng(2)
        correct = rng.integers(0, 2, 200).astype(bool).tolist()
        lo, hi = bootstrap_accuracy_ci(correct)
        assert lo < hi
