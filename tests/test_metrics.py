import pytest

from olympiad_ai.evaluation.metrics import Accuracy, format_rate, mcnemar_exact_p, wilson_interval


def test_wilson_known_values():
    lo, hi = wilson_interval(2, 50)  # 4%
    assert lo == pytest.approx(0.0110, abs=1e-3) and hi == pytest.approx(0.1346, abs=1e-3)


def test_wilson_edges():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(0, 50)
    assert lo == 0.0 and 0 < hi < 0.1


def test_accuracy_dict():
    d = Accuracy(5, 50).to_dict()
    assert d["rate"] == 0.1 and d["ci95_low"] < 0.1 < d["ci95_high"]


def test_mcnemar():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(5, 5) == 1.0
    assert mcnemar_exact_p(10, 0) < 0.01


def test_format_rate():
    assert format_rate(None) == "-"
    assert format_rate(0.04, 50).startswith("4.0% [1.1, 13.5]")
