import pytest

from evse_assistant import metrics


def test_normalize_and_match():
    assert metrics.normalize_answer("The Beatles!") == "beatles"
    assert metrics.is_correct("It was the Beatles.", ["The Beatles", "Beatles"])
    assert metrics.is_correct("Pelé", ["pele"])
    assert not metrics.is_correct("Beatlesque", ["beatles"])   # whole words only
    assert not metrics.is_correct("", ["x"])


def test_auroc():
    assert metrics.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert metrics.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert metrics.auroc([0.5, 0.5], [0, 1]) == 0.5
    assert metrics.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75


def test_youden_separates_perfectly():
    tau, j = metrics.youden_threshold([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert 0.2 < tau < 0.8 and j == 1.0


def test_hybrid_outcome():
    out = metrics.hybrid_outcome([0.1, 0.9, 0.95], [True, False, True], [True, True, False],
                                 [0.01, 0.01, 0.01], threshold=0.5)
    assert out["api_calls"] == 2 and out["fixed_by_api"] == 1 and out["broken_by_api"] == 1
    assert out["accuracy"] == pytest.approx(2 / 3)
    assert out["cost_usd"] == pytest.approx(0.02)


def test_tradeoff_curve_endpoints():
    curve = metrics.tradeoff_curve([0.1, 0.9], [True, False], [True, True], [0.01, 0.01])
    assert curve[0]["api_calls"] == 2 and curve[-1]["api_calls"] == 0


def test_loo_runs():
    acc = metrics.loo_hybrid_accuracy([0.1, 0.2, 0.8, 0.9], [True, True, False, False], [True] * 4)
    assert 0 <= acc <= 1
