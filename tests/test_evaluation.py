import numpy as np
import pytest

from used_car_price.evaluation import evaluate_regression

Y_TRUE = np.array([1000.0, 2000.0, 3000.0, 4000.0])


def test_evaluate_regression_perfect_predictions():
    # Perfect predictions have no error and a perfect ranking.
    metrics = evaluate_regression(Y_TRUE, Y_TRUE)

    assert metrics["Bias"] == pytest.approx(0)
    assert metrics["Deviance"] == pytest.approx(0)
    assert metrics["MAE"] == pytest.approx(0)
    assert metrics["RMSE"] == pytest.approx(0)
    assert metrics["R2"] == pytest.approx(1)
    assert metrics["Gini"] == pytest.approx(1)


@pytest.mark.parametrize(("factor", "expected_bias"), [(1.1, 0.1), (0.9, -0.1)])
def test_evaluate_regression_bias(factor, expected_bias):
    metrics = evaluate_regression(Y_TRUE, Y_TRUE * factor)

    assert metrics["Bias"] == pytest.approx(expected_bias)
    assert metrics["Gini"] == pytest.approx(1)


def test_evaluate_regression_reversed_ranking():
    metrics = evaluate_regression(Y_TRUE, Y_TRUE[::-1])

    assert metrics["Gini"] < 0
