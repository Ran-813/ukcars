import numpy as np
import pytest

from used_car_price.feature_engineering import LogTransformer


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0),
        (1, np.log(2)),
        (9, np.log(10)),
    ],
)
def test_log_transformer(value, expected):
    transformer = LogTransformer()

    X = np.array([[value]])
    transformed = transformer.fit_transform(X)

    np.testing.assert_allclose(
        transformed,
        np.array([[expected]]),
    )


def test_log_transformer_keeps_missing_values():
    X = np.array([[np.nan, 1.0]])
    result = LogTransformer().fit_transform(X)

    assert np.isnan(result[0, 0])
    assert result[0, 1] == pytest.approx(np.log(2))


def test_log_transformer_rejects_negative_values():
    with pytest.raises(ValueError):
        LogTransformer().fit_transform(np.array([[-1.0]]))
