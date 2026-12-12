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
