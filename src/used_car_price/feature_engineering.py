"""Custom scikit-learn transformers for feature engineering."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin


class LogTransformer(BaseEstimator, TransformerMixin):
    """Apply log(1 + x) to numerical input data."""

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "LogTransformer":
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if np.any(X < 0):
            raise ValueError("LogTransformer requires non-negative values.")
        return np.log1p(X)
