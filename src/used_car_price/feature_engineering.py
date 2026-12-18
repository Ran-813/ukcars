"""Custom scikit-learn transformers for feature engineering."""

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin


class LogTransformer(BaseEstimator, TransformerMixin):
    """Apply log(1 + x) to non-negative numerical data.

    The transformer is not used in the final pipelines: the GLM's splines
    already capture non-linear feature effects, and LightGBM's splits are
    unaffected by monotonic transformations.
    """

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "LogTransformer":
        """Return the transformer unchanged, as no parameters are learned.

        Parameters
        ----------
        X : ArrayLike
            Input data.
        y : ArrayLike or None
            Ignored, present for scikit-learn compatibility.

        Returns
        -------
        LogTransformer
            The transformer itself.
        """
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Apply log(1 + x) element-wise, keeping missing values as NaN.

        Parameters
        ----------
        X : ArrayLike
            Non-negative input data.

        Returns
        -------
        np.ndarray
            Log-transformed data.

        Raises
        ------
        ValueError
            If any value is negative.
        """
        X = np.asarray(X, dtype=float)
        if np.any(X < 0):
            raise ValueError("LogTransformer requires non-negative values.")
        return np.log1p(X)
