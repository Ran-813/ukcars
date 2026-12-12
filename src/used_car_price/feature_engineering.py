import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class LogTransformer(BaseEstimator, TransformerMixin):
    # Apply log(1 + x) to numerical input data.

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(X)
