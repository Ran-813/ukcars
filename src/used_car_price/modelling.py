"""Model pipelines and hyperparameter tuning for the GLM and LightGBM."""

import numpy as np
import pandas as pd
from glum import GeneralizedLinearRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

# Seed for the train/test split, cross-validation and estimators
RANDOM_STATE = 1209

NUMERICAL_FEATURES = ["year", "mileage", "tax", "mpg", "engineSize"]
CATEGORICAL_FEATURES = ["model", "transmission", "fuelType", "brand"]

# Hyperparameter grids searched with cross-validation
GLM_PARAM_GRID: dict[str, list[float]] = {
    "model__alpha": np.logspace(-8, -2, 7).tolist(),
    "model__l1_ratio": [0.0, 0.5, 1.0],
}

LGBM_PARAM_GRID: dict[str, list[float]] = {
    "model__learning_rate": [0.05, 0.1],
    "model__n_estimators": [500, 1000, 2000],
    "model__num_leaves": [63, 127, 255],
    "model__min_child_weight": [1, 100],
}


def build_preprocessor(numerical_transformer: Pipeline) -> ColumnTransformer:
    """Combine numerical, missing-indicator and categorical transformations.

    Parameters
    ----------
    numerical_transformer : Pipeline
        Model-specific transformation of the numerical features.

    Returns
    -------
    ColumnTransformer
        Preprocessor that is fitted on the training data only.
    """
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_FEATURES),
            ("missing", MissingIndicator(error_on_new=False), NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def build_glm_pipeline() -> Pipeline:
    """Create a Gamma GLM with a log link and spline-transformed features.

    Returns
    -------
    Pipeline
        Unfitted preprocessing and GLM pipeline.
    """
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "spline",
                SplineTransformer(
                    n_knots=5, degree=3, knots="quantile", extrapolation="linear"
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    model = GeneralizedLinearRegressor(
        family="gamma", link="log", random_state=RANDOM_STATE
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_transformer)),
            ("model", model),
        ]
    )


def build_lgbm_pipeline() -> Pipeline:
    """Create a LightGBM model with a Gamma objective.

    Returns
    -------
    Pipeline
        Unfitted preprocessing and LightGBM pipeline.
    """
    numerical_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    model = LGBMRegressor(
        objective="gamma",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_transformer)),
            ("model", model),
        ]
    )


def tune_model(
    pipeline: Pipeline,
    param_grid: dict[str, list[float]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> GridSearchCV:
    """Tune a pipeline by grid search with 5-fold cross-validation.

    Parameters
    ----------
    pipeline : Pipeline
        Unfitted model pipeline.
    param_grid : dict[str, list[float]]
        Hyperparameter values to search.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.

    Returns
    -------
    GridSearchCV
        Fitted search, refitted on all training data with the best parameters.
    """
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_mean_gamma_deviance",
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search
