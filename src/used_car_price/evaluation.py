"""Metrics for evaluating predictions and measuring feature importance."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    auc,
    mean_absolute_error,
    mean_gamma_deviance,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


def gini_coefficient(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Gini coefficient of the actual values ranked by the predictions.

    Parameters
    ----------
    y_true : ArrayLike
        Actual values.
    y_pred : ArrayLike
        Predicted values used to rank the observations.

    Returns
    -------
    float
        Gini coefficient, which is higher for a better ranking.
    """
    y_true = np.asarray(y_true, dtype=float)
    order = np.argsort(y_pred)

    # Lorenz curve: cumulative share of the actual values, ordered by prediction
    cumulative_share = np.cumsum(y_true[order]) / y_true.sum()
    population_share = np.linspace(0, 1, len(y_true))

    return 1 - 2 * auc(population_share, cumulative_share)


def evaluate_regression(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute bias, error and ranking metrics for a set of predictions.

    Parameters
    ----------
    y_true : ArrayLike
        Actual prices.
    y_pred : ArrayLike
        Predicted prices.

    Returns
    -------
    dict[str, float]
        Relative bias, mean Gamma deviance, MAE, RMSE, R2 and normalised Gini.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return {
        "Bias": float(y_pred.mean() / y_true.mean() - 1),
        "Deviance": float(mean_gamma_deviance(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Gini": float(
            gini_coefficient(y_true, y_pred) / gini_coefficient(y_true, y_true)
        ),
    }


def summarise_search(search: GridSearchCV) -> dict[str, float]:
    """Mean and standard deviation of the best cross-validated deviance.

    Parameters
    ----------
    search : GridSearchCV
        Fitted grid search scored with negative mean Gamma deviance.

    Returns
    -------
    dict[str, float]
        CV deviance of the best parameters and its spread across folds.
    """
    results = search.cv_results_
    best = search.best_index_
    return {
        "CV deviance": float(-results["mean_test_score"][best]),
        "CV std": float(results["std_test_score"][best]),
    }


def tabulate_cv_results(search: GridSearchCV) -> pd.DataFrame:
    """Cross-validated deviance of every candidate, best first.

    Parameters
    ----------
    search : GridSearchCV
        Fitted grid search scored with negative mean Gamma deviance.

    Returns
    -------
    pd.DataFrame
        One row per hyperparameter combination, with its mean CV deviance
        and standard deviation across folds.
    """
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame(list(results["params"]))
    table.columns = [col.removeprefix("model__") for col in table.columns]
    table["CV deviance"] = -results["mean_test_score"]
    table["CV std"] = results["std_test_score"]
    return table.sort_values("CV deviance", kind="stable").reset_index(drop=True)


def compute_importances(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 1209,
) -> pd.DataFrame:
    """Permutation importance of every feature for each model.

    Parameters
    ----------
    models : dict[str, Pipeline]
        Fitted models, keyed by display name.
    X : pd.DataFrame
        Features of the evaluation set.
    y : pd.Series
        Target of the evaluation set.
    random_state : int
        Seed for shuffling the features.

    Returns
    -------
    pd.DataFrame
        Mean increase in Gamma deviance when each feature is shuffled,
        with its standard deviation across repeats.
    """

    importances = {}
    for name, model in models.items():
        result = permutation_importance(
            model,
            X,
            y,
            scoring="neg_mean_gamma_deviance",
            n_repeats=5,
            random_state=random_state,
        )
        importances[name] = result.importances_mean
        importances[f"{name} std"] = result.importances_std

    return pd.DataFrame(importances, index=X.columns)
