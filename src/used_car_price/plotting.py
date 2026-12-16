"""Plotting functions for data exploration, model evaluation and interpretation"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.inspection import partial_dependence
from sklearn.pipeline import Pipeline


def plot_distribution(values: pd.Series, xlabel: str, title: str) -> Figure:
    """Plot the distribution of a variable.

    Parameters
    ----------
    values : pd.Series
        Values to plot.
    xlabel : str
        Label for the x-axis.
    title : str
        Title of the plot.

    Returns
    -------
    Figure
        Histogram of the values.
    """

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(x=values, bins=50, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of cars")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_price_by_category(
    df: pd.DataFrame, column: str, max_categories: int = 15
) -> Figure:
    """Plot price distributions by category, sorted by median price.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing ``price`` and the categorical column.
    column : str
        Categorical column to group by.
    max_categories : int
        Number of most frequent categories to show.

    Returns
    -------
    Figure
        Box plots of price for each category.
    """
    frequent = df[column].value_counts().head(max_categories).index
    subset = df[df[column].isin(frequent)]
    order = subset.groupby(column)["price"].median().sort_values().index

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=subset, x=column, y="price", order=order, ax=ax)
    ax.set_xlabel(column)
    ax.set_ylabel("Price (£)")
    ax.set_title(f"Used car prices by {column}, sorted by median price")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def plot_price_relationships(df: pd.DataFrame, features: dict[str, str]) -> Figure:
    """Scatter price against numerical features, one panel each.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing ``price`` and the numerical features.
    features : dict[str, str]
        Features to plot, mapped to their axis labels.

    Returns
    -------
    Figure
        Side-by-side scatter plots with a shared price axis.
    """
    fig, axes = plt.subplots(
        1, len(features), figsize=(6 * len(features), 5), sharey=True
    )
    for ax, (feature, label) in zip(axes, features.items()):
        ax.scatter(df[feature], df["price"], alpha=0.1, s=5)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Price (£)")
    fig.tight_layout()
    return fig


def plot_predicted_vs_actual(
    y_true: pd.Series, predictions: dict[str, np.ndarray]
) -> Figure:
    """Scatter predicted against actual prices, one panel per model.

    Parameters
    ----------
    y_true : pd.Series
        Actual prices.
    predictions : dict[str, np.ndarray]
        Predicted prices, keyed by model name.

    Returns
    -------
    Figure
        Side-by-side panels with common log-scaled axes.
    """
    fig, axes = plt.subplots(
        1, len(predictions), figsize=(14, 6), sharex=True, sharey=True
    )
    low = min(y_true.min(), *(pred.min() for pred in predictions.values()))
    high = max(y_true.max(), *(pred.max() for pred in predictions.values()))

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.scatter(y_true, y_pred, alpha=0.2, s=5)
        ax.plot([low, high], [low, high], "r--", label="Perfect prediction")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("Actual price (£, log scale)")
        ax.set_ylabel("Predicted price (£, log scale)")
        ax.legend()

    fig.suptitle("Predicted vs actual used car prices on the test set")
    fig.tight_layout()
    return fig


def _plot_partial_dependence_panel(
    ax: Axes, models: dict[str, Pipeline], X: pd.DataFrame, feature: str
) -> None:
    """Draw the partial dependence of one feature for all models.

    Parameters
    ----------
    ax : Axes
        Axis to draw on.
    models : dict[str, Pipeline]
        Fitted models, keyed by model name.
    X : pd.DataFrame
        Data over which predictions are averaged.
    feature : str
        Feature to plot.
    """
    is_numeric = pd.api.types.is_numeric_dtype(X[feature])
    X_plot = X.astype({feature: float}) if is_numeric else X

    for name, model in models.items():
        result = partial_dependence(
            model,
            X_plot,
            features=[feature],
            categorical_features=None if is_numeric else [feature],
            grid_resolution=50,
            kind="average",
        )
        curve = pd.Series(result["average"][0], index=result["grid_values"][0])

        if is_numeric:
            ax.plot(curve.index, curve, label=name)
        else:
            order = X[feature].value_counts().head(15).index
            ax.plot(order, curve.loc[order], "o", label=name)

    ax.set_title(feature)
    if pd.api.types.is_integer_dtype(X[feature]):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if not is_numeric:
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")


def plot_partial_dependence(
    models: dict[str, Pipeline], X: pd.DataFrame, features: list[str]
) -> Figure:
    """Plot the partial dependence of each feature for all models.

    Numerical features are shown in the top row and categorical features in
    the bottom row, with one legend for the whole figure.

    Parameters
    ----------
    models : dict[str, Pipeline]
        Fitted models, keyed by model name.
    X : pd.DataFrame
        Data over which predictions are averaged.
    features : list[str]
        Features to plot, one panel each.

    Returns
    -------
    Figure
        Partial dependence plots arranged by feature type.
    """
    numerical = [f for f in features if pd.api.types.is_numeric_dtype(X[f])]
    categorical = [f for f in features if f not in numerical]
    rows = [group for group in (numerical, categorical) if group]

    fig = plt.figure(figsize=(15, 4.5 * len(rows)), layout="constrained")
    subfigs = fig.subfigures(len(rows), 1, squeeze=False)[:, 0]

    row_axes = []
    for subfig, group in zip(subfigs, rows):
        axes = subfig.subplots(1, len(group), squeeze=False)[0]
        for ax, feature in zip(axes, group):
            _plot_partial_dependence_panel(ax, models, X, feature)
        axes[0].set_ylabel("Average predicted price (£)")
        row_axes.append(axes)

    handles, labels = row_axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels))
    return fig
