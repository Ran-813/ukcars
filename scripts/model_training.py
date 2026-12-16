"""Train, evaluate and interpret the GLM and LightGBM models."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from used_car_price.data import PROJECT_ROOT
from used_car_price.evaluation import (
    compute_importances,
    evaluate_regression,
    summarise_search,
    tabulate_cv_results,
)
from used_car_price.modelling import (
    GLM_PARAM_GRID,
    LGBM_PARAM_GRID,
    RANDOM_STATE,
    build_glm_pipeline,
    build_lgbm_pipeline,
    tune_model,
)
from used_car_price.plotting import plot_partial_dependence, plot_predicted_vs_actual

DATA_PATH = PROJECT_ROOT / "data" / "prepared_v1.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def main() -> None:
    """Run the modelling workflow from the prepared data."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the prepared data and hold out 15% as the test set
    df = pd.read_parquet(DATA_PATH)
    X = df.drop(columns=["price"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE
    )
    print(f"Training set: {len(X_train)} cars, test set: {len(X_test)} cars")

    # 2. Tune both models with 5-fold cross-validation on the training set
    searches = {
        "GLM": tune_model(build_glm_pipeline(), GLM_PARAM_GRID, X_train, y_train),
        "LightGBM": tune_model(
            build_lgbm_pipeline(), LGBM_PARAM_GRID, X_train, y_train
        ),
    }
    cv_tables = {}
    for name, search in searches.items():
        print(f"\n{name} best parameters: {search.best_params_}")
        cv_tables[name] = tabulate_cv_results(search)
        cv_tables[name].round({"CV deviance": 5, "CV std": 5}).to_csv(
            REPORTS_DIR / f"cv_results_{name.lower()}.csv", index=False
        )

    # Compare the tuned models on cross-validated deviance
    cv_summary = pd.DataFrame(
        {name: summarise_search(search) for name, search in searches.items()}
    ).T
    deviance = cv_summary["CV deviance"]
    gap = deviance["GLM"] - deviance["LightGBM"]
    print("\nCross-validation comparison")
    print(cv_summary.round(5))
    print(f"Reduction in CV deviance: {gap / deviance['GLM']:.1%}")
    print(f"Gap in fold standard deviations: {gap / cv_summary['CV std'].max():.1f}")

    # Spread of the three best LightGBM configurations
    lgbm_cv = cv_tables["LightGBM"]
    spread = lgbm_cv["CV deviance"].iloc[2] - lgbm_cv["CV deviance"].iloc[0]
    print(
        "LightGBM top 3 spread in fold standard deviations: "
        f"{spread / lgbm_cv['CV std'].iloc[0]:.2f}"
    )

    # 3. Evaluate the tuned models on the test set
    models = {name: search.best_estimator_ for name, search in searches.items()}
    predictions = {name: model.predict(X_test) for name, model in models.items()}

    results = pd.DataFrame(
        {name: evaluate_regression(y_test, pred) for name, pred in predictions.items()}
    ).T
    print("\nTest set performance")
    print(results.round(4))
    results.round(4).to_csv(REPORTS_DIR / "model_performance.csv", index_label="Model")

    fig = plot_predicted_vs_actual(y_test, predictions)
    fig.savefig(FIGURES_DIR / "predicted_vs_actual.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Permutation importance of every feature
    importances = compute_importances(models, X_test, y_test, RANDOM_STATE)
    importances = importances.sort_values("LightGBM", ascending=False)
    print("\nPermutation importance (increase in Gamma deviance)")
    print(importances.round(4))
    importances.round(4).to_csv(
        REPORTS_DIR / "feature_importance.csv", index_label="Feature"
    )

    # 5. Partial dependence of the top 5 LightGBM features
    top_5_features = importances["LightGBM"].nlargest(5).index.tolist()
    X_sample = X_test.sample(2000, random_state=RANDOM_STATE)

    fig = plot_partial_dependence(models, X_sample, top_5_features)
    fig.savefig(FIGURES_DIR / "partial_dependence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nTables and figures saved to {REPORTS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
