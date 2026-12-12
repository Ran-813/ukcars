from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Define the main function
def main() -> None:
    """Modelling"""

    # 1. Load cleaned data and split it

    # 1.1 Load the prepared dataset
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "prepared_v1.parquet"
    df = pd.read_parquet(data_path)

    # Display basic information about the prepared dataset
    print("Dataset shape:", df.shape)
    df.info()

    # 1.2 Define features (X) and target (y)
    X = df.drop(columns=["price"])
    y = df["price"]

    # 1.3 Split the data into training and test sets
    # Keep 15% of the observations as the test set
    # Set random_state=1209 for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=1209,
    )

    # Display the sizes of the training and test sets
    print("Training set shape:", X_train.shape)
    print("Test set shape:", X_test.shape)

    # 2. Modelling Pipeline

    # 2.1 Transform the target variable
    # Use log-transformed car prices to reduce right skewness.
    y_train_log = np.log1p(y_train)

    # 2.2 Define numerical and categorical features

    numerical_features = [
        "year",
        "mileage",
        "tax",
        "mpg",
        "engineSize",
    ]

    categorical_features = [
        "model",
        "transmission",
        "fuelType",
        "brand",
    ]

    # 2.3 Feature engineering and preprocessing

    # Numerical preprocessing for GLM
    glm_numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Numerical preprocessing for LightGBM
    lgbm_numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    # Categorical preprocessing for both models
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Combine preprocessing steps for GLM
    glm_preprocessor = ColumnTransformer(
        transformers=[
            ("num", glm_numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Combine preprocessing steps for LightGBM
    lgbm_preprocessor = ColumnTransformer(
        transformers=[
            ("num", lgbm_numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # 2.4 GLM pipeline
    glm_pipeline = Pipeline(
        steps=[
            ("preprocessor", glm_preprocessor),
            ("model", ElasticNet(random_state=1209)),
        ]
    )

    # 2.5 LightGBM pipeline
    lgbm_pipeline = Pipeline(
        steps=[
            ("preprocessor", lgbm_preprocessor),
            (
                "model",
                LGBMRegressor(
                    objective="regression_l2",
                    random_state=1209,
                    verbosity=-1,
                ),
            ),
        ]
    )

    # 3. Hyperparameter tuning

    # 3.1 K-fold cross-validation
    cv = KFold(n_splits=5, shuffle=True, random_state=1209)

    # 3.2 GLM tuning

    # Define the hyperparameter grid for ElasticNet
    glm_param_grid = {
        "model__alpha": [0.01, 0.1, 1.0, 10.0],
        "model__l1_ratio": [0.0, 0.5, 1.0],
    }

    # Create GridSearchCV for GLM
    glm_grid_search = GridSearchCV(
        estimator=glm_pipeline,
        param_grid=glm_param_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    # Fit GridSearchCV using the training data
    glm_grid_search.fit(X_train, y_train_log)

    # Display the best GLM hyperparameters
    print("Best GLM parameters:", glm_grid_search.best_params_)
    print("Best GLM CV score:", glm_grid_search.best_score_)

    # 3.3 LightGBM tuning

    # Define the hyperparameter grid for LightGBM
    lgbm_param_grid = {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__n_estimators": [100, 300],
        "model__num_leaves": [15, 31, 50],
        "model__min_child_weight": [0.001, 0.01, 0.1],
    }

    # Create GridSearchCV for LightGBM
    lgbm_grid_search = GridSearchCV(
        estimator=lgbm_pipeline,
        param_grid=lgbm_param_grid,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    # Fit GridSearchCV using the training data
    lgbm_grid_search.fit(X_train, y_train_log)

    # Display the best LightGBM hyperparameters
    print("Best LightGBM parameters:", lgbm_grid_search.best_params_)
    print("Best LightGBM CV score:", lgbm_grid_search.best_score_)

    # 3.4 Best estimators and parameters
    best_glm = glm_grid_search.best_estimator_
    best_lgbm = lgbm_grid_search.best_estimator_

    # Display the best GLM results
    print("\nBest GLM")
    print("Best parameters:", glm_grid_search.best_params_)
    print("Best CV score:", glm_grid_search.best_score_)

    # Display the best LightGBM results
    print("\nBest LightGBM")
    print("Best parameters:", lgbm_grid_search.best_params_)
    print("Best CV score:", lgbm_grid_search.best_score_)

    """Evaluation and Interpretation"""

    # 1. Evaluate the best GLM & LGBM model

    # 1.1 Predictions using the best GLM model
    y_pred_glm_log = best_glm.predict(X_test)
    y_pred_glm = np.expm1(y_pred_glm_log)  # Inverse log transformation

    # 1.2 Predictions using the best LightGBM model
    y_pred_lgbm_log = best_lgbm.predict(X_test)
    y_pred_lgbm = np.expm1(y_pred_lgbm_log)  # Inverse log transformation

    # 1.3 Evaluation metrics for GLM
    glm_mae = mean_absolute_error(y_test, y_pred_glm)
    glm_rmse = np.sqrt(mean_squared_error(y_test, y_pred_glm))
    glm_r2 = r2_score(y_test, y_pred_glm)

    # 1.4 Evaluation metrics for LightGBM
    lgbm_mae = mean_absolute_error(y_test, y_pred_lgbm)
    lgbm_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lgbm))
    lgbm_r2 = r2_score(y_test, y_pred_lgbm)

    # Display evaluation results
    print("\nGLM:")
    print("MAE:", glm_mae)
    print("RMSE:", glm_rmse)
    print("R2:", glm_r2)

    print("\nLightGBM:")
    print("MAE:", lgbm_mae)
    print("RMSE:", lgbm_rmse)
    print("R2:", lgbm_r2)

    # 2. Compare model performance

    results = pd.DataFrame(
        {
            "Model": ["GLM", "LightGBM"],
            "MAE": [glm_mae, lgbm_mae],
            "RMSE": [glm_rmse, lgbm_rmse],
            "R2": [glm_r2, lgbm_r2],
        }
    )
    print("\nModel Performance Comparison")
    print(results)

    # 3. Predicted vs actual plots

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Axis limits for both plots
    plot_min = min(y_test.min(), y_pred_glm.min(), y_pred_lgbm.min())
    plot_max = max(y_test.max(), y_pred_glm.max(), y_pred_lgbm.max())

    # 3.1 Plot for GLM
    axes[0].scatter(
        y_test,
        y_pred_glm,
        alpha=0.3,
        s=10,
    )
    axes[0].plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        "r--",
    )
    axes[0].set_title("GLM")
    axes[0].set_xlabel("Actual Price (£)")
    axes[0].set_ylabel("Predicted Price (£)")
    axes[0].set_xlim(plot_min, plot_max)
    axes[0].set_ylim(plot_min, plot_max)

    # 3.2 Plot for LightGBM
    axes[1].scatter(
        y_test,
        y_pred_lgbm,
        alpha=0.3,
        s=10,
    )
    axes[1].plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        "r--",
    )
    axes[1].set_title("LightGBM")
    axes[1].set_xlabel("Actual Price (£)")
    axes[1].set_ylabel("Predicted Price (£)")
    axes[1].set_xlim(plot_min, plot_max)
    axes[1].set_ylim(plot_min, plot_max)

    fig.suptitle("Predicted vs Actual Used Car Prices")  # overall title
    plt.tight_layout()  # Adjust layout to prevent overlap

    # Save the figure
    figures_path = project_root / "reports" / "figures"
    figures_path.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        figures_path / "predicted_vs_actual.png",
        dpi=300,
        bbox_inches="tight",
    )

    # Display the figure
    plt.show()

    # 4. Feature Importance

    # 4.1 GLM Feature Importance

    # The trained ElasticNet model
    glm_model = best_glm.named_steps["model"]

    # Feature names after preprocessing
    glm_feature_names = best_glm.named_steps["preprocessor"].get_feature_names_out()

    # Model coefficients
    glm_coefficients = glm_model.coef_

    # DataFrame of GLM feature coefficients
    glm_importance = pd.DataFrame(
        {
            "Feature": glm_feature_names,
            "Coefficient": glm_coefficients,
        }
    )

    # Absolute values of coefficients
    glm_importance["Importance"] = glm_importance["Coefficient"].abs()

    # Sort features by importance
    glm_importance = glm_importance.sort_values(
        by="Importance",
        ascending=False,
    )

    # Display the top 5 features
    print("\nTop 5 GLM Features")
    print(glm_importance.head(5))

    # 4.2 LightGBM Feature Importance

    # The trained LightGBM model
    lgbm_model = best_lgbm.named_steps["model"]

    # Feature names after preprocessing
    lgbm_feature_names = best_lgbm.named_steps["preprocessor"].get_feature_names_out()

    # Model feature importances
    lgbm_importances = lgbm_model.feature_importances_

    # DataFrame of LightGBM feature importances
    lgbm_importance = pd.DataFrame(
        {
            "Feature": lgbm_feature_names,
            "Importance": lgbm_importances,
        }
    )

    # Sort features by importance
    lgbm_importance = lgbm_importance.sort_values(
        by="Importance",
        ascending=False,
    )

    # Display the top 5 features
    print("\nTop 5 LightGBM Features")
    print(lgbm_importance.head(5))

    # 4.3 The Top 5 Features for PDP

    # Select the top 5 features from LightGBM
    top_5_features = (
        lgbm_importance.head(5)["Feature"]
        .str.replace("num__", "", regex=False)
        .tolist()
    )

    # Display the selected features
    print("\nSelected Top 5 Features for PDP")
    print(top_5_features)

    # 5. Partial Dependence Plots (PDP)

    # Convert selected numerical features to float for PDP
    X_test_pdp = X_test.copy()
    X_test_pdp[top_5_features] = X_test_pdp[top_5_features].astype(float)

    fig, ax = plt.subplots(1, 5, figsize=(20, 5))

    PartialDependenceDisplay.from_estimator(
        estimator=best_lgbm,
        X=X_test_pdp,
        features=top_5_features,
        ax=ax,
        grid_resolution=50,
    )

    fig.suptitle(
        "Partial Dependence Plots - LightGBM",
        fontsize=14,
    )
    plt.tight_layout()

    # Save the figure
    fig.savefig(
        figures_path / "lgbm_partial_dependence.png",
        dpi=300,
        bbox_inches="tight",
    )

    # Display the plots
    plt.show()


# Run the main function
if __name__ == "__main__":
    main()
