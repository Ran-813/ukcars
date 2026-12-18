# Modelling UK Used Car Prices

## Project Overview

This project investigates how car characteristics can be used to predict UK used car listing prices, and compares two modelling approaches:

- a Generalised Linear Model (GLM) with a Gamma distribution and log link
- a gradient boosted tree model (LightGBM) with a Gamma objective

## Research Question

How well can vehicle characteristics predict UK used car prices, and can LightGBM capture non-linear relationships more effectively than a Generalised Linear Model?


## Dataset Description

The project uses the 100,000 UK Used Car Data set, published by Aditya Desai on Kaggle.

Source: https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes

Nine brand-specific CSV files are included in `data/raw/`:

- Audi
- BMW
- Ford
- Hyundai
- Mercedes
- Skoda
- Toyota
- Vauxhall
- Volkswagen

The target variable is `price` (£). The features are model, registration year, transmission, mileage, fuel type, road tax, fuel efficiency (mpg), engine size and brand.

**License:** CC0: Public Domain.

## Marker’s Quickstart

This project uses [Pixi](https://pixi.sh) to manage its environment.
Run all commands from the repository root.

1. Install the environment. This also installs the project as an editable package:

   ```bash
   pixi install
   ```

2. Prepare the data (the raw CSV files are already in `data/raw/`). This creates `data/prepared_v1.parquet`:

   ```bash
   pixi run python scripts/prepare_data.py
   ```

3. Open the EDA and cleaning notebook:

   ```bash
   pixi run jupyter lab notebooks/eda_cleaning.ipynb
   ```

4. Train, evaluate and interpret both models. Hyperparameter tuning takes around 20–40 minutes:

   ```bash
   pixi run python scripts/model_training.py
   ```

   Results are saved to `reports/` (tables) and `reports/figures/` (figures).

5. Run the unit tests:

   ```bash
   pixi run python -m pytest
   ```

## Project Structure

```text
ukcars/
├── data/
│   ├── raw/                      # Original brand-specific CSV files
│   └── prepared_v1.parquet       # Cleaned dataset
├── notebooks/
│   └── eda_cleaning.ipynb        # Exploratory data analysis and cleaning
├── scripts/
│   ├── prepare_data.py           # Load, clean and save the data
│   └── model_training.py         # Tune, evaluate and interpret the models
├── src/
│   └── used_car_price/
│       ├── data.py               # Load the raw data
│       ├── preprocessing.py      # Clean the data
│       ├── feature_engineering.py  # Custom transformer (tested, not used in the final pipelines)
│       ├── modelling.py          # Model pipelines and tuning
│       ├── evaluation.py         # Metrics and feature importance
│       └── plotting.py           # EDA and evaluation plots
├── tests/                        # Unit tests
├── reports/
│   ├── figures/                  # EDA and model evaluation figures
│   ├── cv_results_glm.csv        # Cross-validation results, GLM
│   ├── cv_results_lightgbm.csv   # Cross-validation results, LightGBM
│   ├── model_performance.csv     # Test set metrics
│   └── feature_importance.csv    # Permutation importance
├── pixi.toml
├── pyproject.toml
└── README.md
```

## AI Use Statement

AI tools were used for learning support, understanding documentation and APIs, code development assistance, code review, and troubleshooting. All project-specific analysis, implementation decisions, code validation, and report conclusions were reviewed and verified by the author.
