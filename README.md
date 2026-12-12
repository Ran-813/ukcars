# Modelling Historical UK Used Car Listing Prices

## Project Overview

This project investigates how vehicle characteristics can be used to predict historical used car listing prices in the UK.

It compares two machine learning approaches:

- Generalised Linear Model (GLM)
- LightGBM (LGBM)

The project explores the predictive value of vehicle characteristics and examines whether a non-linear model can capture relationships that a Generalised Linear Model may not fully represent.

## Research Question

How do vehicle characteristics predict historical used car listing prices in the UK, and can LightGBM capture non-linear relationships more effectively than a Generalised Linear Model?

## Dataset Description

The project uses the 100,000 UK Used Car Data set, published by Aditya Desai on Kaggle.

Source: https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes

The project uses nine brand-specific CSV files:

- Audi
- BMW
- Ford
- Hyundai
- Mercedes
- Skoda
- Toyota
- Vauxhall
- Volkswagen

The target variable is `price`. Candidate explanatory variables include vehicle model, year, transmission, mileage, fuel type, tax, fuel economy (mpg), engine size, and brand.

**License:** CC0: Public Domain.

The dataset is attributed to Aditya Desai and is used in accordance with the licence specified on Kaggle.

## Installation

This project uses Pixi to manage its Python environment and dependencies.

Clone the repository and navigate to the project directory. Then install the environment:

```bash
pixi install
```

The project is configured as an installable Python package. To install it in editable mode, run:

```bash
pixi run python -m pip install -e .
```

## How to Reproduce the Project

To reproduce the project workflow:

1. Install the Pixi environment using `pixi install`.
2. Place the original CSV files in `data/raw/`.
3. Run the data preparation script:

   ```bash
   pixi run python scripts/prepare_data.py
   ```

4. Open the EDA and cleaning notebook:

   ```bash
   pixi run jupyter lab notebooks/eda_cleaning.ipynb
   ```

5. Train and evaluate the models:

   ```bash
   pixi run python scripts/model_training.py
   ```

## Project Structure

```text
ukcars/
├── data/
│   ├── raw/
│   └── prepared_v1.parquet
├── notebooks/
│   └── eda_cleaning.ipynb
├── scripts/
│   ├── prepare_data.py
│   └── model_training.py
├── src/
│   └── used_car_price/
├── tests/
├── reports/
│   └── figures/
├── pixi.toml
├── pyproject.toml
└── README.md
```

## AI Use Statement

AI tools were used for learning support, understanding documentation and APIs, code development assistance, code review, and troubleshooting. All project-specific analysis, implementation decisions, code validation, and report conclusions were reviewed and verified by the author.
