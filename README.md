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

## Marker’s Quickstart

This project uses [Pixi](https://pixi.sh) to manage its environment.
Run all commands from the repository root.

1. Install the environment. This also installs the project as an editable package:

   ```bash
   pixi install
   ```

2. Prepare the data (the raw CSV files are already in `data/raw/`):

   ```bash
   pixi run python scripts/prepare_data.py
   ```

3. Open `notebooks/eda_cleaning.ipynb` to view the EDA and cleaning:

   ```bash
   pixi run jupyter lab notebooks/eda_cleaning.ipynb
   ```

4. Train and evaluate the models:

   ```bash
   pixi run python scripts/model_training.py
   ```

5. Run the unit tests:

   ```bash
   pixi run python -m pytest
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
