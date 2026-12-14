"""Functions for cleaning the raw used car dataset."""

import pandas as pd

# Upper limit for miles per gallon
MPG_CAP = 100


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw used car data for modelling.

    Parameters
    ----------
    df : pd.DataFrame
        Raw combined dataset from ``load_data``.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset with a reset index.
    """

    # Create a copy to preserve the original dataset
    df_clean = df.copy()

    # 1. Basic cleaning
    categorical_features = ["model", "transmission", "fuelType", "brand"]
    for col in categorical_features:
        df_clean[col] = df_clean[col].str.strip()
    df_clean = df_clean.drop_duplicates()

    # 2. Remove observations with implausible years
    df_clean = df_clean[~df_clean["year"].isin([1970, 2060])].copy()

    # 3. Engine size of 0 is invalid, except for the electric BMW i3
    invalid_engine_mask = (df_clean["engineSize"] == 0) & ~(
        (df_clean["brand"] == "BMW") & (df_clean["model"] == "i3")
    )
    df_clean.loc[invalid_engine_mask, "engineSize"] = float("nan")

    # 4. Handle implausibly low MPG values
    df_clean.loc[df_clean["mpg"] < 10, "mpg"] = float("nan")

    # 5. Handle implausibly high MPG values
    df_clean["mpg"] = df_clean["mpg"].clip(upper=MPG_CAP)

    return df_clean.reset_index(drop=True)
