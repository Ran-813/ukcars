import pandas as pd

# Clean the raw used car dataset for modelling.


def clean_data(df: pd.DataFrame) -> pd.DataFrame:

    # Create a copy to preserve the original dataset
    df_clean = df.copy()

    # 1. Basic cleaning
    categorical_features = ["model", "transmission", "fuelType", "brand"]

    for col in categorical_features:
        df_clean[col] = df_clean[col].str.strip()

    df_clean = df_clean.drop_duplicates().copy()

    # 2. Remove observations with implausible years
    df_clean = df_clean[~df_clean["year"].isin([1970, 2060])].copy()

    # 3. Handle unreliable engine sizes
    invalid_engine_mask = (df_clean["engineSize"] == 0) & ~(
        (df_clean["brand"] == "BMW") & (df_clean["model"] == "i3")
    )

    df_clean.loc[invalid_engine_mask, "engineSize"] = float("nan")

    # 4. Handle implausibly low MPG values
    df_clean.loc[df_clean["mpg"] < 10, "mpg"] = float("nan")

    return df_clean.reset_index(drop=True)
