"""Prepare the raw used car dataset for modelling."""

from used_car_price.data import PROJECT_ROOT, load_data
from used_car_price.preprocessing import clean_data

OUTPUT_PATH = PROJECT_ROOT / "data" / "prepared_v1.parquet"


def main() -> None:
    """Create the prepared dataset from the raw CSV files."""
    df = load_data()
    print("Raw dataset shape:", df.shape)

    df_clean = clean_data(df)
    print("Cleaned dataset shape:", df_clean.shape)
    print("Duplicate rows:", df_clean.duplicated().sum())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(OUTPUT_PATH, index=False)
    print(f"Prepared dataset saved to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
