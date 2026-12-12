# Prepare the raw used car dataset for modelling

from pathlib import Path

from used_car_price.data import load_data
from used_car_price.preprocessing import clean_data


def main() -> None:
    # Load, clean and save the prepared dataset

    # Locate the project root directory
    project_root = Path(__file__).resolve().parents[1]

    # Load the raw data
    df = load_data()

    print("Raw dataset shape:", df.shape)

    # Clean the data
    df_clean = clean_data(df)

    print("Cleaned dataset shape:", df_clean.shape)
    print("Duplicate rows:", df_clean.duplicated().sum())

    # Save the prepared dataset
    output_path = project_root / "data" / "prepared_v1.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_clean.to_parquet(output_path, index=False)

    print(f"Prepared dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
