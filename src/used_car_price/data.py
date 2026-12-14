"""Functions for loading the raw used car data."""

from pathlib import Path

import pandas as pd

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Directory containing the raw CSV files
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Brand names and their corresponding CSV filenames
BRAND_FILES = {
    "Audi": "audi.csv",
    "BMW": "bmw.csv",
    "Ford": "ford.csv",
    "Hyundai": "hyundi.csv",
    "Mercedes": "merc.csv",
    "Skoda": "skoda.csv",
    "Toyota": "toyota.csv",
    "Vauxhall": "vauxhall.csv",
    "Volkswagen": "vw.csv",
}


def load_data(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and combine the raw CSV files for all nine car brands.

    Parameters
    ----------
    data_dir : Path
        Directory containing the raw brand-specific CSV files.

    Returns
    -------
    pd.DataFrame
        Combined dataset with an added ``brand`` column.


    Raises
    ------
    FileNotFoundError
        If any of the required CSV files is missing.
    """

    dataframes = []

    for brand, filename in BRAND_FILES.items():
        file_path = data_dir / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Required dataset not found: {file_path}")

        df = pd.read_csv(file_path)

        # Standardise the tax column name across all brands
        df = df.rename(columns={"tax(£)": "tax"})

        # Add the car brand as a new feature
        df["brand"] = brand

        dataframes.append(df)

    # Combine all nine brand datasets into one DataFrame
    return pd.concat(dataframes, ignore_index=True)
