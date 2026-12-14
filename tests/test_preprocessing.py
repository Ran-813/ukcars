# Unit tests for data preprocessing.

import pandas as pd

from used_car_price.preprocessing import clean_data


def create_sample_data() -> pd.DataFrame:
    # Create a small dataset for testing the cleaning function.

    return pd.DataFrame(
        {
            "model": [" A3 ", "i3", " Focus ", "Golf", "C Class"],
            "year": [2020, 2021, 2019, 1970, 2060],
            "price": [15000, 20000, 12000, 5000, 18000],
            "transmission": [" Manual ", "Automatic", "Manual", "Manual", "Automatic"],
            "mileage": [20000, 10000, 30000, 50000, 40000],
            "fuelType": [" Petrol ", "Electric", "Petrol", "Diesel", "Diesel"],
            "tax": [150, 0, 145, 100, 200],
            "mpg": [50.0, 0.0, 8.0, 40.0, 35.0],
            "engineSize": [2.0, 0.0, 0.0, 1.5, 2.0],
            "brand": [" Audi ", "BMW", "Ford", "Volkswagen", "Mercedes"],
        }
    )


def test_clean_data_removes_invalid_years():
    # Test that observations with implausible years are removed.

    df = create_sample_data()
    result = clean_data(df)

    assert not result["year"].isin([1970, 2060]).any()


def test_clean_data_handles_engine_size():
    # Test that invalid engine sizes are replaced with missing values.

    df = create_sample_data()
    result = clean_data(df)

    assert pd.isna(result.loc[result["model"] == "Focus", "engineSize"]).all()
    assert result.loc[result["model"] == "i3", "engineSize"].iloc[0] == 0


def test_clean_data_handles_low_mpg():
    # Test that MPG values below 10 are replaced with missing values.

    df = create_sample_data()
    result = clean_data(df)

    assert pd.isna(result.loc[result["model"] == "Focus", "mpg"]).all()


def test_clean_data_removes_duplicates():
    # Test that exact duplicate observations are removed.

    df = create_sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    result = clean_data(df)

    assert result.duplicated().sum() == 0


def test_clean_data_strips_whitespace():
    # Test that leading and trailing whitespace is removed.

    df = create_sample_data()
    result = clean_data(df)

    assert "A3" in result["model"].values
    assert "Audi" in result["brand"].values


def test_clean_data_resets_index():
    # Test that the cleaned dataset has a continuous index.

    df = create_sample_data()
    result = clean_data(df)

    assert result.index.equals(pd.RangeIndex(len(result)))


def test_clean_data_preserves_original_data():
    # Test that cleaning does not modify the original dataset.

    df = create_sample_data()
    original = df.copy(deep=True)

    clean_data(df)

    pd.testing.assert_frame_equal(df, original)


def test_clean_data_caps_high_mpg():
    # Test that MPG values above the cap are set to the cap.

    df = create_sample_data()
    df.loc[0, "mpg"] = 470.8
    result = clean_data(df)

    assert result["mpg"].max() == 100
