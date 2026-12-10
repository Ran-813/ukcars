"""Unit tests for the data loading module."""

import pandas as pd
import pytest

from used_car_price.data import load_data


def test_load_data_combines_all_brands(tmp_path):
    """Test that all nine brand datasets are loaded and combined."""
    from used_car_price.data import BRAND_FILES

    for filename in BRAND_FILES.values():
        df = pd.DataFrame(
            {
                "model": ["Test Model"],
                "year": [2018],
                "price": [15000],
                "tax(£)": [150],
            }
        )
        df.to_csv(tmp_path / filename, index=False)

    result = load_data(data_dir=tmp_path)

    assert len(result) == 9
    assert set(result["brand"]) == set(BRAND_FILES.keys())
    assert "tax" in result.columns
    assert "tax(£)" not in result.columns


def test_load_data_raises_error_for_missing_file(tmp_path):
    """Test that a missing CSV file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_data(data_dir=tmp_path)
