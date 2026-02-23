from __future__ import annotations

import pandas as pd

from src.feature_engineering import (
    add_lag_features,
    aggregate_daily_product_sales,
    build_top_product_daily_series,
    select_top_product,
)


def test_top_product_selection_and_series_building() -> None:
    transactions = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "article": ["BAGUETTE", "CROISSANT", "BAGUETTE", "BAGUETTE", "CROISSANT"],
            "quantity": [10, 3, 5, 8, 1],
        }
    )

    daily = aggregate_daily_product_sales(transactions)
    top_product = select_top_product(daily)
    assert top_product == "BAGUETTE"

    top_series = build_top_product_daily_series(daily, top_product)
    assert list(top_series.columns) == ["date", "y"]
    assert top_series["y"].sum() == 23


def test_add_lag_features_drops_initial_rows() -> None:
    series = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "y": [4, 6, 3, 7, 5, 8, 6, 9],
        }
    )

    lagged = add_lag_features(series, target_col="y", lags=(1, 2))

    assert "lag_1" in lagged.columns
    assert "lag_2" in lagged.columns
    assert len(lagged) == 6
    assert lagged.iloc[0]["lag_1"] == 6
    assert lagged.iloc[0]["lag_2"] == 4
