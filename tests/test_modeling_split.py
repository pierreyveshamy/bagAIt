from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling import evaluate, temporal_train_test_split, train_linear_regression


def test_temporal_split_order_and_size() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="D"),
            "y": np.arange(10, dtype=float),
            "lag_1": np.arange(10, dtype=float),
            "is_weekend": [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
        }
    )

    X_train, X_test, y_train, y_test, train_df, test_df = temporal_train_test_split(df, test_size=0.2)

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert train_df["date"].max() < test_df["date"].min()
    assert len(y_train) == 8
    assert len(y_test) == 2


def test_linear_regression_training_and_metrics() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20, freq="D"),
            "y": np.linspace(1, 20, 20),
            "lag_1": np.linspace(1, 20, 20),
            "lag_7": np.linspace(1, 20, 20),
            "is_weekend": ([0, 0, 0, 0, 0, 1, 1] * 3)[:20],
        }
    )

    X_train, X_test, y_train, y_test, _, _ = temporal_train_test_split(df, test_size=0.2)
    model = train_linear_regression(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    assert set(metrics.keys()) == {"mae", "rmse"}
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
