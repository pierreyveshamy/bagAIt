from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def temporal_train_test_split(
    model_df: pd.DataFrame,
    test_size: float = 0.2,
    target_col: str = "y",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically, keeping the latest observations for testing."""
    if model_df.empty:
        raise ValueError("model_df is empty. Cannot split train and test sets.")
    if not (0 < test_size < 1):
        raise ValueError("test_size must be between 0 and 1.")
    if "date" not in model_df.columns:
        raise ValueError("model_df must contain a 'date' column.")
    if target_col not in model_df.columns:
        raise ValueError(f"model_df must contain target column '{target_col}'.")

    sorted_df = model_df.sort_values("date").reset_index(drop=True)
    test_count = max(1, int(len(sorted_df) * test_size))
    split_idx = len(sorted_df) - test_count

    if split_idx <= 0 or split_idx >= len(sorted_df):
        raise ValueError("Invalid split index. Increase data size or adjust test_size.")

    train_df = sorted_df.iloc[:split_idx].copy()
    test_df = sorted_df.iloc[split_idx:].copy()

    feature_columns = [col for col in sorted_df.columns if col not in {"date", target_col}]
    if not feature_columns:
        raise ValueError("No feature columns available for model training.")

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    return X_train, X_test, y_train, y_test, train_df, test_df


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Train a baseline linear regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate(model: LinearRegression, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute MAE and RMSE evaluation metrics."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return {"mae": float(mae), "rmse": float(rmse)}


def build_predictions_frame(
    test_dates: pd.Series,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Create a tidy dataframe with prediction outputs."""
    predictions = pd.DataFrame(
        {
            "date": pd.to_datetime(test_dates, errors="coerce"),
            "actual": y_true.to_numpy(),
            "predicted": y_pred,
        }
    )
    return predictions.sort_values("date").reset_index(drop=True)
