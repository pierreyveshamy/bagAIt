from __future__ import annotations

import warnings

import pandas as pd

from src.weather_features import WEATHER_COLUMNS


def aggregate_daily_product_sales(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction rows into daily sales quantities by product."""
    if transactions.empty:
        raise ValueError("Cannot aggregate an empty transaction dataset.")

    required = {"date", "article", "quantity"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Missing required columns for aggregation: {sorted(missing)}")

    daily_sales = (
        transactions.copy()
        .assign(date=lambda d: pd.to_datetime(d["date"], errors="coerce").dt.normalize())
        .dropna(subset=["date", "article", "quantity"])
        .groupby(["date", "article"], as_index=False)["quantity"]
        .sum()
        .sort_values(["date", "article"])
        .reset_index(drop=True)
    )

    if daily_sales.empty:
        raise ValueError("Daily aggregation produced no rows.")

    return daily_sales


def select_top_product(daily_sales: pd.DataFrame) -> str:
    """Select the product with the highest total sold quantity."""
    if daily_sales.empty:
        raise ValueError("Cannot select a top product from an empty dataframe.")

    totals = daily_sales.groupby("article", as_index=False)["quantity"].sum()
    if totals.empty:
        raise ValueError("No products found after aggregation.")

    top_product = totals.loc[totals["quantity"].idxmax(), "article"]
    if pd.isna(top_product) or str(top_product).strip() == "":
        raise ValueError("Top product could not be determined.")

    return str(top_product)


def build_top_product_daily_series(daily_sales: pd.DataFrame, top_product: str) -> pd.DataFrame:
    """Build a complete daily series for the selected product, including zero-demand days."""
    product_sales = daily_sales[daily_sales["article"] == top_product].copy()
    if product_sales.empty:
        raise ValueError(f"No rows found for selected product: {top_product}")

    series = (
        product_sales.groupby("date", as_index=False)["quantity"]
        .sum()
        .sort_values("date")
        .reset_index(drop=True)
    )

    start_date = series["date"].min()
    end_date = series["date"].max()
    full_dates = pd.date_range(start_date, end_date, freq="D")

    complete_series = (
        series.set_index("date")
        .reindex(full_dates, fill_value=0.0)
        .rename_axis("date")
        .reset_index()
        .rename(columns={"quantity": "y"})
    )

    return complete_series


def add_lag_features(
    model_df: pd.DataFrame,
    target_col: str = "y",
    lags: tuple[int, ...] = (1, 7, 14, 28),
) -> pd.DataFrame:
    """Create lag features and remove rows that cannot be used for training."""
    if target_col not in model_df.columns:
        raise ValueError(f"Target column '{target_col}' is missing.")

    lagged = model_df.copy()
    for lag in sorted(set(lags)):
        if lag <= 0:
            raise ValueError("Lag values must be strictly positive integers.")
        lagged[f"lag_{lag}"] = lagged[target_col].shift(lag)

    lag_columns = [f"lag_{lag}" for lag in sorted(set(lags))]
    lagged = lagged.dropna(subset=lag_columns).reset_index(drop=True)

    if lagged.empty:
        raise ValueError(
            "No rows remain after lag creation. "
            "Reduce lag values or provide a longer historical dataset."
        )

    return lagged


def prepare_model_table(
    daily_target_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    lags: tuple[int, ...],
) -> pd.DataFrame:
    """Merge target, calendar, weather features, then add lags."""
    for frame_name, frame in {
        "daily_target_df": daily_target_df,
        "calendar_df": calendar_df,
        "weather_df": weather_df,
    }.items():
        if frame.empty:
            raise ValueError(f"{frame_name} is empty.")
        if "date" not in frame.columns:
            raise ValueError(f"{frame_name} must contain a 'date' column.")

    merged = daily_target_df.copy()
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce").dt.normalize()
    merged = merged.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if merged["date"].duplicated().any():
        raise ValueError("daily_target_df contains duplicate dates.")

    calendar = calendar_df.copy()
    calendar["date"] = pd.to_datetime(calendar["date"], errors="coerce").dt.normalize()
    calendar = calendar.dropna(subset=["date"]).drop_duplicates(subset=["date"]) 

    weather = weather_df.copy()
    weather["date"] = pd.to_datetime(weather["date"], errors="coerce").dt.normalize()
    weather = weather.dropna(subset=["date"])

    if weather["date"].duplicated().any():
        warnings.warn("Duplicate weather rows detected. Aggregating by date with mean values.")
        weather = weather.groupby("date", as_index=False).mean(numeric_only=True)

    merged = merged.merge(calendar, on="date", how="left", validate="one_to_one")
    merged = merged.merge(weather, on="date", how="left", validate="one_to_one")

    for weather_col in WEATHER_COLUMNS:
        if weather_col not in merged.columns:
            merged[weather_col] = pd.NA
        merged[weather_col] = pd.to_numeric(merged[weather_col], errors="coerce")

    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].ffill().bfill()
    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].fillna(merged[WEATHER_COLUMNS].median(numeric_only=True))

    if merged[WEATHER_COLUMNS].isna().any().any():
        merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].fillna(0.0)

    merged_with_lags = add_lag_features(merged, target_col="y", lags=lags)
    if len(merged_with_lags) < 15:
        raise ValueError(
            "Too few rows after feature preparation. "
            "Need at least 15 rows to train and evaluate a baseline model."
        )

    return merged_with_lags.reset_index(drop=True)
