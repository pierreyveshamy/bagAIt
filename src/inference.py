from __future__ import annotations

import math
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.base import RegressorMixin

from src.calendar_features import build_calendar_features
from src.weather_features import (
    WEATHER_COLUMNS,
    build_placeholder_weather_frame,
    fetch_weather_features,
    fetch_weather_forecast,
)

MAX_OPEN_METEO_FORECAST_DAYS = 16


def resolve_forecast_start_date(
    last_history_date: pd.Timestamp,
    requested_start_date: pd.Timestamp | datetime | str | None = None,
) -> pd.Timestamp:
    """Resolve the effective forecast start date.

    If no explicit date is provided, forecasts start at today's date (or the first day
    after history if today is inside the historical period).
    """
    today = pd.Timestamp.today().normalize()
    min_start = pd.Timestamp(last_history_date).normalize() + pd.Timedelta(days=1)

    if requested_start_date is None:
        return max(today, min_start)

    requested = pd.Timestamp(requested_start_date).normalize()
    if pd.isna(requested):
        raise ValueError(f"Invalid requested forecast start date: {requested_start_date}")

    if requested < min_start:
        warnings.warn(
            "Requested forecast start date is before the day after historical data. "
            f"Using {min_start.date()} instead."
        )
        return min_start

    return requested


def _merge_and_impute_weather(
    generation_dates: pd.DatetimeIndex,
    historical_weather: pd.DataFrame | None,
    weather_frames: list[pd.DataFrame],
) -> pd.DataFrame:
    base = pd.DataFrame({"date": generation_dates})

    valid_frames = [frame for frame in weather_frames if frame is not None and not frame.empty]
    if valid_frames:
        weather = pd.concat(valid_frames, ignore_index=True)
        weather["date"] = pd.to_datetime(weather["date"], errors="coerce").dt.normalize()
        weather = weather.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
        merged = base.merge(weather, on="date", how="left")
    else:
        merged = base.copy()

    for col in WEATHER_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    # Fill with climatology from the historical weather used in training.
    if historical_weather is not None and not historical_weather.empty:
        for col in WEATHER_COLUMNS:
            if col in historical_weather.columns:
                median_val = pd.to_numeric(historical_weather[col], errors="coerce").median()
                if pd.notna(median_val):
                    merged[col] = merged[col].fillna(float(median_val))

    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].ffill().bfill()
    merged[WEATHER_COLUMNS] = merged[WEATHER_COLUMNS].fillna(0.0)

    return merged


def _build_weather_for_generation_range(
    generation_start: pd.Timestamp,
    generation_end: pd.Timestamp,
    latitude: float,
    longitude: float,
    altitude: int,
    cache_directory: str | Path | None,
    historical_weather: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build weather features for a date range that may span past and future."""
    today = pd.Timestamp.today().normalize()
    one_day = pd.Timedelta(days=1)
    weather_frames: list[pd.DataFrame] = []

    past_end = min(generation_end, today - one_day)
    if generation_start <= past_end:
        try:
            past_weather = fetch_weather_features(
                start_date=generation_start,
                end_date=past_end,
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
                cache_directory=cache_directory,
            )
        except Exception as exc:
            warnings.warn(f"Historical weather unavailable ({exc}). Using placeholder values.")
            past_weather = build_placeholder_weather_frame(generation_start, past_end)
        weather_frames.append(past_weather)

    future_start = max(generation_start, today)
    if future_start <= generation_end:
        try:
            future_weather = fetch_weather_forecast(
                start_date=future_start,
                end_date=generation_end,
                latitude=latitude,
                longitude=longitude,
            )
        except Exception as exc:
            warnings.warn(f"Future weather forecast unavailable ({exc}). Using placeholder values.")
            future_weather = build_placeholder_weather_frame(future_start, generation_end)
        weather_frames.append(future_weather)

    generation_dates = pd.date_range(generation_start, generation_end, freq="D")
    return _merge_and_impute_weather(generation_dates, historical_weather, weather_frames)


def generate_future_forecast(
    model: RegressorMixin,
    history_df: pd.DataFrame,
    feature_columns: list[str],
    lags: tuple[int, ...],
    horizon_days: int,
    school_zone: str,
    latitude: float,
    longitude: float,
    altitude: int,
    cache_directory: str | Path | None = None,
    forecast_start_date: pd.Timestamp | datetime | str | None = None,
) -> pd.DataFrame:
    """Generate recursive daily forecasts for a future business horizon."""
    if history_df.empty:
        raise ValueError("history_df is empty. Cannot generate future forecasts.")
    if horizon_days <= 0:
        raise ValueError("horizon_days must be a positive integer.")

    working_history = history_df.copy()
    working_history["date"] = pd.to_datetime(working_history["date"], errors="coerce").dt.normalize()
    working_history = working_history.dropna(subset=["date", "y"]).sort_values("date").reset_index(drop=True)

    if working_history.empty:
        raise ValueError("history_df has no valid date/target rows after cleaning.")

    max_lag = max(lags)
    if len(working_history) < max_lag:
        raise ValueError(
            f"Not enough history to compute lags up to {max_lag}. "
            f"Rows available: {len(working_history)}"
        )

    last_history_date = working_history["date"].max()
    effective_start = resolve_forecast_start_date(last_history_date, forecast_start_date)
    generation_start = last_history_date + pd.Timedelta(days=1)
    generation_end = effective_start + pd.Timedelta(days=horizon_days - 1)

    generation_dates = pd.date_range(generation_start, generation_end, freq="D")
    calendar_df = build_calendar_features(pd.DatetimeIndex(generation_dates), zone=school_zone)

    historical_weather = working_history[["date", *[c for c in WEATHER_COLUMNS if c in working_history.columns]]]
    weather_df = _build_weather_for_generation_range(
        generation_start=generation_start,
        generation_end=generation_end,
        latitude=latitude,
        longitude=longitude,
        altitude=altitude,
        cache_directory=cache_directory,
        historical_weather=historical_weather,
    )

    generation_base = calendar_df.merge(weather_df, on="date", how="left", validate="one_to_one")

    known_targets = working_history["y"].astype(float).tolist()
    forecasts: list[dict[str, float | pd.Timestamp]] = []

    for _, row in generation_base.iterrows():
        feature_row: dict[str, float | int] = {}

        for column in generation_base.columns:
            if column == "date":
                continue
            feature_row[column] = float(row[column]) if pd.notna(row[column]) else 0.0

        for lag in sorted(set(lags)):
            feature_row[f"lag_{lag}"] = float(known_targets[-lag])

        model_input = pd.DataFrame([feature_row])
        for column in feature_columns:
            if column not in model_input.columns:
                model_input[column] = 0.0

        model_input = model_input[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        prediction = float(model.predict(model_input)[0])
        prediction = max(0.0, prediction)

        known_targets.append(prediction)
        forecasts.append({"date": row["date"], "predicted": prediction})

    forecast_df = pd.DataFrame(forecasts)
    forecast_df = forecast_df[forecast_df["date"] >= effective_start].copy()
    forecast_df = forecast_df.sort_values("date").head(horizon_days).reset_index(drop=True)
    return forecast_df


def build_production_plan(
    forecast_df: pd.DataFrame,
    residual_std: float,
    safety_margin: float = 0.10,
    z_score: float = 1.28,
) -> pd.DataFrame:
    """Transform raw forecasts into operational quantities for bakery production."""
    if forecast_df.empty:
        raise ValueError("forecast_df is empty. Cannot build production plan.")

    plan = forecast_df.copy()
    plan["date"] = pd.to_datetime(plan["date"], errors="coerce").dt.normalize()
    plan["predicted"] = pd.to_numeric(plan["predicted"], errors="coerce").fillna(0.0).clip(lower=0.0)

    std = max(float(residual_std), 1.0)
    margin = max(float(safety_margin), 0.0)

    plan["lower_bound"] = (plan["predicted"] - z_score * std).clip(lower=0.0)
    plan["upper_bound"] = plan["predicted"] + z_score * std
    plan["recommended_qty"] = plan["predicted"].apply(lambda x: int(math.ceil(x * (1 + margin))))

    return plan[["date", "predicted", "lower_bound", "upper_bound", "recommended_qty"]]


def generate_operational_forecast_window(
    model: RegressorMixin,
    history_df: pd.DataFrame,
    feature_columns: list[str],
    lags: tuple[int, ...],
    target_start_date: pd.Timestamp | datetime | str,
    window_days: int,
    school_zone: str,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """Generate a short forecast window with strict weather reliability constraints.

    Business rule:
    - forecast is allowed only from today up to Open-Meteo forecast horizon.
    - the requested date and the next days must all be covered by reliable weather.
    """
    if window_days <= 0:
        raise ValueError("window_days must be a positive integer.")

    working_history = history_df.copy()
    working_history["date"] = pd.to_datetime(working_history["date"], errors="coerce").dt.normalize()
    working_history = working_history.dropna(subset=["date", "y"]).sort_values("date").reset_index(drop=True)
    if working_history.empty:
        raise ValueError("history_df is empty after cleaning.")

    max_lag = max(lags)
    if len(working_history) < max_lag:
        raise ValueError(
            f"Not enough history to compute lags up to {max_lag}. "
            f"Rows available: {len(working_history)}"
        )

    today = pd.Timestamp.today().normalize()
    max_forecast_date = today + pd.Timedelta(days=MAX_OPEN_METEO_FORECAST_DAYS - 1)

    target_start = pd.Timestamp(target_start_date).normalize()
    target_end = target_start + pd.Timedelta(days=window_days - 1)

    if pd.isna(target_start):
        raise ValueError(f"Invalid target_start_date: {target_start_date}")
    if target_start < today:
        raise ValueError(f"target_start_date must be today or later ({today.date()}).")
    if target_end > max_forecast_date:
        raise ValueError(
            "Requested window exceeds reliable weather horizon. "
            f"Latest allowed date is {max_forecast_date.date()}."
        )

    last_history_date = working_history["date"].max()
    generation_start = last_history_date + pd.Timedelta(days=1)
    generation_dates = pd.date_range(generation_start, target_end, freq="D")
    calendar_df = build_calendar_features(pd.DatetimeIndex(generation_dates), zone=school_zone)

    historical_weather = working_history[[c for c in ["date", *WEATHER_COLUMNS] if c in working_history.columns]]

    # Default weather for intermediary dates where no reliable forecast is required.
    weather_defaults = pd.DataFrame({"date": generation_dates})
    for col in WEATHER_COLUMNS:
        median_val = (
            pd.to_numeric(historical_weather[col], errors="coerce").median()
            if col in historical_weather.columns
            else pd.NA
        )
        weather_defaults[col] = float(median_val) if pd.notna(median_val) else 0.0

    # Reliable weather must be available for the requested operational window.
    reliable_start = max(today, generation_start)
    if reliable_start <= target_end:
        try:
            reliable_weather = fetch_weather_forecast(
                start_date=reliable_start,
                end_date=target_end,
                latitude=latitude,
                longitude=longitude,
            )
        except Exception as exc:
            raise RuntimeError(
                "Impossible de récupérer des données météo fiables pour la fenêtre demandée."
            ) from exc

        expected_dates = pd.date_range(reliable_start, target_end, freq="D")
        available_dates = pd.DatetimeIndex(pd.to_datetime(reliable_weather["date"], errors="coerce").dropna())
        missing_dates = expected_dates.difference(available_dates)
        if len(missing_dates) > 0:
            raise RuntimeError(
                "Données météo incomplètes pour la fenêtre demandée. "
                f"Dates manquantes: {', '.join(d.strftime('%Y-%m-%d') for d in missing_dates)}"
            )

        reliable_weather = reliable_weather[["date", *WEATHER_COLUMNS]].copy()
        weather_df = weather_defaults.merge(reliable_weather, on="date", how="left", suffixes=("_base", ""))
        for col in WEATHER_COLUMNS:
            weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce").fillna(
                pd.to_numeric(weather_df[f"{col}_base"], errors="coerce")
            )
            weather_df = weather_df.drop(columns=[f"{col}_base"])
    else:
        weather_df = weather_defaults

    generation_base = calendar_df.merge(weather_df, on="date", how="left", validate="one_to_one")

    known_targets = working_history["y"].astype(float).tolist()
    forecasts: list[dict[str, float | pd.Timestamp]] = []

    for _, row in generation_base.iterrows():
        feature_row: dict[str, float | int] = {}
        for column in generation_base.columns:
            if column == "date":
                continue
            feature_row[column] = float(row[column]) if pd.notna(row[column]) else 0.0

        for lag in sorted(set(lags)):
            feature_row[f"lag_{lag}"] = float(known_targets[-lag])

        model_input = pd.DataFrame([feature_row])
        for column in feature_columns:
            if column not in model_input.columns:
                model_input[column] = 0.0
        model_input = model_input[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        prediction = max(0.0, float(model.predict(model_input)[0]))
        known_targets.append(prediction)
        forecasts.append({"date": row["date"], "predicted": prediction})

    forecast_df = pd.DataFrame(forecasts)
    forecast_df = forecast_df[forecast_df["date"] >= target_start].copy()
    return forecast_df.sort_values("date").head(window_days).reset_index(drop=True)
