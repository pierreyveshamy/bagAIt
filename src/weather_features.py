from __future__ import annotations

import os
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

WEATHER_COLUMNS = ["tavg", "tmin", "tmax", "prcp", "wspd"]


def _to_timestamp(raw_date: pd.Timestamp | datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(raw_date)
    if pd.isna(ts):
        raise ValueError(f"Invalid date value: {raw_date}")
    return ts.normalize()


def _coerce_weather_frame(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("Weather data must contain a 'date' column.")

    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce").dt.normalize()
    clean = clean.dropna(subset=["date"])

    for column in WEATHER_COLUMNS:
        if column not in clean.columns:
            clean[column] = pd.NA
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean = clean[["date", *WEATHER_COLUMNS]].sort_values("date")
    clean = clean.drop_duplicates(subset=["date"], keep="last")
    return clean.reset_index(drop=True)


def _fetch_from_meteostat(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    latitude: float,
    longitude: float,
    altitude: int,
    cache_directory: str | Path | None = None,
) -> pd.DataFrame:
    if cache_directory is not None:
        cache_path = Path(cache_directory)
        cache_path.mkdir(parents=True, exist_ok=True)
        # Meteostat v2 reads config from MS_* env vars.
        os.environ["MS_CACHE_DIRECTORY"] = str(cache_path)

    try:
        # Meteostat v1 API
        from meteostat import Daily, Point

        point = Point(latitude, longitude, altitude)
        weather = Daily(point, start_date, end_date).fetch()
    except ImportError:
        # Meteostat v2 API
        from meteostat import Point, daily as meteostat_daily

        point = Point(latitude, longitude, altitude)
        series = meteostat_daily(point, start=start_date, end=end_date)
        weather = series.fetch() if hasattr(series, "fetch") else series

    if not isinstance(weather, pd.DataFrame) or weather.empty:
        raise ValueError("Meteostat returned an empty weather dataset.")

    weather = weather.reset_index()
    if "time" in weather.columns:
        weather = weather.rename(columns={"time": "date"})

    return _coerce_weather_frame(weather)


def _fetch_from_open_meteo_archive(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": (
            "temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
            "precipitation_sum,wind_speed_10m_max"
        ),
        "timezone": "Europe/Paris",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    payload = response.json()
    daily_payload = payload.get("daily", {})
    if not daily_payload or "time" not in daily_payload:
        raise ValueError("Open-Meteo response has no daily weather values.")

    weather = pd.DataFrame(daily_payload).rename(
        columns={
            "time": "date",
            "temperature_2m_mean": "tavg",
            "temperature_2m_min": "tmin",
            "temperature_2m_max": "tmax",
            "precipitation_sum": "prcp",
            "wind_speed_10m_max": "wspd",
            "windspeed_10m_max": "wspd",
        }
    )

    return _coerce_weather_frame(weather)


def _fetch_from_open_meteo_forecast(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": (
            "temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
            "precipitation_sum,wind_speed_10m_max"
        ),
        "timezone": "Europe/Paris",
        "forecast_days": 16,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    payload = response.json()
    daily_payload = payload.get("daily", {})
    if not daily_payload or "time" not in daily_payload:
        raise ValueError("Open-Meteo forecast response has no daily values.")

    weather = pd.DataFrame(daily_payload).rename(
        columns={
            "time": "date",
            "temperature_2m_mean": "tavg",
            "temperature_2m_min": "tmin",
            "temperature_2m_max": "tmax",
            "precipitation_sum": "prcp",
            "wind_speed_10m_max": "wspd",
            "windspeed_10m_max": "wspd",
        }
    )
    weather["date"] = pd.to_datetime(weather["date"], errors="coerce").dt.normalize()
    weather = weather[(weather["date"] >= start_date) & (weather["date"] <= end_date)]

    return _coerce_weather_frame(weather)


def _reindex_and_impute(
    weather_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    full_range = pd.date_range(start_date, end_date, freq="D")
    weather = weather_df.set_index("date").reindex(full_range)
    weather.index.name = "date"
    weather = weather.reset_index()

    weather[WEATHER_COLUMNS] = weather[WEATHER_COLUMNS].ffill().bfill()
    medians = weather[WEATHER_COLUMNS].median(numeric_only=True)
    weather[WEATHER_COLUMNS] = weather[WEATHER_COLUMNS].fillna(medians)

    if weather[WEATHER_COLUMNS].isna().any().any():
        warnings.warn("Missing weather values remain after imputation. Filling with zeros.")
        weather[WEATHER_COLUMNS] = weather[WEATHER_COLUMNS].fillna(0.0)

    return weather


def fetch_weather_features(
    start_date: pd.Timestamp | datetime | str,
    end_date: pd.Timestamp | datetime | str,
    latitude: float,
    longitude: float,
    altitude: int,
    cache_directory: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch historical daily weather with Meteostat first, then Open-Meteo archive fallback."""
    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    if end_ts < start_ts:
        raise ValueError("end_date must be greater than or equal to start_date")

    try:
        weather = _fetch_from_meteostat(
            start_ts,
            end_ts,
            latitude,
            longitude,
            altitude,
            cache_directory=cache_directory,
        )
    except Exception as meteostat_error:
        warnings.warn(f"Meteostat failed ({meteostat_error}). Falling back to Open-Meteo archive.")
        weather = _fetch_from_open_meteo_archive(start_ts, end_ts, latitude, longitude)

    return _reindex_and_impute(weather, start_ts, end_ts)


def fetch_weather_forecast(
    start_date: pd.Timestamp | datetime | str,
    end_date: pd.Timestamp | datetime | str,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """Fetch future weather forecast from Open-Meteo and return daily features."""
    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    if end_ts < start_ts:
        raise ValueError("end_date must be greater than or equal to start_date")

    weather = _fetch_from_open_meteo_forecast(start_ts, end_ts, latitude, longitude)
    return _reindex_and_impute(weather, start_ts, end_ts)


def build_placeholder_weather_frame(
    start_date: pd.Timestamp | datetime | str,
    end_date: pd.Timestamp | datetime | str,
) -> pd.DataFrame:
    """Fallback weather frame used when online providers are unavailable."""
    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date)
    date_range = pd.date_range(start_ts, end_ts, freq="D")

    placeholder = pd.DataFrame({"date": date_range})
    for column in WEATHER_COLUMNS:
        placeholder[column] = 0.0

    return placeholder
