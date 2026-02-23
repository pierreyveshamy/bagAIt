from __future__ import annotations

import numpy as np
import pandas as pd

from src.inference import (
    MAX_OPEN_METEO_FORECAST_DAYS,
    build_production_plan,
    generate_future_forecast,
    generate_operational_forecast_window,
    resolve_forecast_start_date,
)


class LagOneModel:
    """Simple deterministic model for tests: prediction equals lag_1."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["lag_1"].to_numpy(dtype=float)


def _build_history_frame() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    y = np.linspace(100, 139, len(dates))

    return pd.DataFrame(
        {
            "date": dates,
            "y": y,
            "day_of_week": dates.dayofweek,
            "is_weekend": (dates.dayofweek >= 5).astype(int),
            "week_of_year": dates.isocalendar().week.astype(int),
            "month": dates.month,
            "is_month_start": dates.is_month_start.astype(int),
            "is_month_end": dates.is_month_end.astype(int),
            "is_public_holiday": 0,
            "is_school_holiday_zone_b": 0,
            "is_bridge_day": 0,
            "tavg": 15.0,
            "tmin": 8.0,
            "tmax": 20.0,
            "prcp": 0.0,
            "wspd": 12.0,
        }
    )


def test_resolve_forecast_start_date() -> None:
    last_history = pd.Timestamp("2022-09-30")
    resolved = resolve_forecast_start_date(last_history, "2022-01-01")
    assert resolved == pd.Timestamp("2022-10-01")


def test_generate_future_forecast(monkeypatch) -> None:
    history_df = _build_history_frame()

    def fake_weather_historical(*args, **kwargs):
        start = pd.Timestamp(kwargs["start_date"])
        end = pd.Timestamp(kwargs["end_date"])
        days = pd.date_range(start, end, freq="D")
        return pd.DataFrame(
            {
                "date": days,
                "tavg": 16.0,
                "tmin": 9.0,
                "tmax": 21.0,
                "prcp": 1.0,
                "wspd": 10.0,
            }
        )

    def fake_weather_forecast(*args, **kwargs):
        start = pd.Timestamp(kwargs["start_date"])
        end = pd.Timestamp(kwargs["end_date"])
        days = pd.date_range(start, end, freq="D")
        return pd.DataFrame(
            {
                "date": days,
                "tavg": 18.0,
                "tmin": 10.0,
                "tmax": 24.0,
                "prcp": 0.0,
                "wspd": 12.0,
            }
        )

    monkeypatch.setattr("src.inference.fetch_weather_features", fake_weather_historical)
    monkeypatch.setattr("src.inference.fetch_weather_forecast", fake_weather_forecast)

    feature_columns = [
        "day_of_week",
        "is_weekend",
        "week_of_year",
        "month",
        "is_month_start",
        "is_month_end",
        "is_public_holiday",
        "is_school_holiday_zone_b",
        "is_bridge_day",
        "tavg",
        "tmin",
        "tmax",
        "prcp",
        "wspd",
        "lag_1",
        "lag_7",
    ]

    forecast = generate_future_forecast(
        model=LagOneModel(),
        history_df=history_df,
        feature_columns=feature_columns,
        lags=(1, 7),
        horizon_days=7,
        school_zone="B",
        latitude=47.2867,
        longitude=-2.3922,
        altitude=10,
        forecast_start_date="2024-02-10",
    )

    assert len(forecast) == 7
    assert set(forecast.columns) == {"date", "predicted"}
    assert (forecast["predicted"] >= 0).all()
    assert forecast["date"].min() == pd.Timestamp("2024-02-10")


def test_build_production_plan() -> None:
    forecast_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-03-01", periods=3, freq="D"),
            "predicted": [120.4, 98.2, 140.8],
        }
    )

    plan = build_production_plan(forecast_df, residual_std=12.0, safety_margin=0.1)

    assert list(plan.columns) == ["date", "predicted", "lower_bound", "upper_bound", "recommended_qty"]
    assert len(plan) == 3
    assert (plan["lower_bound"] >= 0).all()
    assert (plan["recommended_qty"] >= plan["predicted"]).all()


def test_generate_operational_forecast_window(monkeypatch) -> None:
    history_df = _build_history_frame()

    def fake_weather_forecast(*args, **kwargs):
        start = pd.Timestamp(kwargs["start_date"])
        end = pd.Timestamp(kwargs["end_date"])
        days = pd.date_range(start, end, freq="D")
        return pd.DataFrame(
            {
                "date": days,
                "tavg": 18.0,
                "tmin": 10.0,
                "tmax": 24.0,
                "prcp": 0.0,
                "wspd": 12.0,
            }
        )

    monkeypatch.setattr("src.inference.fetch_weather_forecast", fake_weather_forecast)

    feature_columns = [
        "day_of_week",
        "is_weekend",
        "week_of_year",
        "month",
        "is_month_start",
        "is_month_end",
        "is_public_holiday",
        "is_school_holiday_zone_b",
        "is_bridge_day",
        "tavg",
        "tmin",
        "tmax",
        "prcp",
        "wspd",
        "lag_1",
        "lag_7",
    ]

    today = pd.Timestamp.today().normalize()
    forecast = generate_operational_forecast_window(
        model=LagOneModel(),
        history_df=history_df,
        feature_columns=feature_columns,
        lags=(1, 7),
        target_start_date=today,
        window_days=4,
        school_zone="B",
        latitude=47.2867,
        longitude=-2.3922,
    )

    assert len(forecast) == 4
    assert forecast["date"].min() == today
    assert forecast["date"].max() == today + pd.Timedelta(days=3)


def test_generate_operational_forecast_window_rejects_too_far_date(monkeypatch) -> None:
    history_df = _build_history_frame()
    future_start = pd.Timestamp.today().normalize() + pd.Timedelta(days=MAX_OPEN_METEO_FORECAST_DAYS)

    feature_columns = [
        "day_of_week",
        "is_weekend",
        "week_of_year",
        "month",
        "is_month_start",
        "is_month_end",
        "is_public_holiday",
        "is_school_holiday_zone_b",
        "is_bridge_day",
        "tavg",
        "tmin",
        "tmax",
        "prcp",
        "wspd",
        "lag_1",
        "lag_7",
    ]

    try:
        generate_operational_forecast_window(
            model=LagOneModel(),
            history_df=history_df,
            feature_columns=feature_columns,
            lags=(1, 7),
            target_start_date=future_start,
            window_days=4,
            school_zone="B",
            latitude=47.2867,
            longitude=-2.3922,
        )
        assert False, "Expected ValueError for too far target date"
    except ValueError as exc:
        assert "weather horizon" in str(exc).lower()
