from __future__ import annotations

import warnings
from datetime import date, timedelta

import holidays
import pandas as pd


def _get_school_holiday_checker():
    try:
        from vacances_scolaires_france import SchoolHolidayDates

        return SchoolHolidayDates()
    except Exception as exc:  # pragma: no cover - defensive fallback
        warnings.warn(f"School holiday package unavailable: {exc}")
        return None


def _is_bridge_day(current_day: date, holiday_dates: set[date]) -> bool:
    """Mark bridge days around public holidays and weekends."""
    if current_day.weekday() >= 5 or current_day in holiday_dates:
        return False

    prev_day = current_day - timedelta(days=1)
    next_day = current_day + timedelta(days=1)

    prev_is_weekend = prev_day.weekday() >= 5
    next_is_weekend = next_day.weekday() >= 5
    prev_is_holiday = prev_day in holiday_dates
    next_is_holiday = next_day in holiday_dates

    return (
        (prev_is_holiday and next_is_weekend)
        or (next_is_holiday and prev_is_weekend)
        or (prev_is_holiday and next_is_holiday)
    )


def build_calendar_features(date_index: pd.DatetimeIndex, zone: str = "B") -> pd.DataFrame:
    """Build deterministic calendar features for daily forecasting."""
    if len(date_index) == 0:
        raise ValueError("Cannot build calendar features from an empty date index.")

    dates = pd.to_datetime(pd.Index(date_index), errors="coerce").dropna().normalize()
    if len(dates) == 0:
        raise ValueError("Date index could not be parsed into valid dates.")

    calendar_df = (
        pd.DataFrame({"date": dates})
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    calendar_df["day_of_week"] = calendar_df["date"].dt.dayofweek
    calendar_df["is_weekend"] = (calendar_df["day_of_week"] >= 5).astype(int)
    calendar_df["week_of_year"] = calendar_df["date"].dt.isocalendar().week.astype(int)
    calendar_df["month"] = calendar_df["date"].dt.month.astype(int)
    calendar_df["is_month_start"] = calendar_df["date"].dt.is_month_start.astype(int)
    calendar_df["is_month_end"] = calendar_df["date"].dt.is_month_end.astype(int)

    years = sorted(calendar_df["date"].dt.year.unique().tolist())
    french_holidays = holidays.country_holidays("FR", years=years)
    holiday_dates = {d for d in french_holidays.keys()}

    calendar_df["is_public_holiday"] = calendar_df["date"].dt.date.isin(holiday_dates).astype(int)

    school_checker = _get_school_holiday_checker()
    if school_checker is None:
        calendar_df["is_school_holiday_zone_b"] = 0
    else:
        try:
            calendar_df["is_school_holiday_zone_b"] = (
                calendar_df["date"]
                .dt.date.apply(lambda d: int(bool(school_checker.is_holiday_for_zone(d, zone))))
                .astype(int)
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            warnings.warn(f"Could not compute school holidays for zone {zone}: {exc}")
            calendar_df["is_school_holiday_zone_b"] = 0

    calendar_df["is_bridge_day"] = (
        calendar_df["date"].dt.date.apply(lambda d: int(_is_bridge_day(d, holiday_dates))).astype(int)
    )

    return calendar_df
