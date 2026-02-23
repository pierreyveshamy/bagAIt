from __future__ import annotations

import json
import logging
import os

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.calendar_features import build_calendar_features
from src.config import get_config
from src.feature_engineering import (
    aggregate_daily_product_sales,
    build_top_product_daily_series,
    prepare_model_table,
    select_top_product,
)
from src.inference import build_production_plan, generate_future_forecast, resolve_forecast_start_date
from src.io_utils import ensure_project_dirs, load_transactions
from src.modeling import (
    build_predictions_frame,
    evaluate,
    temporal_train_test_split,
    train_linear_regression,
)
from src.weather_features import build_placeholder_weather_frame, fetch_weather_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)
logging.getLogger("meteostat").setLevel(logging.ERROR)


def _plot_predictions(predictions_df: pd.DataFrame, figure_path: str, top_product: str) -> None:
    """Save a plot of actual vs predicted sales on the test period."""
    plt.figure(figsize=(11, 5))
    plt.plot(predictions_df["date"], predictions_df["actual"], label="Actual", linewidth=2)
    plt.plot(predictions_df["date"], predictions_df["predicted"], label="Predicted", linestyle="--")
    plt.title(f"Actual vs Predicted Daily Sales - {top_product}")
    plt.xlabel("Date")
    plt.ylabel("Quantity sold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=120)
    plt.close()


def main() -> None:
    config = get_config()

    ensure_project_dirs(
        [
            config.data_raw_dir,
            config.data_processed_dir,
            config.data_external_dir,
            config.models_dir,
            config.outputs_dir,
            config.outputs_figures_dir,
        ]
    )

    logger.info("Loading sales data from %s", config.sales_csv_path)
    transactions_df = load_transactions(config.sales_csv_path)
    logger.info("Loaded %d clean transaction rows.", len(transactions_df))

    daily_sales_df = aggregate_daily_product_sales(transactions_df)
    top_product = select_top_product(daily_sales_df)
    logger.info("Top product selected automatically: %s", top_product)

    target_daily_df = build_top_product_daily_series(daily_sales_df, top_product)
    target_daily_df["date"] = pd.to_datetime(target_daily_df["date"], errors="coerce").dt.normalize()

    calendar_df = build_calendar_features(pd.DatetimeIndex(target_daily_df["date"]), zone=config.school_zone)

    start_date = target_daily_df["date"].min()
    end_date = target_daily_df["date"].max()

    try:
        weather_df = fetch_weather_features(
            start_date=start_date,
            end_date=end_date,
            latitude=config.latitude,
            longitude=config.longitude,
            altitude=config.altitude,
            cache_directory=config.meteostat_cache_dir,
        )
        logger.info("Weather features loaded successfully.")
    except Exception as exc:
        logger.warning("Weather download failed (%s). Using placeholder weather values.", exc)
        weather_df = build_placeholder_weather_frame(start_date, end_date)

    model_df = prepare_model_table(
        daily_target_df=target_daily_df,
        calendar_df=calendar_df,
        weather_df=weather_df,
        lags=config.lags,
    )
    model_df.to_csv(config.model_table_output_path, index=False)
    logger.info("Prepared model table saved to %s", config.model_table_output_path)

    X_train, X_test, y_train, y_test, train_df, test_df = temporal_train_test_split(
        model_df, test_size=config.test_size
    )
    logger.info("Train rows: %d | Test rows: %d", len(train_df), len(test_df))

    model = train_linear_regression(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)
    train_residual_std = float((y_train - model.predict(X_train)).std(ddof=1))

    y_pred = model.predict(X_test)
    predictions_df = build_predictions_frame(test_df["date"], y_test, y_pred)

    predictions_df.to_csv(config.predictions_output_path, index=False)
    joblib.dump(model, config.model_output_path)

    feature_columns = X_train.columns.tolist()
    residual_std_for_planning = metrics["rmse"] if pd.isna(train_residual_std) else max(train_residual_std, 1.0)
    forecast_start_override = os.getenv(config.forecast_start_date_env_var, "").strip() or None
    effective_forecast_start = resolve_forecast_start_date(model_df["date"].max(), forecast_start_override)
    try:
        future_forecast_df = generate_future_forecast(
            model=model,
            history_df=model_df,
            feature_columns=feature_columns,
            lags=config.lags,
            horizon_days=config.forecast_horizon_days,
            school_zone=config.school_zone,
            latitude=config.latitude,
            longitude=config.longitude,
            altitude=config.altitude,
            cache_directory=config.meteostat_cache_dir,
            forecast_start_date=effective_forecast_start,
        )
    except Exception as exc:
        logger.warning("Future forecast generation failed (%s). Using naive fallback forecast.", exc)
        fallback_start = effective_forecast_start
        fallback_dates = pd.date_range(fallback_start, periods=config.forecast_horizon_days, freq="D")
        fallback_value = float(model_df["y"].iloc[-1])
        future_forecast_df = pd.DataFrame({"date": fallback_dates, "predicted": fallback_value})

    production_plan_df = build_production_plan(
        forecast_df=future_forecast_df,
        residual_std=residual_std_for_planning,
        safety_margin=config.default_safety_margin,
    )
    production_plan_df.to_csv(config.production_plan_output_path, index=False)

    metrics_payload = {
        "top_product": top_product,
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "forecast_horizon_days": config.forecast_horizon_days,
        "forecast_start_date": effective_forecast_start.strftime("%Y-%m-%d"),
        "default_safety_margin": config.default_safety_margin,
        "city": config.city,
        "latitude": config.latitude,
        "longitude": config.longitude,
    }
    with open(config.metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    _plot_predictions(predictions_df, str(config.figure_output_path), top_product)

    logger.info("Training completed.")
    logger.info("MAE: %.4f", metrics["mae"])
    logger.info("RMSE: %.4f", metrics["rmse"])
    logger.info("Model saved to %s", config.model_output_path)
    logger.info("Predictions saved to %s", config.predictions_output_path)
    logger.info("Production plan saved to %s", config.production_plan_output_path)
    logger.info("Metrics saved to %s", config.metrics_output_path)
    logger.info("Figure saved to %s", config.figure_output_path)


if __name__ == "__main__":
    main()
