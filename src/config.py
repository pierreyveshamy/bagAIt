from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ProjectConfig:
    """Central configuration for paths and modeling defaults."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    city: str = "La Baule-Escoublac"
    country: str = "FR"
    latitude: float = 47.2867
    longitude: float = -2.3922
    altitude: int = 10
    school_zone: str = "B"
    lags: tuple[int, ...] = (1, 7, 14, 28)
    test_size: float = 0.2
    forecast_horizon_days: int = 7
    default_safety_margin: float = 0.1
    sales_csv_env_var: str = "SALES_CSV_PATH"
    forecast_start_date_env_var: str = "FORECAST_START_DATE"

    data_raw_dir: Path = field(init=False)
    data_processed_dir: Path = field(init=False)
    data_external_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    outputs_figures_dir: Path = field(init=False)

    sales_csv_path: Path = field(init=False)
    model_output_path: Path = field(init=False)
    metrics_output_path: Path = field(init=False)
    predictions_output_path: Path = field(init=False)
    production_plan_output_path: Path = field(init=False)
    figure_output_path: Path = field(init=False)
    model_table_output_path: Path = field(init=False)
    meteostat_cache_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.project_root = self.project_root.resolve()

        self.data_raw_dir = self.project_root / "data" / "raw"
        self.data_processed_dir = self.project_root / "data" / "processed"
        self.data_external_dir = self.project_root / "data" / "external"
        self.models_dir = self.project_root / "models"
        self.outputs_dir = self.project_root / "outputs"
        self.outputs_figures_dir = self.outputs_dir / "figures"

        env_path = os.getenv(self.sales_csv_env_var, "").strip()
        if env_path:
            self.sales_csv_path = self._resolve_user_path(env_path)
        else:
            self.sales_csv_path = self.data_raw_dir / "bakery_sales.csv"

        self.model_output_path = self.models_dir / "linear_regression_top_product.joblib"
        self.metrics_output_path = self.outputs_dir / "metrics.json"
        self.predictions_output_path = self.outputs_dir / "predictions.csv"
        self.production_plan_output_path = self.outputs_dir / "production_plan.csv"
        self.figure_output_path = self.outputs_figures_dir / "pred_vs_actual.png"
        self.model_table_output_path = self.data_processed_dir / "model_table.csv"
        self.meteostat_cache_dir = self.data_external_dir / "meteostat_cache"

    def _resolve_user_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()


def get_config() -> ProjectConfig:
    """Factory helper used by the training entrypoint."""
    return ProjectConfig()
