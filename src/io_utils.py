from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"date", "time", "ticket_number", "article", "quantity", "unit_price"}


def ensure_project_dirs(paths: list[Path]) -> None:
    """Create required directories if they are missing."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _parse_french_price(price_series: pd.Series) -> pd.Series:
    """Convert price text like '0,90 EUR' into float values."""
    cleaned = (
        price_series.astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.replace("EUR", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_transactions(csv_path: Path) -> pd.DataFrame:
    """Load and sanitize the transactional bakery CSV file."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Sales file not found: {csv_path}. "
            "Copy the dataset to data/raw/bakery_sales.csv or set SALES_CSV_PATH."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"The input dataset is empty: {csv_path}")

    # Drop generated index columns frequently present in exported CSV files.
    unnamed_cols = [col for col in df.columns if col.lower().startswith("unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Normalize column names to avoid case sensitivity issues.
    df = df.rename(columns={col: col.strip().lower() for col in df.columns})

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            "The dataset does not contain expected columns. "
            f"Missing: {sorted(missing_columns)}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["time"] = df["time"].astype(str).str.strip()
    df["article"] = df["article"].astype(str).str.strip()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price_eur"] = _parse_french_price(df["unit_price"])

    # Keep only valid, positive transactions for forecasting daily demand.
    df = df.dropna(subset=["date", "article", "quantity"])
    df = df[df["article"] != ""]
    df = df[df["quantity"] > 0]

    if df.empty:
        raise ValueError(
            "No usable rows left after cleaning. "
            "Check date/article/quantity columns in the source CSV."
        )

    df = df.sort_values(["date", "time", "ticket_number"]).reset_index(drop=True)
    return df
