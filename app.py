from __future__ import annotations

import base64
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.config import get_config
from src.inference import (
    MAX_OPEN_METEO_FORECAST_DAYS,
    build_production_plan,
    generate_operational_forecast_window,
)


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _inject_background(image_path: Path) -> None:
    """Apply a bakery photo as page background while keeping widgets readable."""
    if not image_path.exists():
        return

    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    st.markdown(
        f"""
        <style>
        :root {{
            --bakery-text: #2a1a0f;
        }}

        .stApp {{
            background:
                linear-gradient(rgba(255, 248, 235, 0.70), rgba(255, 248, 235, 0.70)),
                url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center center;
            background-attachment: fixed;
        }}

        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}

        [data-testid="stSidebar"] > div:first-child {{
            background: rgba(255, 255, 255, 0.88);
            border-right: 1px solid rgba(110, 73, 38, 0.15);
        }}

        .block-container {{
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid rgba(110, 73, 38, 0.15);
            border-radius: 14px;
            padding: 1.2rem 1.4rem 1.4rem 1.4rem;
        }}

        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
        .stApp p, .stApp label, .stApp span, .stApp li, .stApp small,
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stMetricLabel"],
        .stApp [data-testid="stMetricValue"] {{
            color: var(--bakery-text) !important;
        }}

        .stApp input, .stApp textarea, .stApp select,
        .stApp [data-baseweb="select"] *,
        .stApp [data-testid="stDateInput"] *,
        .stApp [data-testid="stSlider"] * {{
            color: var(--bakery-text) !important;
        }}

        .stApp [data-testid="stDateInput"] [data-baseweb="input"] {{
            background: rgba(255, 255, 255, 0.96) !important;
            border: 1px solid rgba(110, 73, 38, 0.35) !important;
            border-radius: 8px !important;
        }}

        .stApp [data-testid="stDateInput"] input {{
            background: rgba(255, 255, 255, 0.96) !important;
            color: var(--bakery-text) !important;
            -webkit-text-fill-color: var(--bakery-text) !important;
        }}

        .stApp [data-testid="stDateInput"] svg {{
            fill: var(--bakery-text) !important;
            color: var(--bakery-text) !important;
        }}

        .stApp [data-testid="stDataFrame"] {{
            background: rgba(255, 255, 255, 0.92);
            border-radius: 10px;
        }}

        .stApp [data-testid="stSidebar"] * {{
            color: var(--bakery-text) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_metrics(metrics_path: str) -> dict:
    return _load_json(Path(metrics_path))


@st.cache_data(show_spinner=False)
def load_model_table(model_table_path: str) -> pd.DataFrame:
    df = pd.read_csv(model_table_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    return df.dropna(subset=["date", "y"]).sort_values("date").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    return joblib.load(model_path)


def run_training(project_root: Path) -> tuple[bool, str]:
    command = [sys.executable, "-m", "src.train"]
    completed = subprocess.run(
        command,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    output = (completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else "")
    return completed.returncode == 0, output.strip()


def main() -> None:
    st.set_page_config(page_title="Prévision Boulangerie", page_icon="🥖", layout="centered")

    config = get_config()
    _inject_background(config.project_root / "assets" / "bakery_background.jpg")
    st.title("Prévision ventes boulangerie")
    st.caption("Interface simplifiée: choisissez une date et obtenez la prévision pour cette date + 3 jours.")
    st.caption(f"Localisation météo: {config.city} ({config.latitude}, {config.longitude})")

    required_files = [
        config.metrics_output_path,
        config.model_output_path,
        config.model_table_output_path,
    ]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        st.warning("Fichiers requis manquants. Lancez d'abord `python -m src.train`.")
        st.code("\n".join(missing_files))
        return

    with st.expander("Rafraîchir le modèle", expanded=False):
        if st.button("Relancer l'entraînement"):
            with st.spinner("Entraînement en cours..."):
                ok, logs = run_training(config.project_root)
            if ok:
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success("Entraînement terminé.")
            else:
                st.error("Échec entraînement.")
            st.code(logs or "Aucun log", language="bash")

    metrics = load_metrics(str(config.metrics_output_path))
    model = load_model(str(config.model_output_path))
    model_table = load_model_table(str(config.model_table_output_path))

    today = pd.Timestamp.today().normalize().date()
    max_start_date = (pd.Timestamp.today().normalize() + pd.Timedelta(days=MAX_OPEN_METEO_FORECAST_DAYS - 4)).date()

    st.subheader("Paramètres")
    selected_date = st.date_input(
        "Jour à prédire",
        value=today,
        min_value=today,
        max_value=max_start_date,
        help="La date est limitée pour garantir la disponibilité météo fiable (prévision + 3 jours).",
    )

    safety_margin_pct = st.slider("Marge de sécurité (%)", min_value=0, max_value=30, value=10, step=1)
    safety_margin = safety_margin_pct / 100.0

    predict_clicked = st.button("Calculer la prévision (4 jours)", type="primary")

    if not predict_clicked:
        st.info(
            f"Sélectionnez une date entre {today} et {max_start_date}, puis cliquez sur le bouton de calcul."
        )
        return

    feature_columns = list(getattr(model, "feature_names_in_", []))
    if not feature_columns:
        feature_columns = [c for c in model_table.columns if c not in {"date", "y"}]

    try:
        forecast_df = generate_operational_forecast_window(
            model=model,
            history_df=model_table,
            feature_columns=feature_columns,
            lags=config.lags,
            target_start_date=pd.Timestamp(selected_date),
            window_days=4,
            school_zone=config.school_zone,
            latitude=config.latitude,
            longitude=config.longitude,
        )
    except Exception as exc:
        st.error(
            "Prévision impossible pour cette date car les données météo fiables sont indisponibles "
            "sur la fenêtre demandée."
        )
        st.code(str(exc))
        return

    plan_df = build_production_plan(
        forecast_df=forecast_df,
        residual_std=float(metrics.get("rmse", 20.0)),
        safety_margin=safety_margin,
    )

    product_name = metrics.get("top_product", "Produit cible")
    st.subheader(f"Résultat pour {product_name}")

    first_day = plan_df.iloc[0]
    col1, col2 = st.columns(2)
    col1.metric("Prévision jour choisi", f"{int(round(first_day['predicted']))} unités")
    col2.metric("Production recommandée", f"{int(first_day['recommended_qty'])} unités")

    st.caption(
        f"Fenêtre: {plan_df['date'].min().date()} -> {plan_df['date'].max().date()} | "
        f"MAE historique: {metrics.get('mae', 0.0):.1f} | RMSE: {metrics.get('rmse', 0.0):.1f}"
    )

    display_df = plan_df.copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
    display_df = display_df.rename(
        columns={
            "date": "Date",
            "predicted": "Prévision",
            "lower_bound": "Borne basse",
            "upper_bound": "Borne haute",
            "recommended_qty": "Production recommandée",
        }
    )

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    chart_df = plan_df.copy().set_index("date")
    st.line_chart(chart_df[["predicted", "recommended_qty"]], use_container_width=True)

    st.download_button(
        label="Télécharger le plan (CSV)",
        data=display_df.to_csv(index=False),
        file_name=f"plan_production_{selected_date}_{selected_date + timedelta(days=3)}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
