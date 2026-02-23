# Bakery Daily Sales Forecasting (La Baule)

## Objectif
Ce projet construit un pipeline ML complet pour prédire les ventes journalières du produit le plus vendu d'une boulangerie.
Le but métier est d'aider la production quotidienne pour limiter gaspillage et ruptures.

## Fonctionnalités
- Nettoyage des ventes transactionnelles.
- Agrégation journalière par produit.
- Sélection automatique du produit le plus vendu.
- Enrichissement calendrier (fériés France + vacances scolaires zone B + ponts).
- Enrichissement météo (Meteostat/Open-Meteo) pour La Baule-Escoublac.
- Features de lag (1, 7, 14, 28 jours).
- Baseline `LinearRegression` avec split temporel (80/20 sans shuffle).
- Évaluation MAE/RMSE.
- Sauvegarde modèle, prédictions test et graphique.
- Génération d'un plan de production 7 jours.
- Prévisions alignées sur la date courante (ex: 2026) même si l'historique s'arrête en 2022.
- Interface Streamlit pour le boulanger.

## Structure
```text
bagAIt/
├── app.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── models/
├── outputs/
│   └── figures/
├── notebooks/
├── src/
└── tests/
```

## Installation
```bash
cd /Users/pierreyves/bagAIt
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Copie du dataset local:
```bash
cp "/Users/pierreyves/Downloads/Bakery sales.csv" "/Users/pierreyves/bagAIt/data/raw/bakery_sales.csv"
```

## Entraînement
```bash
python -m src.train
```

Artefacts générés:
- `data/processed/model_table.csv`
- `models/linear_regression_top_product.joblib`
- `outputs/metrics.json`
- `outputs/predictions.csv`
- `outputs/production_plan.csv`
- `outputs/figures/pred_vs_actual.png`

## Interface Streamlit
Lancer l'application métier:
```bash
streamlit run app.py
```

Image de fond optionnelle:
- déposer l'image dans `assets/bakery_background.jpg`
- l'interface l'appliquera automatiquement au chargement

Fonctions de l'interface:
- Choix d'un jour de prévision.
- Affichage de la prévision pour ce jour + les 3 jours suivants.
- Limitation automatique aux dates avec météo fiable disponible.
- Recommandation de production (avec marge de sécurité).
- Export CSV du plan.

## Tests
```bash
pytest -q
```

## Variable optionnelle
Chemin dataset personnalisé:
```bash
export SALES_CSV_PATH="/absolute/path/to/your_sales.csv"
python -m src.train
```

Date de début des prévisions (sinon: date du jour):
```bash
export FORECAST_START_DATE="2026-02-24"
python -m src.train
```

## Git/GitHub (premier push)
```bash
cd /Users/pierreyves/bagAIt
git init
git branch -M main
git add .
git commit -m "Initial commit: bakery forecasting pipeline + streamlit app"
git remote add origin https://github.com/<GITHUB_USER>/<REPO_NAME>.git
git push -u origin main
```
