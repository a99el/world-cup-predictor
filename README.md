# FIFA World Cup 2026 Match Predictor

An end-to-end machine learning project that predicts FIFA World Cup 2026 match outcomes and simulates the full tournament bracket — built as an ML engineering portfolio piece.

## What it does

- **Predicts** match outcomes (Home Win / Draw / Away Win) using Logistic Regression, Random Forest, and XGBoost trained on historical international football data
- **Simulates** the 2026 tournament bracket 10,000 times via Monte Carlo to produce champion/finalist/semi-finalist probabilities
- **Explains** individual predictions with SHAP feature importance
- **Visualises** everything in an interactive Streamlit dashboard

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data | Pandas, NumPy, PyArrow |
| Models | Scikit-Learn, XGBoost |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Config | PyYAML |
| Tests | Pytest |

---

## Project Structure

```
world-cup-predictor/
├── app.py                         # Streamlit dashboard
├── config/config.yaml             # All hyperparams, paths, feature lists
├── data/
│   ├── raw/                       # Source CSVs (gitignored)
│   └── processed/                 # Parquet artefacts (gitignored)
├── models/                        # Saved model files (gitignored)
├── reports/                       # Confusion matrices, SHAP plots
├── src/
│   ├── data/
│   │   ├── ingestion.py           # Download + load pipeline
│   │   └── preprocessing.py      # Clean, label, point-in-time Elo join
│   ├── features/
│   │   └── feature_engineering.py # win_rate, goal_diff_per_match, conf_strength
│   ├── models/
│   │   ├── train.py               # Temporal split, LR/RF/XGB training
│   │   ├── evaluate.py            # Accuracy, F1, log loss, confusion matrix
│   │   └── predict.py             # Load model, predict a single match
│   └── simulation/
│       └── world_cup_simulator.py # Monte Carlo bracket simulation
└── tests/                         # Unit tests
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download match history and run the full pipeline
python -m src.data.ingestion        # downloads international_results.csv
python -m src.data.preprocessing    # cleans data, joins Elo features
python -m src.features.feature_engineering
python -m src.models.train          # trains models, saves best_model.pkl
python -m src.models.evaluate       # prints metrics, saves plots to reports/

# 3. Launch the dashboard
streamlit run app.py
```

---

## Data Sources

| Dataset | Source | Notes |
|---|---|---|
| International match results | [martj42/international-football-results](https://github.com/martj42/international-football-results) | ~47k matches since 1872 |
| Elo ratings | `data/raw/elo_ratings_wc2026.csv` | 48 WC 2026 teams, 1901–2026 |

---

## Model Approach

### Temporal Split

Training data: matches **before** 2018  
Test data: matches **from** 2018 onwards  

Random splits are explicitly avoided — using future matches to predict past ones would constitute data leakage in a time-ordered sports dataset.

### Feature Set

All features are derived from **point-in-time Elo snapshots** (no look-ahead leakage):

- `elo_diff` — the primary signal: home Elo minus away Elo
- `home/away_rating` — absolute Elo strength
- `home/away_win_rate` — cumulative win percentage
- `home/away_goal_diff_per_match` — normalised goal difference
- `home/away_confederation_strength` — average Elo of the team's confederation
- `home/away_is_host` — whether the team is hosting the tournament

### Best Model Selection

The model with the lowest **log loss** on the test set is saved as
`models/best_model.pkl`. Log loss is preferred over accuracy because it
rewards calibrated probabilities — important for the simulation step.

---

## Results

*Populated after running the training pipeline.*

---

## Explainability

SHAP values are computed for the best model and saved to `reports/`. The
Streamlit dashboard shows a SHAP waterfall plot for any prediction the user
makes.

---

## Simulation

10,000 Monte Carlo simulations of the full 48-team 2026 tournament bracket
using the trained model's predicted win probabilities at each stage.

Output: probability of each team reaching the semi-finals, finals, and winning
the tournament.
