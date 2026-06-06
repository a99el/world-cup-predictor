# CLAUDE.md

## Project Overview

This project is an end-to-end Machine Learning Engineering portfolio project that predicts FIFA World Cup 2026 match outcomes and tournament progression.

The goal is to demonstrate production-grade ML engineering skills, including:

* Data collection and processing
* Feature engineering
* Machine learning modeling
* Model evaluation and explainability
* Interactive dashboard

The project prioritizes code quality, reproducibility, and maintainability.

---

## Tech Stack

### Core

* Python 3.12
* Pandas
* NumPy
* Scikit-Learn
* XGBoost

### Visualization / Dashboard

* Matplotlib
* Plotly
* Streamlit

### Explainability

* SHAP

### Testing

* Pytest

---

## Project Structure

```
world-cup-predictor/
├── app.py                        # Streamlit dashboard
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   └── processed/
├── models/                       # Saved model artefacts (.pkl)
├── notebooks/
│   └── 01_eda.ipynb
├── reports/                      # SHAP plots, confusion matrices
├── src/
│   ├── data/
│   │   ├── ingestion.py
│   │   └── preprocessing.py
│   ├── features/
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   └── simulation/
│       └── world_cup_simulator.py
├── tests/
├── requirements.txt
└── pyproject.toml
```

---

## Development Principles

### Rule 1

Always write modular code.

Do not place business logic inside notebooks.

Notebooks are for exploration only.

Production code belongs in src/.

### Rule 2

All functions must include:

* type hints
* docstrings

Example:

```python
def calculate_win_rate(matches: pd.DataFrame) -> float:
    """
    Calculate team win rate.
    """
    ...
```

### Rule 3

Avoid duplicated logic.

Refactor repeated code into reusable functions.

### Rule 4

Use configuration files instead of hardcoded values whenever possible.

---

## Machine Learning Requirements

### Prediction Task

Multiclass classification:

* Home Win (`H`)
* Draw (`D`)
* Away Win (`A`)

### Models

* Logistic Regression (baseline)
* Random Forest
* XGBoost

### Train / Test Split

**Temporal split only** — train on older matches, test on newer ones.
Never use random splits for time-ordered match data.

Default cutoff: `temporal_split_year: 2018`

### Evaluation Metrics

* Accuracy
* Weighted F1 Score
* Log Loss (primary metric for best-model selection)
* Confusion Matrix (saved to `reports/`)

### Best Model

The model with the lowest log loss on the test set is saved to
`models/best_model.pkl` using `joblib`.

### Explainability

Use SHAP to explain feature contributions. Plots saved to `reports/`.

---

## Feature Engineering

Features used for training (all derived from point-in-time Elo snapshots):

**Numeric:**
* `elo_diff` — home rating minus away rating
* `home_rating`, `away_rating` — absolute Elo ratings
* `home_rank`, `away_rank` — Elo rank at snapshot
* `home_win_rate`, `away_win_rate` — cumulative wins / matches
* `home_goal_diff_per_match`, `away_goal_diff_per_match` — normalised goal diff
* `home_confederation_strength`, `away_confederation_strength` — avg Elo of confederation
* `home_is_host`, `away_is_host` — tournament host flag

**Categorical:**
* `home_confederation`, `away_confederation`

Raw count columns (`wins`, `losses`, `goals_for`, etc.) are excluded from the
feature matrix because the normalised derived features above already encode the
same signal without scale dependency.

---

## Simulation

Implement Monte Carlo simulation.

Run 10,000 tournament simulations.

Output:

* Champion probability
* Finalist probability
* Semi-final probability

Store results in structured DataFrames.

---

## Dashboard (app.py)

Streamlit application with three views:

1. **Match Prediction** — pick two teams, see H/D/A probabilities
2. **Tournament Simulation** — champion / finalist / semi-finalist probabilities
3. **SHAP Explanation** — feature importance for the current prediction

---

## Testing

Maintain existing unit tests. Do not add new tests unless explicitly requested.

---

## Documentation

When generating code:

1. Explain design decisions.
2. Explain feature choices.
3. Explain model selection.
4. Explain trade-offs.

Assume the project will be reviewed by ML Engineers during interviews.

---

## Code Quality

Prefer:

* Readability over cleverness
* Explicit code over implicit code
* Maintainable solutions over short solutions

Generate production-quality code suitable for GitHub portfolio projects.
