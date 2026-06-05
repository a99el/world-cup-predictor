# CLAUDE.md

## Project Overview

This project is an end-to-end Machine Learning Engineering portfolio project that predicts FIFA World Cup 2026 match outcomes and tournament progression.

The goal is to demonstrate production-grade ML engineering skills, including:

* Data collection and processing
* Feature engineering
* Machine learning modeling
* Model evaluation
* Explainability
* API deployment
* MLOps best practices

The project should prioritize code quality, reproducibility, and maintainability.

---

## Tech Stack

### Core

* Python 3.12
* Pandas
* NumPy
* Scikit-Learn
* XGBoost

### Visualization

* Matplotlib
* Plotly

### Explainability

* SHAP

### API

* FastAPI
* Uvicorn

### Experiment Tracking

* MLflow

### Deployment

* Docker

### Testing

* Pytest

---

## Project Structure

world-cup-predictor/

data/
raw/
processed/

notebooks/
01_eda.ipynb

src/

data/
ingestion.py
preprocessing.py

features/
feature_engineering.py

models/
train.py
evaluate.py
predict.py

simulation/
world_cup_simulator.py

api/
main.py

utils/

tests/

models/

reports/

README.md
requirements.txt
Dockerfile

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

def calculate_win_rate(matches: pd.DataFrame) -> float:
"""
Calculate team win rate.
"""
...

### Rule 3

Avoid duplicated logic.

Refactor repeated code into reusable functions.

### Rule 4

Use configuration files instead of hardcoded values whenever possible.

---

## Machine Learning Requirements

### Prediction Task

Multiclass classification:

* Home Win
* Draw
* Away Win

### Baseline Model

Logistic Regression

### Advanced Models

* Random Forest
* XGBoost

### Evaluation Metrics

* Accuracy
* F1 Score
* Log Loss
* Confusion Matrix

### Explainability

Use SHAP to explain:

* Team ranking impact
* Recent form impact
* Historical performance impact

---

## Feature Engineering

Potential features include:

* FIFA ranking difference
* Elo rating difference
* Win rate in last 5 matches
* Win rate in last 10 matches
* Goals scored average
* Goals conceded average
* Head-to-head statistics
* Home advantage
* Tournament stage

Claude should suggest additional useful features when appropriate.

---

## Simulation

Implement Monte Carlo simulation.

Run at least 10,000 tournament simulations.

Output:

* Champion probability
* Finalist probability
* Semi-final probability

Store results in structured DataFrames.

---

## API Requirements

Create FastAPI endpoints:

GET /health

POST /predict

POST /simulate

Responses should be typed using Pydantic models.

---

## Testing Requirements

Create unit tests for:

* Feature engineering
* Data preprocessing
* Prediction pipeline
* Tournament simulation

Target:

* 80%+ test coverage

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

