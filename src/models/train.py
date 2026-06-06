"""
Model training pipeline for the World Cup predictor.

Design decisions:
- Temporal split instead of random split: matches are time-ordered. Using a
  random split would allow the model to "see" future matches during training,
  producing optimistic evaluation metrics that don't reflect real deployment
  performance.
- sklearn Pipeline per model: the preprocessor (imputer + scaler + encoder) is
  bundled with the classifier so the same object handles both training and
  inference. This prevents train/test leakage from fitting the scaler on
  test data.
- Log loss as the primary selection criterion: downstream simulation uses
  predicted probabilities, so a well-calibrated model is more valuable than
  one that merely maximises accuracy.
- Raw count columns (wins, losses, goals_for, etc.) are excluded from the
  feature matrix. The derived features (win_rate, goal_diff_per_match) encode
  the same information in a scale-independent form and reduce multicollinearity.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler  # LabelEncoder used in XGBStringClassifier
from xgboost import XGBClassifier

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# XGBoost label-encoding wrapper
# ---------------------------------------------------------------------------


class XGBStringClassifier(XGBClassifier):
    """
    XGBClassifier subclass that accepts string target labels.

    XGBoost 2.x requires integer labels [0, n_classes-1] for multi:softprob
    and validates unique(y) against self.classes_ during fit(). This wrapper:
      1. Encodes string y to integers before calling super().fit().
      2. Defers the classes_ override until after super().fit() completes
         (using a _classes_ready flag), so XGBoost's internal validation sees
         integer classes while the fitted object exposes string classes.
      3. Decodes integer predictions back to strings in predict().

    predict_proba() column order matches alphabetically sorted classes_ (the
    same ordering LabelEncoder applies), consistent with all other classifiers.
    """

    def fit(self, X, y, **kwargs):  # type: ignore[override]
        self._label_encoder = LabelEncoder()
        y_enc = self._label_encoder.fit_transform(y)
        self._classes_ready = False          # let parent see integer classes
        super().fit(X, y_enc, **kwargs)
        self._classes_ready = True           # switch to string classes post-fit
        return self

    def predict(self, X, **kwargs):  # type: ignore[override]
        y_enc = super().predict(X, **kwargs)
        return self._label_encoder.inverse_transform(y_enc.astype(int))

    @property  # type: ignore[override]
    def classes_(self) -> np.ndarray:
        if getattr(self, "_classes_ready", False):
            return self._label_encoder.classes_
        return super().classes_


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------


def temporal_train_test_split(
    df: pd.DataFrame,
    cutoff_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the match DataFrame into training and test sets by year.

    All matches strictly before cutoff_year go to train; matches from
    cutoff_year onwards go to test. This mirrors real deployment: the model
    is trained on historical data and evaluated on genuinely unseen future matches.

    Args:
        df: Featured match DataFrame with a 'date' column (datetime).
        cutoff_year: First year to include in the test set (inclusive).

    Returns:
        Tuple of (train_df, test_df).
    """
    train = df[df["date"].dt.year < cutoff_year].copy()
    test = df[df["date"].dt.year >= cutoff_year].copy()
    logger.info(
        "Temporal split at %d: train=%d rows (%d-%d), test=%d rows (%d-%d)",
        cutoff_year,
        len(train),
        train["date"].dt.year.min(),
        train["date"].dt.year.max(),
        len(test),
        test["date"].dt.year.min(),
        test["date"].dt.year.max(),
    )
    return train, test


# ---------------------------------------------------------------------------
# Feature matrix assembly
# ---------------------------------------------------------------------------


def build_feature_matrix(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract the feature matrix X and target vector y from the match DataFrame.

    Drops any rows where the target column is NaN (future/unplayed matches).

    Args:
        df: Match DataFrame with all engineered features present.
        numeric_features: List of numeric column names.
        categorical_features: List of categorical column names.
        target_column: Name of the outcome column ("outcome").

    Returns:
        Tuple of (X DataFrame, y Series).

    Raises:
        KeyError: If any required column is missing.
    """
    all_features = numeric_features + categorical_features
    missing = [c for c in all_features + [target_column] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in DataFrame: {missing}")

    df = df.dropna(subset=[target_column])
    X = df[all_features].copy()
    y = df[target_column].copy()
    return X, y


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Build the sklearn ColumnTransformer that handles missing values and scaling.

    Numeric pipeline:
        SimpleImputer(median) → StandardScaler

    StandardScaler is applied to all models, not just Logistic Regression.
    It is a no-op for tree-based models in terms of prediction quality, but
    it keeps the Pipeline interface uniform and makes feature importances
    directly comparable across models.

    Categorical pipeline:
        SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')

    handle_unknown='ignore' ensures that teams/confederations not seen during
    training (e.g. newly promoted nations) produce a zero vector rather than
    raising an error at inference time.

    Args:
        numeric_features: List of numeric feature column names.
        categorical_features: List of categorical feature column names.

    Returns:
        Fitted-ready ColumnTransformer.
    """
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------


def build_models(config: dict) -> dict[str, object]:
    """
    Instantiate the three classifiers from config hyperparameters.

    Returns a dict keyed by a display name so results can be labelled clearly.

    Args:
        config: Project configuration dict (must contain a 'model' key).

    Returns:
        Dict mapping model name -> unfitted sklearn-compatible estimator.
    """
    cfg = config["model"]
    rs = cfg["random_state"]

    lr_cfg = cfg["logistic_regression"]
    rf_cfg = cfg["random_forest"]
    xgb_cfg = cfg["xgboost"]

    return {
        # multi_class parameter removed in sklearn 1.7+; lbfgs handles
        # multinomial automatically for multi-class problems.
        "LogisticRegression": LogisticRegression(
            C=lr_cfg["C"],
            max_iter=lr_cfg["max_iter"],
            solver=lr_cfg["solver"],
            random_state=rs,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
            random_state=rs,
            n_jobs=-1,
        ),
        "XGBoost": XGBStringClassifier(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=rs,
            n_jobs=-1,
            verbosity=0,
        ),
    }


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------


def run_training_pipeline(
    df: pd.DataFrame,
    config: Optional[dict] = None,
    save_model: bool = True,
) -> dict:
    """
    Execute the full training pipeline: split, build, fit, select, save.

    Steps:
        1. Temporal train/test split.
        2. Build feature matrices for both splits.
        3. Fit a Pipeline(preprocessor + classifier) for each of the three models.
        4. Evaluate each on the test set via log loss (see evaluate.py for full
           metrics — this function only computes log loss for model selection).
        5. Select the model with the lowest log loss as the best model.
        6. Save the best fitted Pipeline to models/best_model.pkl.

    Args:
        df: Featured match DataFrame (output of run_feature_pipeline).
            Must contain all feature columns and the 'date' and 'outcome' columns.
        config: Project configuration. Loaded from config.yaml if None.
        save_model: Whether to persist the best model to disk.

    Returns:
        Dict with keys:
            - "trained_pipelines": dict[model_name -> fitted Pipeline]
            - "X_train", "y_train", "X_test", "y_test"
            - "best_model_name": str
            - "best_pipeline": fitted Pipeline
            - "label_classes": np.ndarray of class labels in classifier order
    """
    if config is None:
        config = load_config()

    feat_cfg = config["features"]
    numeric_features: list[str] = feat_cfg["numeric"]
    categorical_features: list[str] = feat_cfg["categorical"]
    target_column: str = feat_cfg["target"]
    cutoff_year: int = config["model"]["temporal_split_year"]

    # 1. Split
    train_df, test_df = temporal_train_test_split(df, cutoff_year)

    # 2. Feature matrices
    X_train, y_train = build_feature_matrix(
        train_df, numeric_features, categorical_features, target_column
    )
    X_test, y_test = build_feature_matrix(
        test_df, numeric_features, categorical_features, target_column
    )
    logger.info("Training set: %d rows | Test set: %d rows", len(X_train), len(X_test))

    # 3. Build preprocessor (shared across all models)
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = build_models(config)

    trained_pipelines: dict[str, Pipeline] = {}
    log_losses: dict[str, float] = {}

    from sklearn.metrics import log_loss

    for name, clf in models.items():
        logger.info("Training %s…", name)
        pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

        y_proba = pipeline.predict_proba(X_test)
        ll = log_loss(y_test, y_proba, labels=list(pipeline.classes_))
        log_losses[name] = ll
        logger.info("  %s log loss on test set: %.4f", name, ll)

    # 4. Select best model
    best_name = min(log_losses, key=log_losses.__getitem__)
    best_pipeline = trained_pipelines[best_name]
    logger.info(
        "Best model: %s (log loss=%.4f)", best_name, log_losses[best_name]
    )

    # 5. Save
    if save_model:
        project_root = Path(__file__).resolve().parents[2]
        model_path = project_root / "models" / "best_model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(best_pipeline, f)
        logger.info("Saved best model to %s", model_path)

    # Extract label order from the best pipeline for downstream use
    label_classes: np.ndarray = best_pipeline.classes_

    return {
        "trained_pipelines": trained_pipelines,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "log_losses": log_losses,
        "best_model_name": best_name,
        "best_pipeline": best_pipeline,
        "label_classes": label_classes,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    from src.data.ingestion import run_ingestion_pipeline
    from src.data.preprocessing import run_preprocessing_pipeline
    from src.features.feature_engineering import run_feature_pipeline

    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

    raw = run_ingestion_pipeline()
    processed = run_preprocessing_pipeline(raw, save=False)
    featured = run_feature_pipeline(processed, raw["elo_ratings"])

    results = run_training_pipeline(featured)
    print(f"\nBest model: {results['best_model_name']}")
    print("Log losses:", {k: f"{v:.4f}" for k, v in results["log_losses"].items()})
