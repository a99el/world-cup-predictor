"""
SHAP explainability pipeline for the World Cup predictor.

Design decisions:
- TreeExplainer for XGBoost and RandomForest: uses the exact Tree SHAP
  algorithm (polynomial-time exact Shapley values). No approximation needed
  and it is typically 10-100× faster than KernelSHAP on the same data.
- LinearExplainer for LogisticRegression: uses the closed-form linear SHAP
  formula. Again exact and fast; the background masker captures the marginal
  feature distribution used as the SHAP baseline.
- Feature names are recovered from the fitted ColumnTransformer via
  get_feature_names_out() and passed as a DataFrame to the explainer so that
  all plots are labelled without extra manual work.
- Summary and bar plots show SHAP values for the Home Win class ("H") because
  that is the outcome most users care about and it produces the clearest plot.
  The class index is resolved dynamically from pipeline.classes_ so the code
  is not coupled to a fixed label ordering.
- The waterfall plot targets the test-set sample where the model is most
  confident about its prediction. This produces a plot with well-separated
  SHAP bars and is more informative than a random row.
- max_shap_samples (default 1000) caps how many rows are passed through SHAP.
  Tree SHAP on 1 000 rows with ~20 features takes < 1 s; this keeps the CLI
  snappy while still producing representative summary plots.
- The fitted explainer is saved to models/shap_explainer.pkl so the Streamlit
  app can load it at startup without re-running TreeExplainer every session.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for headless scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)

# Outcome label for the primary SHAP summary / bar plots
_HOME_WIN_LABEL = "H"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_best_model(model_path: Optional[Path] = None) -> Pipeline:
    """
    Load the best trained model Pipeline from disk.

    Args:
        model_path: Path to the pkl file. Defaults to models/best_model.pkl
            relative to the project root.

    Returns:
        Fitted sklearn Pipeline containing the preprocessor and classifier.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if model_path is None:
        project_root = Path(__file__).resolve().parents[2]
        model_path = project_root / "models" / "best_model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Run src/models/train.py first to generate best_model.pkl."
        )

    with open(model_path, "rb") as f:
        pipeline: Pipeline = pickle.load(f)

    classifier = pipeline.named_steps["classifier"]
    logger.info(
        "Loaded model: %s from %s",
        type(classifier).__name__,
        model_path,
    )
    return pipeline


# ---------------------------------------------------------------------------
# Feature name extraction
# ---------------------------------------------------------------------------


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """
    Extract human-readable feature names from the fitted ColumnTransformer.

    The raw names returned by get_feature_names_out() include sklearn's
    internal prefixes (e.g. 'num__elo_diff', 'cat__home_confederation_UEFA').
    This function strips those prefixes to produce clean display names.

    Args:
        pipeline: Fitted sklearn Pipeline with a 'preprocessor' step.

    Returns:
        List of clean feature name strings matching the transformed column order.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    raw_names: list[str] = list(preprocessor.get_feature_names_out())
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    return clean_names


# ---------------------------------------------------------------------------
# Explainer construction
# ---------------------------------------------------------------------------


def build_explainer(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    n_background: int = 200,
) -> shap.Explainer:
    """
    Build the appropriate SHAP explainer for the classifier inside the pipeline.

    Dispatcher:
        XGBClassifier / RandomForestClassifier → shap.TreeExplainer (exact)
        LogisticRegression                     → shap.LinearExplainer (exact)
        Any other type                         → shap.Explainer (auto-detect)

    The background dataset is only used by LinearExplainer and the fallback
    auto-detect path; TreeExplainer is model-based and does not require it.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_background: Background DataFrame (in the ORIGINAL feature space —
            preprocessing is applied internally).
        n_background: Number of background rows to subsample for non-tree
            explainers. Ignored for TreeExplainer.

    Returns:
        Fitted SHAP explainer ready to call on preprocessed data.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_bg_transformed: np.ndarray = preprocessor.transform(X_background)
    n_bg = min(n_background, len(X_bg_transformed))

    if isinstance(classifier, (XGBClassifier, RandomForestClassifier)):
        # TreeExplainer uses the model's internal structure — no background needed.
        explainer = shap.TreeExplainer(classifier)
        logger.info("Using TreeExplainer for %s", type(classifier).__name__)
    elif isinstance(classifier, LogisticRegression):
        masker = shap.maskers.Independent(X_bg_transformed, max_samples=n_bg)
        explainer = shap.LinearExplainer(classifier, masker)
        logger.info("Using LinearExplainer for LogisticRegression (background=%d rows)", n_bg)
    else:
        masker = shap.maskers.Independent(X_bg_transformed, max_samples=n_bg)
        explainer = shap.Explainer(classifier, masker)
        logger.info(
            "Using auto-detected Explainer for %s", type(classifier).__name__
        )

    return explainer


# ---------------------------------------------------------------------------
# SHAP value computation
# ---------------------------------------------------------------------------


def compute_shap_values(
    explainer: shap.Explainer,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    feature_names: list[str],
    max_shap_samples: int = 1000,
) -> shap.Explanation:
    """
    Transform X_test and compute SHAP values on the classifier's input space.

    A DataFrame with cleaned feature names is passed to the explainer so that
    all SHAP plots are labelled without any extra configuration.

    Args:
        explainer: Fitted SHAP explainer (from build_explainer).
        pipeline: Fitted sklearn Pipeline (used to extract the preprocessor).
        X_test: Original feature DataFrame (not yet preprocessed).
        feature_names: Clean feature names matching the transformed columns.
        max_shap_samples: Maximum rows to compute SHAP on. Rows beyond this
            are silently dropped. Keeps runtime bounded for large test sets.

    Returns:
        shap.Explanation with .values shape (n_samples, n_features, n_classes)
        for multi-class problems.
    """
    preprocessor = pipeline.named_steps["preprocessor"]

    n_samples = min(max_shap_samples, len(X_test))
    X_subset = X_test.iloc[:n_samples].copy()

    X_transformed: np.ndarray = preprocessor.transform(X_subset)
    # Wrap in a named DataFrame so plots are auto-labelled by SHAP
    X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)

    logger.info("Computing SHAP values on %d samples…", n_samples)
    shap_values: shap.Explanation = explainer(X_transformed_df)
    logger.info(
        "SHAP values computed. Shape: %s", shap_values.values.shape
    )
    return shap_values


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _class_explanation(
    shap_values: shap.Explanation, class_idx: int
) -> shap.Explanation:
    """Slice a multi-class Explanation to a single class (n_samples, n_features)."""
    return shap_values[:, :, class_idx]


def _save_current_figure(save_path: Path, dpi: int = 150) -> None:
    """Save the current matplotlib figure and close it."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    logger.info("Saved plot to %s", save_path)


def plot_summary(
    shap_values: shap.Explanation,
    class_idx: int,
    class_label: str,
    save_path: Path,
) -> None:
    """
    Save a beeswarm summary plot to disk.

    Each dot is one test-set sample. Colour encodes the feature value (red=high,
    blue=low). Position on the x-axis shows SHAP contribution to the predicted
    probability of class_label.

    Args:
        shap_values: Multi-class Explanation (n_samples, n_features, n_classes).
        class_idx: Index of the class to visualise.
        class_label: Human-readable class name for the plot title.
        save_path: Output file path.
    """
    class_shap = _class_explanation(shap_values, class_idx)
    shap.plots.beeswarm(class_shap, show=False)
    plt.title(f"SHAP Summary — outcome: {class_label}", fontsize=12, pad=10)
    _save_current_figure(save_path)


def plot_bar(
    shap_values: shap.Explanation,
    class_idx: int,
    class_label: str,
    save_path: Path,
) -> None:
    """
    Save a bar chart of mean absolute SHAP values to disk.

    Shows the average magnitude of each feature's contribution across all
    test-set samples, providing a clean global feature importance ranking.

    Args:
        shap_values: Multi-class Explanation (n_samples, n_features, n_classes).
        class_idx: Index of the class to visualise.
        class_label: Human-readable class name for the plot title.
        save_path: Output file path.
    """
    class_shap = _class_explanation(shap_values, class_idx)
    shap.plots.bar(class_shap, show=False)
    plt.title(f"Mean |SHAP| — outcome: {class_label}", fontsize=12, pad=10)
    _save_current_figure(save_path)


def plot_waterfall(
    shap_values: shap.Explanation,
    sample_idx: int,
    class_idx: int,
    class_label: str,
    save_path: Path,
) -> None:
    """
    Save a waterfall plot for a single prediction to disk.

    Shows how each feature pushes the log-odds for class_label above or below
    the model's baseline (average predicted probability across training data).
    Red bars push toward class_label; blue bars push away.

    Args:
        shap_values: Multi-class Explanation (n_samples, n_features, n_classes).
        sample_idx: Index of the test-set row to explain.
        class_idx: Index of the class to visualise.
        class_label: Human-readable class name for the plot title.
        save_path: Output file path.
    """
    # Slice to single sample, single class: shape (n_features,)
    single_shap = shap_values[sample_idx, :, class_idx]
    shap.plots.waterfall(single_shap, show=False)
    plt.title(
        f"SHAP Waterfall — sample {sample_idx}, outcome: {class_label}",
        fontsize=11,
        pad=10,
    )
    _save_current_figure(save_path)


# ---------------------------------------------------------------------------
# Explainability pipeline
# ---------------------------------------------------------------------------


def run_explain_pipeline(
    X_test: pd.DataFrame,
    pipeline: Optional[Pipeline] = None,
    model_path: Optional[Path] = None,
    config: Optional[dict] = None,
    max_shap_samples: int = 1000,
    n_background: int = 200,
) -> dict:
    """
    Run the full SHAP explainability pipeline and save all artefacts.

    Steps:
        1. Load the best model from models/best_model.pkl (or provided pipeline).
        2. Recover clean feature names from the fitted preprocessor.
        3. Build the appropriate SHAP explainer (Tree / Linear / auto).
        4. Compute SHAP values on min(max_shap_samples, len(X_test)) rows.
        5. Save three plots to reports/:
               shap_summary.png   — beeswarm of Home Win SHAP values
               shap_bar.png       — mean |SHAP| bar chart for Home Win
               shap_waterfall.png — single-sample waterfall (most-confident row)
        6. Save the explainer to models/shap_explainer.pkl.

    Args:
        X_test: Test feature DataFrame (original feature space, not preprocessed).
        pipeline: Pre-loaded Pipeline. If None, loaded from model_path or the
            default models/best_model.pkl path.
        model_path: Explicit path to the model pkl. Ignored if pipeline is given.
        config: Project configuration. Loaded from config.yaml if None.
        max_shap_samples: Maximum rows to run SHAP on.
        n_background: Background sample size for non-tree explainers.

    Returns:
        Dict with keys:
            - "shap_values": shap.Explanation object
            - "feature_names": list of clean feature names
            - "class_names": list of class labels in classifier order
            - "plots": dict[plot_name -> Path] for each saved PNG
            - "explainer_path": Path to the saved explainer pkl
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parents[2]
    reports_dir = project_root / "reports"
    models_dir = project_root / "models"

    # 1. Load model
    if pipeline is None:
        pipeline = load_best_model(model_path)

    classifier = pipeline.named_steps["classifier"]
    class_names: list[str] = list(pipeline.classes_)
    model_name = type(classifier).__name__

    # Resolve which class index to use for summary / bar plots
    if _HOME_WIN_LABEL in class_names:
        primary_class_idx = class_names.index(_HOME_WIN_LABEL)
        primary_class_label = _HOME_WIN_LABEL
    else:
        primary_class_idx = 0
        primary_class_label = class_names[0]

    # 2. Feature names
    feature_names = get_feature_names(pipeline)

    # 3. Build explainer
    explainer = build_explainer(pipeline, X_test, n_background=n_background)

    # 4. Compute SHAP values
    shap_values = compute_shap_values(
        explainer, pipeline, X_test, feature_names, max_shap_samples
    )

    # 5. Choose the most-confident test sample for the waterfall plot.
    # We use the first max_shap_samples rows (same subset passed to SHAP),
    # find the row where max predicted probability is highest.
    n_samples_used = min(max_shap_samples, len(X_test))
    y_proba = pipeline.predict_proba(X_test.iloc[:n_samples_used])
    waterfall_sample_idx = int(np.argmax(y_proba.max(axis=1)))
    waterfall_class_idx = int(np.argmax(y_proba[waterfall_sample_idx]))
    waterfall_class_label = class_names[waterfall_class_idx]
    logger.info(
        "Waterfall sample: index=%d, predicted class=%s (prob=%.3f)",
        waterfall_sample_idx,
        waterfall_class_label,
        y_proba[waterfall_sample_idx, waterfall_class_idx],
    )

    # 6. Save plots
    plots: dict[str, Path] = {}

    summary_path = reports_dir / "shap_summary.png"
    plot_summary(shap_values, primary_class_idx, primary_class_label, summary_path)
    plots["summary"] = summary_path

    bar_path = reports_dir / "shap_bar.png"
    plot_bar(shap_values, primary_class_idx, primary_class_label, bar_path)
    plots["bar"] = bar_path

    waterfall_path = reports_dir / "shap_waterfall.png"
    plot_waterfall(
        shap_values,
        waterfall_sample_idx,
        waterfall_class_idx,
        waterfall_class_label,
        waterfall_path,
    )
    plots["waterfall"] = waterfall_path

    # 7. Save explainer
    models_dir.mkdir(parents=True, exist_ok=True)
    explainer_path = models_dir / "shap_explainer.pkl"
    with open(explainer_path, "wb") as f:
        pickle.dump(explainer, f)
    logger.info("Saved SHAP explainer to %s", explainer_path)

    logger.info(
        "Explainability pipeline complete. Model: %s, class names: %s",
        model_name,
        class_names,
    )

    return {
        "shap_values": shap_values,
        "feature_names": feature_names,
        "class_names": class_names,
        "plots": plots,
        "explainer_path": explainer_path,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    from src.data.ingestion import run_ingestion_pipeline
    from src.data.preprocessing import run_preprocessing_pipeline
    from src.features.feature_engineering import run_feature_pipeline
    from src.models.train import run_training_pipeline

    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

    raw = run_ingestion_pipeline()
    processed = run_preprocessing_pipeline(raw, save=False)
    featured = run_feature_pipeline(processed, raw["elo_ratings"])
    train_results = run_training_pipeline(featured, save_model=True)

    results = run_explain_pipeline(
        X_test=train_results["X_test"],
        pipeline=train_results["best_pipeline"],
    )

    print(f"\nModel explained: {results['class_names']}")
    print(f"Feature count:   {len(results['feature_names'])}")
    print("Saved plots:")
    for name, path in results["plots"].items():
        print(f"  {name}: {path}")
    print(f"Explainer:       {results['explainer_path']}")
