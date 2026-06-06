"""
Model evaluation pipeline for the World Cup predictor.

Design decisions:
- All four metrics are computed and stored together in a ModelMetrics dataclass
  so callers can choose what to display without coupling evaluation to reporting.
- Confusion matrix rows = true label, columns = predicted label (sklearn default).
  Labels are sorted alphabetically: "A" (Away Win), "D" (Draw), "H" (Home Win).
- Weighted F1 is used rather than macro F1 because class imbalance in football
  (home wins are more common than draws) would make macro F1 misleading.
- Plots are saved to reports/ rather than displayed inline so the pipeline can
  run headlessly in a script or CI environment.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless script runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)

# Canonical label order for confusion matrix axes and classification report
OUTCOME_LABELS = ["A", "D", "H"]


# ---------------------------------------------------------------------------
# Metrics container
# ---------------------------------------------------------------------------


@dataclass
class ModelMetrics:
    """All evaluation metrics for a single trained model."""

    model_name: str
    accuracy: float
    f1_weighted: float
    log_loss_score: float
    confusion_matrix: np.ndarray = field(repr=False)
    label_classes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------


def compute_metrics(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    label_classes: list[str],
) -> ModelMetrics:
    """
    Compute all evaluation metrics for one model's predictions.

    Args:
        model_name: Human-readable model identifier.
        y_true: Ground-truth outcome labels.
        y_pred: Predicted class labels (hard predictions).
        y_proba: Predicted class probabilities, shape (n_samples, n_classes).
        label_classes: Class labels in the order used by the classifier's
            predict_proba output. Must match the columns of y_proba.

    Returns:
        Populated ModelMetrics instance.
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    ll = log_loss(y_true, y_proba, labels=label_classes)
    cm = confusion_matrix(y_true, y_pred, labels=label_classes)

    return ModelMetrics(
        model_name=model_name,
        accuracy=acc,
        f1_weighted=f1,
        log_loss_score=ll,
        confusion_matrix=cm,
        label_classes=list(label_classes),
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    metrics: ModelMetrics,
    save_path: Path,
) -> None:
    """
    Save a labelled confusion matrix heatmap to disk.

    Args:
        metrics: ModelMetrics instance containing the confusion matrix and labels.
        save_path: File path for the saved PNG (parent directory must exist).
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=metrics.confusion_matrix,
        display_labels=metrics.label_classes if metrics.label_classes else OUTCOME_LABELS,
    )
    disp.plot(ax=ax, colorbar=True, cmap="Blues")

    ax.set_title(
        f"{metrics.model_name}\n"
        f"Acc={metrics.accuracy:.3f}  F1={metrics.f1_weighted:.3f}  "
        f"LogLoss={metrics.log_loss_score:.3f}",
        fontsize=11,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", save_path)


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def print_results_table(metrics_list: list[ModelMetrics]) -> None:
    """
    Print a side-by-side comparison of all model metrics to stdout.

    Args:
        metrics_list: List of ModelMetrics, one per trained model.
    """
    header = f"{'Model':<22} {'Accuracy':>10} {'F1 (wtd)':>10} {'Log Loss':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for m in sorted(metrics_list, key=lambda x: x.log_loss_score):
        marker = " <- best" if m == min(metrics_list, key=lambda x: x.log_loss_score) else ""
        print(
            f"{m.model_name:<22} {m.accuracy:>10.4f} {m.f1_weighted:>10.4f} "
            f"{m.log_loss_score:>10.4f}{marker}"
        )
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# Evaluation pipeline
# ---------------------------------------------------------------------------


def run_evaluation_pipeline(
    trained_pipelines: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: Optional[dict] = None,
) -> list[ModelMetrics]:
    """
    Evaluate all trained models and save confusion matrix plots.

    For each model in trained_pipelines:
        1. Predict hard labels and probabilities on the test set.
        2. Compute accuracy, weighted F1, log loss, confusion matrix.
        3. Save confusion matrix PNG to reports/.
    Prints a comparison table at the end.

    Args:
        trained_pipelines: Dict of model_name -> fitted sklearn Pipeline (from
            run_training_pipeline).
        X_test: Test feature matrix.
        y_test: Test outcome labels.
        config: Project configuration. Loaded from config.yaml if None.

    Returns:
        List of ModelMetrics, one per model, sorted by log loss ascending.
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).resolve().parents[2]
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: list[ModelMetrics] = []

    for name, pipeline in trained_pipelines.items():
        logger.info("Evaluating %s…", name)

        y_pred: np.ndarray = pipeline.predict(X_test)
        y_proba: np.ndarray = pipeline.predict_proba(X_test)
        label_classes: list[str] = list(pipeline.classes_)

        metrics = compute_metrics(name, y_test, y_pred, y_proba, label_classes)
        all_metrics.append(metrics)

        plot_path = reports_dir / f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        plot_confusion_matrix(metrics, plot_path)

        logger.info(
            "  %s | acc=%.4f  f1=%.4f  log_loss=%.4f",
            name,
            metrics.accuracy,
            metrics.f1_weighted,
            metrics.log_loss_score,
        )

    all_metrics.sort(key=lambda m: m.log_loss_score)

    # Save comparison CSV for the dashboard (before print so crash in print doesn't lose it)
    comparison_path = reports_dir / "model_comparison.csv"
    pd.DataFrame(
        [
            {
                "model": m.model_name,
                "accuracy": m.accuracy,
                "f1_weighted": m.f1_weighted,
                "log_loss": m.log_loss_score,
            }
            for m in all_metrics
        ]
    ).to_csv(comparison_path, index=False, float_format="%.4f")
    logger.info("Model comparison saved to %s", comparison_path)

    print_results_table(all_metrics)
    return all_metrics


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

    metrics = run_evaluation_pipeline(
        train_results["trained_pipelines"],
        train_results["X_test"],
        train_results["y_test"],
    )
    best = metrics[0]
    print(f"Best model: {best.model_name}  (log loss {best.log_loss_score:.4f})")
