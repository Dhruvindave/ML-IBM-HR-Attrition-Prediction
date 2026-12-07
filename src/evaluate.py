"""
evaluate.py
-----------
Model evaluation utilities and CLI evaluator for the IBM HR Attrition pipeline.

Run directly or as a module:
    python -m src.evaluate
    python -m src.evaluate --model-path final_attrition_pipeline.joblib --threshold 0.1714
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import TARGET_COLUMN  # noqa: E402

DEFAULT_DATA_PATH = PROJECT_ROOT / "src" / "data" / "employee_attrition.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "final_attrition_pipeline.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute binary classification metrics from predictions and positive probabilities."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def evaluate_models(
    y_true: pd.Series | np.ndarray,
    predictions: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Compute summary classification metrics across multiple models, sorted by ROC-AUC."""
    rows = {
        name: compute_classification_metrics(
            y_true=y_true,
            y_pred=preds["y_pred"],
            y_prob=preds["y_prob"],
        )
        for name, preds in predictions.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values(
        by="roc_auc", ascending=False
    )


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a fitted sklearn Pipeline at the specified probability threshold."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = compute_classification_metrics(y_test, y_pred, y_prob)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Attrition", "Attrition"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "metrics": metrics,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report,
    }


def format_evaluation_report(
    eval_result: dict[str, Any], model_name: str = "Final Attrition Pipeline"
) -> str:
    """Format an evaluation dictionary into a readable multi-line report."""
    metrics = eval_result["metrics"]
    cm = eval_result["confusion_matrix"]
    lines = [
        "=" * 64,
        f"  {model_name} (threshold={eval_result['threshold']:.4f})",
        "=" * 64,
        f"  Accuracy   : {metrics['accuracy']:.4f}",
        f"  Precision  : {metrics['precision']:.4f}",
        f"  Recall     : {metrics['recall']:.4f}",
        f"  F1-score   : {metrics['f1']:.4f}",
        f"  F2-score   : {metrics['f2']:.4f}",
        f"  ROC-AUC    : {metrics['roc_auc']:.4f}",
        f"  PR-AUC     : {metrics['pr_auc']:.4f}",
        f"  Log Loss   : {metrics['log_loss']:.4f}",
        f"  Brier      : {metrics['brier_score']:.4f}",
        "",
        "  Confusion Matrix [Actual x Predicted]:",
        f"    No Attrition -> TN={cm['tn']}, FP={cm['fp']}",
        f"    Attrition    -> FN={cm['fn']}, TP={cm['tp']}",
        "=" * 64,
    ]
    return "\n".join(lines)


def resolve_threshold(
    cli_threshold: float | None, metrics_path: Path | None
) -> float:
    """Determine evaluation threshold from CLI flag, saved metrics.json, or 0.5."""
    if cli_threshold is not None:
        return cli_threshold
    if metrics_path and metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if "tuned_threshold" in data:
            return float(data["tuned_threshold"])
    return 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained IBM HR Attrition pipeline on the held-out test split."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to serialized joblib pipeline (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to IBM HR CSV dataset (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Optional training metrics JSON used to read tuned_threshold (default: {DEFAULT_METRICS_PATH})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override classification probability threshold (defaults to tuned_threshold in metrics.json or 0.5).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Held-out test fraction matching training split (default: 0.20)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed matching training split (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at {args.model_path}. Run `python -m src.train` first."
        )

    df = pd.read_csv(args.data_path)
    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains values other than 'No' and 'Yes'.")
    X = df.drop(columns=[TARGET_COLUMN])

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    pipeline = joblib.load(args.model_path)
    threshold = resolve_threshold(args.threshold, args.metrics_path)
    eval_result = evaluate_pipeline(pipeline, X_test, y_test, threshold=threshold)
    print(format_evaluation_report(eval_result))


if __name__ == "__main__":
    main()
