"""
train.py
--------
Reproducible CLI training pipeline for the IBM HR Attrition Risk Predictor.

Trains candidate models with Stratified 5-Fold GridSearchCV (optimizing ROC-AUC),
selects the best pipeline strictly on cross-validation, optimizes the decision
threshold for F2-score via TunedThresholdClassifierCV, evaluates once on the
held-out test set, and saves:
  - final_attrition_pipeline.joblib
  - artifacts/metrics.json

Usage:
    python -m src.train
    python -m src.train --model-path final_attrition_pipeline.joblib --metrics-path artifacts/metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_pipeline, format_evaluation_report  # noqa: E402
from src.features import (  # noqa: E402
    TARGET_COLUMN,
    build_preprocessor,
    engineer_features,
    make_feature_transformer,
)

DEFAULT_DATA_PATH = PROJECT_ROOT / "src" / "data" / "employee_attrition.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "final_attrition_pipeline.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"


def build_model_pipeline(estimator: Any, preprocessor: Any) -> Pipeline:
    """Create an end-to-end Pipeline: feature engineering -> preprocessing -> model."""
    return Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def get_candidate_specs(
    X_train: pd.DataFrame, random_state: int = 42
) -> dict[str, dict[str, Any]]:
    """Define candidate pipelines and hyperparameter grids using training schema only."""
    engineered_sample = engineer_features(X_train)
    preprocessor_lr = build_preprocessor(engineered_sample, scale_numeric=True)
    preprocessor_tree = build_preprocessor(engineered_sample, scale_numeric=False)

    return {
        "Logistic Regression": {
            "pipeline": build_model_pipeline(
                LogisticRegression(max_iter=3000, random_state=random_state),
                preprocessor_lr,
            ),
            "param_grid": {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Random Forest (Logistic Preprocessor)": {
            "pipeline": build_model_pipeline(
                RandomForestClassifier(random_state=random_state),
                preprocessor_lr,
            ),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Random Forest (Tree Preprocessor)": {
            "pipeline": build_model_pipeline(
                RandomForestClassifier(random_state=random_state),
                preprocessor_tree,
            ),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree (Logistic Preprocessor)": {
            "pipeline": build_model_pipeline(
                DecisionTreeClassifier(random_state=random_state),
                preprocessor_lr,
            ),
            "param_grid": {
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 5],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree (Tree Preprocessor)": {
            "pipeline": build_model_pipeline(
                DecisionTreeClassifier(random_state=random_state),
                preprocessor_tree,
            ),
            "param_grid": {
                "model__max_depth": [None, 3, 5, 8, 12],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 5],
                "model__class_weight": [None, "balanced"],
            },
        },
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run full training, CV model selection, threshold tuning, evaluation, and saving."""
    df = pd.read_csv(data_path)
    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError(f"{TARGET_COLUMN} contains values other than 'No' and 'Yes'.")
    X = df.drop(columns=[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidate_specs = get_candidate_specs(X_train, random_state=random_state)

    cv_comparison: list[dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_params: dict[str, Any] = {}
    best_estimator: Pipeline | None = None

    for name, spec in candidate_specs.items():
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv_strategy,
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(X_train, y_train)
        score = float(search.best_score_)
        cv_comparison.append(
            {
                "model": name,
                "cv_roc_auc": round(score, 6),
                "best_params": search.best_params_,
            }
        )
        print(f"[CV] {name}: ROC-AUC = {score:.4f} | params = {search.best_params_}")

        if score > best_score:
            best_score = score
            best_name = name
            best_params = search.best_params_
            best_estimator = search.best_estimator_

    assert best_estimator is not None
    cv_comparison.sort(key=lambda r: r["cv_roc_auc"], reverse=True)

    # Optimize binary decision threshold for F2 (prioritizing recall of leavers)
    f2_scorer = make_scorer(fbeta_score, beta=2, pos_label=1)
    threshold_tuner = TunedThresholdClassifierCV(
        estimator=best_estimator,
        cv=cv_strategy,
        scoring=f2_scorer,
        response_method="predict_proba",
        thresholds=100,
        refit=True,
        n_jobs=n_jobs,
    )
    threshold_tuner.fit(X_train, y_train)

    final_pipeline: Pipeline = threshold_tuner.estimator_
    tuned_threshold = float(threshold_tuner.best_threshold_)
    cv_f2_score = float(threshold_tuner.best_score_)

    print(
        f"\n[Selected] {best_name} | CV ROC-AUC = {best_score:.4f} | "
        f"Tuned Threshold = {tuned_threshold:.4f} (CV F2 = {cv_f2_score:.4f})"
    )

    # Single held-out test evaluation
    eval_tuned = evaluate_pipeline(
        final_pipeline, X_test, y_test, threshold=tuned_threshold
    )
    eval_default = evaluate_pipeline(final_pipeline, X_test, y_test, threshold=0.50)
    print(format_evaluation_report(eval_tuned, model_name=f"{best_name} (Tuned)"))

    # Save artifacts
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)
    print(f"Saved pipeline artifact -> {model_path}")

    metrics_payload: dict[str, Any] = {
        "best_model": best_name,
        "best_params": best_params,
        "cv_roc_auc": round(best_score, 6),
        "cv_f2_score": round(cv_f2_score, 6),
        "tuned_threshold": round(tuned_threshold, 6),
        "medium_risk_threshold": round(tuned_threshold / 2.0, 6),
        "dataset_attrition_rate": round(float(y.mean()), 6),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "cv_comparison": cv_comparison,
        "test_evaluation_tuned": eval_tuned,
        "test_evaluation_default_0_50": eval_default,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics report    -> {metrics_path}")

    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and serialize the IBM HR Attrition prediction pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to raw CSV dataset (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Output path for joblib pipeline (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Output path for evaluation JSON (default: {DEFAULT_METRICS_PATH})",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        data_path=args.data_path,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
