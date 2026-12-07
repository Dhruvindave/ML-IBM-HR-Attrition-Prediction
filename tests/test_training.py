"""Tests for training pipeline construction, orchestration, and artifact generation in src/train.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

import src.train as train_module
from src.features import TARGET_COLUMN, build_preprocessor, engineer_features
from src.train import build_model_pipeline, get_candidate_specs, train_and_evaluate


class _FastDeterministicGridSearchCV:
    """Lightweight replacement for GridSearchCV to avoid expensive CV grid sweeps in unit tests."""

    def __init__(
        self,
        estimator: Pipeline,
        param_grid: dict[str, list[Any]],
        scoring: str | None = None,
        cv: Any = None,
        n_jobs: int | None = None,
        refit: bool = True,
    ) -> None:
        self.estimator = estimator
        self.param_grid = param_grid
        self.scoring = scoring
        self.cv = cv
        self.n_jobs = n_jobs
        self.refit = refit
        self.best_score_: float = 0.0
        self.best_params_: dict[str, Any] = {}
        self.best_estimator_: Pipeline | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_FastDeterministicGridSearchCV":
        first_params = {k: v[0] for k, v in self.param_grid.items()}
        # Keep RF lightweight if selected during synthetic test runs
        if "model__n_estimators" in first_params:
            first_params["model__n_estimators"] = 10

        candidate = clone(self.estimator).set_params(**first_params)
        candidate.fit(X, y)
        probs = candidate.predict_proba(X)[:, 1]
        self.best_score_ = float(roc_auc_score(y, probs))
        self.best_params_ = first_params
        self.best_estimator_ = candidate
        return self


def test_build_model_pipeline_structure_and_fit(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """build_model_pipeline() wires feature_engineering -> preprocessor -> model and fits cleanly."""
    X = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    y = synthetic_training_df[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    preprocessor = build_preprocessor(engineer_features(X), scale_numeric=True)
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=500, random_state=42),
        preprocessor,
    )

    assert list(pipeline.named_steps.keys()) == [
        "feature_engineering",
        "preprocessor",
        "model",
    ]
    pipeline.fit(X, y)
    probs = pipeline.predict_proba(X)
    assert probs.shape == (len(X), 2)


def test_get_candidate_specs_defines_expected_candidates(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """get_candidate_specs() returns all 5 candidate pipeline specifications."""
    X = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    specs = get_candidate_specs(X, random_state=42)

    expected_names = {
        "Logistic Regression",
        "Random Forest (Logistic Preprocessor)",
        "Random Forest (Tree Preprocessor)",
        "Decision Tree (Logistic Preprocessor)",
        "Decision Tree (Tree Preprocessor)",
    }
    assert set(specs.keys()) == expected_names
    for spec in specs.values():
        assert isinstance(spec["pipeline"], Pipeline)
        assert isinstance(spec["param_grid"], dict)
        assert len(spec["param_grid"]) > 0


def test_train_and_evaluate_generates_artifacts_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_training_df: pd.DataFrame,
) -> None:
    """train_and_evaluate() saves loadable joblib pipeline and metrics JSON on synthetic data."""
    monkeypatch.setattr(train_module, "GridSearchCV", _FastDeterministicGridSearchCV)

    data_path = tmp_path / "synthetic_hr.csv"
    model_path = tmp_path / "artifacts" / "model.joblib"
    metrics_path = tmp_path / "artifacts" / "metrics.json"
    synthetic_training_df.to_csv(data_path, index=False)

    payload = train_and_evaluate(
        data_path=data_path,
        model_path=model_path,
        metrics_path=metrics_path,
        test_size=0.20,
        random_state=42,
        n_jobs=1,
    )

    assert model_path.exists()
    assert metrics_path.exists()

    loaded_pipeline = joblib.load(model_path)
    X_sample = synthetic_training_df.drop(columns=[TARGET_COLUMN]).iloc[:5]
    probs = loaded_pipeline.predict_proba(X_sample)
    assert probs.shape == (5, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected_keys = {
        "best_model",
        "best_params",
        "cv_roc_auc",
        "cv_f2_score",
        "tuned_threshold",
        "medium_risk_threshold",
        "dataset_attrition_rate",
        "n_rows",
        "n_train",
        "n_test",
        "test_size",
        "random_state",
        "cv_comparison",
        "test_evaluation_tuned",
        "test_evaluation_default_0_50",
        "trained_at_utc",
    }
    assert expected_keys.issubset(saved_metrics.keys())
    assert saved_metrics == payload
    assert saved_metrics["n_rows"] == len(synthetic_training_df)
    assert saved_metrics["n_train"] + saved_metrics["n_test"] == len(synthetic_training_df)
    assert len(saved_metrics["cv_comparison"]) == 5
    assert 0.0 <= saved_metrics["tuned_threshold"] <= 1.0
    assert saved_metrics["medium_risk_threshold"] == pytest.approx(
        saved_metrics["tuned_threshold"] / 2.0, abs=1e-6
    )


def test_train_and_evaluate_is_deterministic_for_fixed_random_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_training_df: pd.DataFrame,
) -> None:
    """Two runs with the same random_state produce identical metrics and predictions."""
    monkeypatch.setattr(train_module, "GridSearchCV", _FastDeterministicGridSearchCV)

    data_path = tmp_path / "synthetic_hr.csv"
    synthetic_training_df.to_csv(data_path, index=False)

    run1 = train_and_evaluate(
        data_path=data_path,
        model_path=tmp_path / "run1.joblib",
        metrics_path=tmp_path / "run1.json",
        random_state=42,
        n_jobs=1,
    )
    run2 = train_and_evaluate(
        data_path=data_path,
        model_path=tmp_path / "run2.joblib",
        metrics_path=tmp_path / "run2.json",
        random_state=42,
        n_jobs=1,
    )

    assert run1["best_model"] == run2["best_model"]
    assert run1["cv_roc_auc"] == run2["cv_roc_auc"]
    assert run1["cv_f2_score"] == run2["cv_f2_score"]
    assert run1["tuned_threshold"] == run2["tuned_threshold"]
    assert run1["test_evaluation_tuned"] == run2["test_evaluation_tuned"]

    model1 = joblib.load(tmp_path / "run1.joblib")
    model2 = joblib.load(tmp_path / "run2.joblib")
    X_sample = synthetic_training_df.drop(columns=[TARGET_COLUMN]).iloc[:8]
    np.testing.assert_allclose(model1.predict_proba(X_sample), model2.predict_proba(X_sample))


def test_train_and_evaluate_rejects_invalid_target_values(
    tmp_path: Path, synthetic_training_df: pd.DataFrame
) -> None:
    """Unexpected target labels raise a clear ValueError."""
    bad_df = synthetic_training_df.copy()
    bad_df.loc[0, TARGET_COLUMN] = "Maybe"
    data_path = tmp_path / "bad_target.csv"
    bad_df.to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="values other than 'No' and 'Yes'"):
        train_and_evaluate(
            data_path=data_path,
            model_path=tmp_path / "model.joblib",
            metrics_path=tmp_path / "metrics.json",
            n_jobs=1,
        )
