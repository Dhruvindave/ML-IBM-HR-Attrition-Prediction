"""Tests for model inference, serialization consistency, app initialization, and threshold logic."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st

from src.evaluate import evaluate_pipeline, resolve_threshold
from src.features import TARGET_COLUMN
from src.model_utils import build_employee_record

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"
README_PATH = PROJECT_ROOT / "README.md"


@pytest.fixture
def serialized_pipeline_path(tmp_path: Path, fitted_synthetic_pipeline) -> Path:
    """Persist the lightweight synthetic pipeline to a temporary joblib artifact."""
    model_path = tmp_path / "synthetic_pipeline.joblib"
    joblib.dump(fitted_synthetic_pipeline, model_path)
    return model_path


def test_load_trained_pipeline_from_disk(serialized_pipeline_path: Path) -> None:
    """Persisted pipeline loads cleanly with expected named steps."""
    loaded = joblib.load(serialized_pipeline_path)

    assert list(loaded.named_steps.keys()) == [
        "feature_engineering",
        "preprocessor",
        "model",
    ]
    assert hasattr(loaded, "predict_proba")
    assert hasattr(loaded, "predict")


def test_single_record_prediction_from_ui_inputs(
    serialized_pipeline_path: Path, sample_ui_inputs: dict
) -> None:
    """Single-record inference produces valid probability and binary class."""
    pipeline = joblib.load(serialized_pipeline_path)
    record = build_employee_record(sample_ui_inputs)

    probs = pipeline.predict_proba(record)
    preds = pipeline.predict(record)

    assert probs.shape == (1, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert probs.sum(axis=1)[0] == pytest.approx(1.0)
    assert set(preds).issubset({0, 1})


def test_batch_prediction_shapes_and_bounds(
    serialized_pipeline_path: Path, synthetic_training_df: pd.DataFrame
) -> None:
    """Batch inference returns valid probability shapes, [0, 1] bounds, and binary classes."""
    pipeline = joblib.load(serialized_pipeline_path)
    X_batch = synthetic_training_df.drop(columns=[TARGET_COLUMN]).iloc[:12]

    probs = pipeline.predict_proba(X_batch)
    preds = pipeline.predict(X_batch)

    assert probs.shape == (len(X_batch), 2)
    assert preds.shape == (len(X_batch),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_batch)))
    assert set(np.unique(preds)).issubset({0, 1})


def test_serialization_deserialization_consistency(
    tmp_path: Path, fitted_synthetic_pipeline, synthetic_training_df: pd.DataFrame
) -> None:
    """Predictions and probabilities remain identical after joblib dump/load."""
    X_sample = synthetic_training_df.drop(columns=[TARGET_COLUMN]).iloc[:10]
    probs_before = fitted_synthetic_pipeline.predict_proba(X_sample)
    preds_before = fitted_synthetic_pipeline.predict(X_sample)

    artifact = tmp_path / "roundtrip_pipeline.joblib"
    joblib.dump(fitted_synthetic_pipeline, artifact)
    reloaded = joblib.load(artifact)

    probs_after = reloaded.predict_proba(X_sample)
    preds_after = reloaded.predict(X_sample)

    np.testing.assert_allclose(probs_before, probs_after)
    np.testing.assert_array_equal(preds_before, preds_after)


def test_resolve_threshold_uses_configured_tuned_threshold(tmp_path: Path) -> None:
    """resolve_threshold() reads tuned_threshold from metrics JSON instead of defaulting to 0.50."""
    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    configured_threshold = float(metrics_data["tuned_threshold"])
    assert configured_threshold != pytest.approx(0.50)

    resolved = resolve_threshold(cli_threshold=None, metrics_path=METRICS_PATH)
    assert resolved == pytest.approx(configured_threshold)

    # CLI override takes precedence over metrics JSON
    assert resolve_threshold(cli_threshold=0.31, metrics_path=METRICS_PATH) == pytest.approx(0.31)

    # Missing metrics file falls back to 0.5
    assert resolve_threshold(cli_threshold=None, metrics_path=tmp_path / "missing.json") == pytest.approx(0.5)


def test_readme_metrics_and_threshold_match_authoritative_metrics_json() -> None:
    """README evaluation figures and tuned threshold match artifacts/metrics.json."""
    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme_text = README_PATH.read_text(encoding="utf-8")

    tuned_threshold = metrics_data["tuned_threshold"]
    tuned_metrics = metrics_data["test_evaluation_tuned"]["metrics"]
    cm = metrics_data["test_evaluation_tuned"]["confusion_matrix"]

    assert f"{tuned_threshold}" in readme_text
    assert f"{tuned_metrics['roc_auc']:.4f}" in readme_text
    assert f"{tuned_metrics['pr_auc']:.4f}" in readme_text
    assert f"TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}" in readme_text


def test_evaluate_pipeline_applies_classification_threshold(
    fitted_synthetic_pipeline, synthetic_training_df: pd.DataFrame
) -> None:
    """evaluate_pipeline() classifies positive cases strictly using prob >= threshold."""
    X = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    y = synthetic_training_df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    probs = fitted_synthetic_pipeline.predict_proba(X)[:, 1]

    threshold = float(np.median(probs))
    result = evaluate_pipeline(fitted_synthetic_pipeline, X, y, threshold=threshold)

    expected_preds = (probs >= threshold).astype(int)
    cm = result["confusion_matrix"]
    total_positives_pred = cm["tp"] + cm["fp"]

    assert result["threshold"] == pytest.approx(threshold)
    assert total_positives_pred == int(expected_preds.sum())
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(y)

    low_eval = evaluate_pipeline(fitted_synthetic_pipeline, X, y, threshold=0.05)
    high_eval = evaluate_pipeline(fitted_synthetic_pipeline, X, y, threshold=0.95)
    assert (low_eval["confusion_matrix"]["tp"] + low_eval["confusion_matrix"]["fp"]) >= (
        high_eval["confusion_matrix"]["tp"] + high_eval["confusion_matrix"]["fp"]
    )


def test_importing_app_has_no_import_time_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing app.py must not load the model, read the CSV dataset, or render Streamlit UI."""
    calls: list[str] = []

    def _fail_if_called(name: str):
        def _raiser(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(f"Unexpected import-time call to {name}")

        return _raiser

    monkeypatch.setattr(joblib, "load", _fail_if_called("joblib.load"))
    monkeypatch.setattr(pd, "read_csv", _fail_if_called("pd.read_csv"))
    monkeypatch.setattr(st, "set_page_config", _fail_if_called("st.set_page_config"))
    monkeypatch.setattr(st, "form", _fail_if_called("st.form"))

    sys.modules.pop("app", None)
    app = importlib.import_module("app")

    assert calls == []
    assert callable(app.get_risk_tier)
    assert callable(app.get_top_drivers)
    assert callable(app.main)


def test_initialize_app_loads_resources_when_invoked(
    tmp_path: Path,
    serialized_pipeline_path: Path,
    synthetic_training_df: pd.DataFrame,
) -> None:
    """initialize_app() loads pipeline, dataset, and threshold metadata from given paths."""
    import app

    st.cache_resource.clear()
    st.cache_data.clear()

    data_path = tmp_path / "synthetic_hr.csv"
    synthetic_training_df.to_csv(data_path, index=False)

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "tuned_threshold": 0.19,
                "medium_risk_threshold": 0.095,
                "test_evaluation_tuned": {
                    "metrics": {"roc_auc": 0.84, "accuracy": 0.78, "recall": 0.70}
                },
            }
        ),
        encoding="utf-8",
    )

    state = app.initialize_app(
        model_path=serialized_pipeline_path,
        data_path=data_path,
        metrics_path=metrics_path,
    )

    assert hasattr(state["pipeline"], "predict_proba")
    assert len(state["df_ref"]) == len(synthetic_training_df)
    assert state["attrition_threshold"] == pytest.approx(0.19)
    assert state["medium_risk_threshold"] == pytest.approx(0.095)
    assert state["hero_roc_auc"] == pytest.approx(0.84)
    assert state["hero_accuracy"] == pytest.approx(0.78)
    assert state["hero_recall"] == pytest.approx(0.70)


def test_app_business_logic_works_independently_without_loading_prod_model(
    fitted_synthetic_pipeline, sample_ui_inputs: dict
) -> None:
    """App threshold, risk-tier, input preparation, prediction, and driver helpers run independently."""
    import app

    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    expected_high = float(metrics_data["tuned_threshold"])
    expected_med = float(metrics_data["medium_risk_threshold"])

    high_thr, med_thr = app.resolve_thresholds()
    assert high_thr == pytest.approx(expected_high)
    assert high_thr != pytest.approx(0.50)
    assert med_thr == pytest.approx(expected_med)

    assert app.get_risk_tier(expected_high)[0] == "High Risk"
    assert app.get_risk_tier(min(1.0, expected_high + 0.1))[0] == "High Risk"
    assert app.get_risk_tier(expected_med)[0] == "Medium Risk"
    assert app.get_risk_tier((expected_med + expected_high) / 2.0)[0] == "Medium Risk"
    assert app.get_risk_tier(max(0.0, expected_med - 0.01))[0] == "Low Risk"

    record = app.prepare_ui_employee_record(sample_ui_inputs)
    prob, pred = app.predict_attrition(fitted_synthetic_pipeline, record, threshold=high_thr)
    assert 0.0 <= prob <= 1.0
    assert pred in {0, 1}
    assert pred == int(prob >= high_thr)

    drivers = app.get_top_drivers(fitted_synthetic_pipeline, record, top_n=5)
    assert list(drivers.columns) == ["feature", "contribution", "abs_contrib", "direction"]
    assert len(drivers) == 5
    assert set(drivers["direction"]).issubset({"Risk ↑", "Risk ↓"})


def test_app_performance_summary_and_threshold_comparison_match_metrics_json() -> None:
    """Dashboard summary helpers accurately parse artifacts/metrics.json and handle missing metadata."""
    import app

    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    summary = app.extract_model_performance_summary(metrics_data)
    cmp_df = app.build_threshold_comparison_df(metrics_data)

    assert summary["has_artifact_metrics"] is True
    assert summary["tuned_threshold"] == pytest.approx(float(metrics_data["tuned_threshold"]))
    assert summary["roc_auc"] == pytest.approx(
        float(metrics_data["test_evaluation_tuned"]["metrics"]["roc_auc"])
    )
    assert summary["pr_auc"] == pytest.approx(
        float(metrics_data["test_evaluation_tuned"]["metrics"]["pr_auc"])
    )
    assert summary["tuned_cm"] == metrics_data["test_evaluation_tuned"]["confusion_matrix"]
    assert len(cmp_df) == 2
    assert list(cmp_df["Configuration"]) == [
        "Default (0.5000)",
        f"F2-Tuned ({float(metrics_data['tuned_threshold']):.4f})",
    ]

    # Missing or incomplete artifact must fail safely without fabricating metrics
    assert app.extract_model_performance_summary({}) == {"has_artifact_metrics": False}
    assert app.build_threshold_comparison_df({}).empty
    assert app.build_cv_comparison_df({}).empty

    cv_df = app.build_cv_comparison_df(metrics_data)
    assert len(cv_df) == len(metrics_data["cv_comparison"])
    assert list(cv_df.columns) == [
        "Candidate Model",
        "5-Fold CV ROC-AUC",
        "Selected Hyperparameters",
    ]
