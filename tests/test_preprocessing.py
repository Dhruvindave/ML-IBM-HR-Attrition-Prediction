"""Tests for feature-engineering + ColumnTransformer preprocessing in src/features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features import (
    FINAL_SELECTED_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    engineer_features,
    get_feature_groups,
    make_feature_transformer,
)
from src.model_utils import build_employee_record


def test_feature_groups_partition_all_engineered_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """get_feature_groups() partitions all 33 engineered columns without overlap or omission."""
    engineered = engineer_features(sample_raw_df)
    ordinal_cols, numeric_cols, categorical_cols = get_feature_groups(engineered)

    combined = ordinal_cols + numeric_cols + categorical_cols
    assert len(combined) == len(set(combined))
    assert set(combined) == set(FINAL_SELECTED_FEATURES)
    assert "AgeGroup" in categorical_cols


def test_get_feature_groups_raises_on_unhandled_dtype(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Columns with unsupported dtypes (e.g. boolean) trigger ValueError."""
    engineered = engineer_features(sample_raw_df)
    engineered["UnexpectedBool"] = True

    with pytest.raises(ValueError, match="Features need an encoding strategy"):
        get_feature_groups(engineered)


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_feature_engineering_and_preprocessor_pipeline_output(
    synthetic_training_df: pd.DataFrame, scale_numeric: bool
) -> None:
    """Pipeline(feature_engineering -> preprocessor) produces expected 2D numeric array without NaNs."""
    X = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    preprocessor = build_preprocessor(engineer_features(X), scale_numeric=scale_numeric)
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", preprocessor),
        ]
    )

    transformed = prep_pipeline.fit_transform(X)
    expected_cols = len(prep_pipeline.named_steps["preprocessor"].get_feature_names_out())

    assert isinstance(transformed, np.ndarray)
    assert transformed.shape == (len(X), expected_cols)
    assert not np.isnan(transformed).any()
    assert np.isfinite(transformed).all()


def test_unseen_categorical_values_ignored_without_failure(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """Unseen categories at inference time do not fail and produce zero-filled OHE indicators."""
    X_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", build_preprocessor(engineer_features(X_train), scale_numeric=True)),
        ]
    )
    prep_pipeline.fit(X_train)

    unseen_row = X_train.iloc[[0]].copy()
    unseen_row["JobRole"] = "Unseen Executive Role"
    unseen_row["Department"] = "Unseen Department"
    unseen_row["BusinessTravel"] = "Teleport"

    transformed = prep_pipeline.transform(unseen_row)
    feat_names = prep_pipeline.named_steps["preprocessor"].get_feature_names_out()

    assert transformed.shape == (1, len(feat_names))
    assert not np.isnan(transformed).any()

    for prefix in ("categorical__JobRole_", "categorical__Department_", "categorical__BusinessTravel_"):
        idx = [i for i, name in enumerate(feat_names) if name.startswith(prefix)]
        assert idx, f"Expected encoded columns for prefix {prefix}"
        assert np.all(transformed[0, idx] == 0.0)


def test_missing_numerical_ordinal_and_categorical_values_are_imputed(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """Missing numerical, ordinal, and categorical inputs (including out-of-range Age) are imputed cleanly."""
    X_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", build_preprocessor(engineer_features(X_train), scale_numeric=True)),
        ]
    )
    prep_pipeline.fit(X_train)

    row_with_nulls = X_train.iloc[[0]].copy()
    row_with_nulls["MonthlyIncome"] = np.nan
    row_with_nulls["DistanceFromHome"] = np.nan
    row_with_nulls["JobSatisfaction"] = np.nan
    row_with_nulls["BusinessTravel"] = None
    row_with_nulls["Age"] = np.nan  # missing Age produces AgeGroup=NaN, imputed cleanly

    transformed = prep_pipeline.transform(row_with_nulls)

    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()
    assert np.isfinite(transformed).all()


def test_senior_employee_above_60_encodes_as_50_plus(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """Employees aged > 60 (e.g., 65) encode as AgeGroup '50+' rather than imputed mode."""
    X_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", build_preprocessor(engineer_features(X_train), scale_numeric=False)),
        ]
    )
    prep_pipeline.fit(X_train)

    senior_row = X_train.iloc[[0]].copy()
    senior_row["Age"] = 65

    transformed = prep_pipeline.transform(senior_row)
    feat_names = list(prep_pipeline.named_steps["preprocessor"].get_feature_names_out())
    idx_50_plus = feat_names.index("categorical__AgeGroup_50+")

    assert transformed[0, idx_50_plus] == pytest.approx(1.0)


def test_numeric_median_imputation_matches_training_median(
    synthetic_training_df: pd.DataFrame,
) -> None:
    """A missing numeric value is imputed with the training median before scaling."""
    X_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", build_preprocessor(engineer_features(X_train), scale_numeric=False)),
        ]
    )
    prep_pipeline.fit(X_train)

    expected_median = float(X_train["MonthlyIncome"].median())
    row = X_train.iloc[[0]].copy()
    row["MonthlyIncome"] = np.nan

    transformed = prep_pipeline.transform(row)
    feat_names = list(prep_pipeline.named_steps["preprocessor"].get_feature_names_out())
    income_idx = feat_names.index("numeric__MonthlyIncome")

    assert transformed[0, income_idx] == pytest.approx(expected_median)


def test_consistent_transformation_between_training_and_inference(
    synthetic_training_df: pd.DataFrame, sample_ui_inputs: dict
) -> None:
    """Transforming a batch vs a single record (and UI-constructed record) is consistent."""
    X_train = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    prep_pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", build_preprocessor(engineer_features(X_train), scale_numeric=True)),
        ]
    )
    batch_transformed = prep_pipeline.fit_transform(X_train)
    single_transformed = prep_pipeline.transform(X_train.iloc[[3]])

    np.testing.assert_allclose(single_transformed[0], batch_transformed[3])

    ui_record = build_employee_record(sample_ui_inputs)
    ui_transformed_a = prep_pipeline.transform(ui_record)
    ui_transformed_b = prep_pipeline.transform(ui_record.copy())
    np.testing.assert_allclose(ui_transformed_a, ui_transformed_b)
