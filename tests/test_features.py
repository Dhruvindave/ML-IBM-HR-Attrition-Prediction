"""Unit tests for feature engineering in src/features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    AGE_LABELS,
    DROP_COLUMNS,
    FINAL_ENGINEERED_FEATURES,
    FINAL_RAW_FEATURES,
    FINAL_SELECTED_FEATURES,
    LEVEL1_REMOVED_RAW_COLS,
    LEVEL2_REMOVED_ENGINEERED_COLS,
    MAX_EMPLOYEE_AGE,
    MIN_EMPLOYEE_AGE,
    engineer_features,
)


def test_years_before_current_company_calculated_when_level2_disabled(
    sample_raw_df: pd.DataFrame,
) -> None:
    """YearsBeforeCurrentCompany equals TotalWorkingYears - YearsAtCompany."""
    result = engineer_features(sample_raw_df, apply_level2_selection=False)

    assert "YearsBeforeCurrentCompany" in result.columns
    expected = sample_raw_df["TotalWorkingYears"] - sample_raw_df["YearsAtCompany"]
    pd.testing.assert_series_equal(
        result["YearsBeforeCurrentCompany"],
        expected,
        check_names=False,
    )


def test_tenure_ratios_for_non_zero_tenure(sample_raw_df: pd.DataFrame) -> None:
    """RoleTenureRatio, ManagerTenureRatio, and PromotionGapRatio match exact division."""
    result = engineer_features(sample_raw_df)

    # Row 1: YearsAtCompany=10, YearsInCurrentRole=4, YearsWithCurrManager=5, YearsSinceLastPromotion=2
    assert result.loc[1, "RoleTenureRatio"] == pytest.approx(0.4)
    assert result.loc[1, "ManagerTenureRatio"] == pytest.approx(0.5)
    assert result.loc[1, "PromotionGapRatio"] == pytest.approx(0.2)


def test_zero_tenure_employee_produces_zero_ratios_without_nan_or_inf(
    sample_raw_df: pd.DataFrame,
) -> None:
    """When YearsAtCompany == 0, all three tenure ratios must be 0.0 (not NaN or inf)."""
    result = engineer_features(sample_raw_df)

    zero_tenure_mask = sample_raw_df["YearsAtCompany"] == 0
    assert zero_tenure_mask.any()

    for col in ("RoleTenureRatio", "ManagerTenureRatio", "PromotionGapRatio"):
        values = result.loc[zero_tenure_mask, col]
        assert (values == 0.0).all(), f"{col} should be 0.0 for YearsAtCompany == 0"
        assert not result[col].isna().any(), f"{col} contains unexpected NaN"
        assert np.isfinite(result[col]).all(), f"{col} contains non-finite values"


@pytest.mark.parametrize(
    ("age", "expected_group"),
    [
        (18, "<30"),
        (29, "<30"),
        (30, "30-39"),
        (39, "30-39"),
        (40, "40-49"),
        (49, "40-49"),
        (50, "50+"),
        (60, "50+"),
        (61, "50+"),
        (65, "50+"),
        (120, "50+"),
    ],
)
def test_age_group_bin_boundaries(
    sample_raw_df: pd.DataFrame, age: int, expected_group: str
) -> None:
    """AgeGroup correctly bins boundary ages and >60 valid employees into [<30, 30-39, 40-49, 50+]."""
    df = sample_raw_df.iloc[[1]].copy()
    df["Age"] = age

    result = engineer_features(df)

    assert str(result["AgeGroup"].iloc[0]) == expected_group
    assert list(result["AgeGroup"].cat.categories) == AGE_LABELS


def test_age_group_has_no_nan_across_all_valid_employee_ages(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Every integer age in [MIN_EMPLOYEE_AGE, MAX_EMPLOYEE_AGE] maps to a non-null AgeGroup."""
    ages = list(range(MIN_EMPLOYEE_AGE, MAX_EMPLOYEE_AGE + 1))
    df = pd.concat([sample_raw_df.iloc[[1]]] * len(ages), ignore_index=True)
    df["Age"] = ages

    result = engineer_features(df)

    assert not result["AgeGroup"].isna().any()


@pytest.mark.parametrize("invalid_age", [17, 16, 0, -5, 121, np.inf, -np.inf])
def test_engineer_features_rejects_out_of_range_ages(
    sample_raw_df: pd.DataFrame, invalid_age: float
) -> None:
    """Non-null ages outside [18, 120] raise ValueError instead of silently falling back to NaN."""
    df = sample_raw_df.iloc[[1]].copy()
    df["Age"] = invalid_age

    with pytest.raises(ValueError, match="Age must be between"):
        engineer_features(df)


def test_engineer_features_preserves_nan_age_for_pipeline_imputation(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Missing Age (NaN) yields NaN in AgeGroup so downstream SimpleImputer handles it."""
    df = sample_raw_df.iloc[[1]].copy()
    df["Age"] = np.nan

    result = engineer_features(df)

    assert pd.isna(result["AgeGroup"].iloc[0])


@pytest.mark.parametrize(
    ("age", "marital_status", "overtime", "exp_young_ot", "exp_single_ot", "exp_young_single_ot"),
    [
        (25, "Single", "Yes", 1, 1, 1),
        (25, "Married", "Yes", 1, 0, 0),
        (35, "Single", "Yes", 0, 1, 0),
        (35, "Married", "Yes", 0, 0, 0),
        (25, "Single", "No", 0, 0, 0),
        (45, "Divorced", "No", 0, 0, 0),
    ],
)
def test_overtime_interaction_features(
    sample_raw_df: pd.DataFrame,
    age: int,
    marital_status: str,
    overtime: str,
    exp_young_ot: int,
    exp_single_ot: int,
    exp_young_single_ot: int,
) -> None:
    """Interaction indicators accurately reflect Age < 30, Single, and OverTime == 'Yes'."""
    df = sample_raw_df.iloc[[1]].copy()
    df["Age"] = age
    df["MaritalStatus"] = marital_status
    df["OverTime"] = overtime

    result = engineer_features(df)

    assert result["YoungWithOverTime"].iloc[0] == exp_young_ot
    assert result["SingleWithOverTime"].iloc[0] == exp_single_ot
    assert result["YoungSingleWithOverTime"].iloc[0] == exp_young_single_ot
    for col in ("YoungWithOverTime", "SingleWithOverTime", "YoungSingleWithOverTime"):
        assert result[col].dtype == np.int8


def test_expected_output_columns_and_schema(sample_raw_df: pd.DataFrame) -> None:
    """Output schema drops Level-1, Level-2, and EDA columns and matches FINAL_SELECTED_FEATURES."""
    df_with_eda = sample_raw_df.copy()
    df_with_eda["AttritionNumeric"] = 0
    df_with_eda["IncomeBucket"] = "Low"
    df_with_eda["DistanceGroup"] = "Near"
    df_with_eda["TenureGroup"] = "New"

    result = engineer_features(df_with_eda)

    assert set(result.columns) == set(FINAL_SELECTED_FEATURES)
    assert len(result.columns) == len(FINAL_RAW_FEATURES) + len(FINAL_ENGINEERED_FEATURES)
    for dropped in (*LEVEL1_REMOVED_RAW_COLS, *LEVEL2_REMOVED_ENGINEERED_COLS, *DROP_COLUMNS):
        assert dropped not in result.columns


def test_input_dataframe_not_modified_in_place(sample_raw_df: pd.DataFrame) -> None:
    """engineer_features() must not mutate the caller's DataFrame."""
    original = sample_raw_df.copy(deep=True)

    _ = engineer_features(sample_raw_df)

    pd.testing.assert_frame_equal(sample_raw_df, original)


def test_engineer_features_is_idempotent(sample_raw_df: pd.DataFrame) -> None:
    """Applying engineer_features() to an already-engineered DataFrame preserves values and schema."""
    once = engineer_features(sample_raw_df)
    twice = engineer_features(once)

    pd.testing.assert_frame_equal(once, twice)
