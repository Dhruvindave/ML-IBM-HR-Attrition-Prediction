"""Unit tests for application input preparation and validation in src/model_utils.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import FINAL_RAW_FEATURES, FINAL_SELECTED_FEATURES
from src.model_utils import (
    CATEGORICAL_DEFAULTS,
    NUMERIC_DEFAULTS,
    ORDINAL_DEFAULTS,
    RAW_RECORD_COLUMNS,
    REQUIRED_UI_FIELDS,
    build_employee_record,
    engineer_features as model_utils_engineer_features,
)


def test_build_employee_record_single_row_dataframe_and_schema_order(
    sample_ui_inputs: dict,
) -> None:
    """build_employee_record() returns a single-row DataFrame with canonical column ordering."""
    record = build_employee_record(sample_ui_inputs)

    assert isinstance(record, pd.DataFrame)
    assert record.shape[0] == 1
    assert set(FINAL_RAW_FEATURES).issubset(set(record.columns))
    assert list(record.columns) == list(RAW_RECORD_COLUMNS)


def test_build_employee_record_order_independent_of_input_dict_order(
    sample_ui_inputs: dict,
) -> None:
    """Column ordering remains deterministic regardless of dict key insertion order."""
    reversed_inputs = dict(reversed(list(sample_ui_inputs.items())))
    record_a = build_employee_record(sample_ui_inputs)
    record_b = build_employee_record(reversed_inputs)

    assert list(record_a.columns) == list(record_b.columns) == list(RAW_RECORD_COLUMNS)


def test_build_employee_record_applies_dataset_defaults_for_omitted_fields(
    sample_ui_inputs: dict,
) -> None:
    """Omitted optional fields receive the exact dataset-level defaults."""
    record = build_employee_record(sample_ui_inputs)

    all_defaults = {**NUMERIC_DEFAULTS, **ORDINAL_DEFAULTS, **CATEGORICAL_DEFAULTS}
    for key, expected_val in all_defaults.items():
        assert key not in sample_ui_inputs
        assert record[key].iloc[0] == expected_val


def test_build_employee_record_preserves_explicit_ui_values_and_overrides(
    sample_ui_inputs: dict,
) -> None:
    """Explicit UI inputs are preserved and override dataset-level defaults."""
    inputs = {
        **sample_ui_inputs,
        "Education": 5,
        "Gender": "Female",
        "PercentSalaryHike": 22,
        "TotalWorkingYears": 14,
    }
    record = build_employee_record(inputs)

    assert record["Age"].iloc[0] == inputs["Age"]
    assert record["JobRole"].iloc[0] == inputs["JobRole"]
    assert record["OverTime"].iloc[0] == inputs["OverTime"]
    assert record["Education"].iloc[0] == 5
    assert record["Gender"].iloc[0] == "Female"
    assert record["PercentSalaryHike"].iloc[0] == 22
    assert record["TotalWorkingYears"].iloc[0] == 14


def test_build_employee_record_allows_legitimate_values_outside_synthetic_range(
    sample_ui_inputs: dict,
) -> None:
    """Legitimate employee values outside the synthetic CSV min/max (e.g., Age 65, high income) are accepted."""
    inputs = {
        **sample_ui_inputs,
        "Age": 65,
        "MonthlyIncome": 35000,
        "YearsAtCompany": 42,
        "TotalWorkingYears": 45,
    }
    record = build_employee_record(inputs)

    assert record["Age"].iloc[0] == 65
    assert record["MonthlyIncome"].iloc[0] == 35000
    engineered = model_utils_engineer_features(record)
    assert str(engineered["AgeGroup"].iloc[0]) == "50+"


def test_build_employee_record_data_types(sample_ui_inputs: dict) -> None:
    """Constructed record preserves numeric and string/categorical dtypes."""
    record = build_employee_record(sample_ui_inputs)

    for col in NUMERIC_DEFAULTS:
        assert pd.api.types.is_numeric_dtype(record[col]), f"{col} should be numeric"
    for col in ORDINAL_DEFAULTS:
        assert pd.api.types.is_numeric_dtype(record[col]), f"{col} should be numeric"
    for col in ("Department", "JobRole", "MaritalStatus", "OverTime", "EducationField", "Gender"):
        assert pd.api.types.is_string_dtype(record[col]) or record[col].dtype == object


def test_build_employee_record_integrates_with_engineer_features(
    sample_ui_inputs: dict,
) -> None:
    """A UI-built record transforms cleanly via engineer_features() into FINAL_SELECTED_FEATURES."""
    record = build_employee_record(sample_ui_inputs)
    engineered = model_utils_engineer_features(record)

    assert engineered.shape == (1, len(FINAL_SELECTED_FEATURES))
    assert set(engineered.columns) == set(FINAL_SELECTED_FEATURES)


@pytest.mark.parametrize("bad_input", [None, 123, ["not_a_pair"]])
def test_build_employee_record_rejects_non_mapping_input(bad_input) -> None:
    """Non-mapping inputs raise TypeError."""
    with pytest.raises(TypeError, match="mapping"):
        build_employee_record(bad_input)


def test_build_employee_record_rejects_empty_dict_with_missing_required_fields() -> None:
    """Passing an empty dict raises ValueError listing all missing required fields."""
    with pytest.raises(ValueError, match="Missing required employee fields:"):
        build_employee_record({})


@pytest.mark.parametrize("missing_field", REQUIRED_UI_FIELDS[:5])
def test_build_employee_record_names_specific_missing_required_field(
    sample_ui_inputs: dict, missing_field: str
) -> None:
    """Omitting any required UI field raises a descriptive ValueError naming that field."""
    partial = {k: v for k, v in sample_ui_inputs.items() if k != missing_field}

    with pytest.raises(ValueError, match=missing_field):
        build_employee_record(partial)


@pytest.mark.parametrize(
    ("field", "invalid_value", "exc_type"),
    [
        ("Age", 17, ValueError),
        ("Age", 0, ValueError),
        ("Age", 121, ValueError),
        ("Age", np.nan, ValueError),
        ("Age", np.inf, ValueError),
        ("Age", True, TypeError),
        ("Age", "thirty", TypeError),
        ("MonthlyIncome", 0, ValueError),
        ("MonthlyIncome", -1000, ValueError),
        ("YearsAtCompany", -1, ValueError),
        ("DistanceFromHome", -3, ValueError),
        ("JobLevel", 0, ValueError),
        ("OverTime", "Maybe", ValueError),
        ("JobRole", "   ", ValueError),
        ("Department", 42, TypeError),
    ],
)
def test_build_employee_record_rejects_invalid_field_values_and_types(
    sample_ui_inputs: dict, field: str, invalid_value, exc_type: type[Exception]
) -> None:
    """Invalid numerical values, types, or malformed categoricals fail validation."""
    bad = {**sample_ui_inputs, field: invalid_value}

    with pytest.raises(exc_type):
        build_employee_record(bad)


def test_build_employee_record_rejects_impossible_explicit_tenure_combinations(
    sample_ui_inputs: dict,
) -> None:
    """Explicitly supplying tenure exceeding total/company tenure raises ValueError."""
    bad_total = {**sample_ui_inputs, "YearsAtCompany": 10, "TotalWorkingYears": 5}
    with pytest.raises(ValueError, match="TotalWorkingYears"):
        build_employee_record(bad_total)

    bad_role = {**sample_ui_inputs, "YearsAtCompany": 2, "YearsInCurrentRole": 5}
    with pytest.raises(ValueError, match="YearsInCurrentRole"):
        build_employee_record(bad_role)
