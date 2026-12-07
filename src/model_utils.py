"""
model_utils.py
--------------
Shared utilities for the IBM HR Attrition prediction app.

Contains:
  - engineer_features()     — re-exported from src.features (single source of truth)
  - REQUIRED_UI_FIELDS      — raw features that must be supplied by callers
  - build_employee_record() — validates inputs and fills dataset-level defaults
                              for optional features not exposed in the UI
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402, F401
    FINAL_RAW_FEATURES,
    MAX_EMPLOYEE_AGE,
    MIN_EMPLOYEE_AGE,
    engineer_features,
)

# ---------------------------------------------------------------------------
# Dataset-level median / mode defaults (computed from employee_attrition.csv)
# Used to fill in features not exposed in the UI
# ---------------------------------------------------------------------------

NUMERIC_DEFAULTS = {
    "DailyRate":               802,
    "HourlyRate":               66,
    "MonthlyRate":           14236,
    "PercentSalaryHike":        14,
    "TotalWorkingYears":        10,
    "TrainingTimesLastYear":     3,
    "YearsInCurrentRole":        3,
    "YearsWithCurrManager":      3,
}

ORDINAL_DEFAULTS = {
    "Education":                  3,   # Bachelor
    "PerformanceRating":          3,   # Excellent
    "RelationshipSatisfaction":   3,   # High
    "StockOptionLevel":           0,   # None
    "JobInvolvement":             3,   # High
}

CATEGORICAL_DEFAULTS = {
    "EducationField": "Life Sciences",
    "Gender":         "Male",
}

DEFAULT_RAW_VALUES: dict[str, Any] = {
    **NUMERIC_DEFAULTS,
    **ORDINAL_DEFAULTS,
    **CATEGORICAL_DEFAULTS,
}

REQUIRED_UI_FIELDS: tuple[str, ...] = tuple(
    col for col in FINAL_RAW_FEATURES if col not in DEFAULT_RAW_VALUES
)

RAW_RECORD_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys([*FINAL_RAW_FEATURES, *DEFAULT_RAW_VALUES.keys()])
)

_POSITIVE_NUMERIC_FIELDS = {
    "MonthlyIncome",
    "DailyRate",
    "HourlyRate",
    "MonthlyRate",
}

_NON_NEGATIVE_NUMERIC_FIELDS = {
    "DistanceFromHome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
    "StockOptionLevel",
}

_POSITIVE_ORDINAL_FIELDS = {
    "Education",
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
}

_NUMERIC_VALIDATION_FIELDS = (
    {"Age"}
    | _POSITIVE_NUMERIC_FIELDS
    | _NON_NEGATIVE_NUMERIC_FIELDS
    | _POSITIVE_ORDINAL_FIELDS
)

_CATEGORICAL_VALIDATION_FIELDS = {
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
}


def _validate_finite_number(name: str, value: Any) -> float:
    """Ensure a field value is a real, finite number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"Field '{name}' must be a numeric value, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Field '{name}' must be a finite number, got {value!r}.")
    return numeric


def _validate_record_values(record: dict[str, Any], supplied_keys: set[str]) -> None:
    """Validate types, domain ranges, and explicit cross-field tenure constraints."""
    for field in _NUMERIC_VALIDATION_FIELDS:
        if field not in record:
            continue
        val = _validate_finite_number(field, record[field])
        if field == "Age" and not (MIN_EMPLOYEE_AGE <= val <= MAX_EMPLOYEE_AGE):
            raise ValueError(
                f"Field 'Age' must be between {MIN_EMPLOYEE_AGE} and {MAX_EMPLOYEE_AGE}, got {val}."
            )
        if field in _POSITIVE_NUMERIC_FIELDS and val <= 0:
            raise ValueError(f"Field '{field}' must be greater than 0, got {val}.")
        if field in _NON_NEGATIVE_NUMERIC_FIELDS and val < 0:
            raise ValueError(f"Field '{field}' must be non-negative, got {val}.")
        if field in _POSITIVE_ORDINAL_FIELDS and val < 1:
            raise ValueError(f"Field '{field}' must be at least 1, got {val}.")

    for field in _CATEGORICAL_VALIDATION_FIELDS:
        if field not in record:
            continue
        val = record[field]
        if not isinstance(val, str):
            raise TypeError(f"Field '{field}' must be a string, got {type(val).__name__}.")
        if not val.strip():
            raise ValueError(f"Field '{field}' must be a non-empty string.")
        if field == "OverTime" and val not in {"Yes", "No"}:
            raise ValueError(f"Field 'OverTime' must be 'Yes' or 'No', got {val!r}.")

    # Validate tenure relationships when optional tenure fields are explicitly provided
    years_at_company = float(record["YearsAtCompany"])
    if "TotalWorkingYears" in supplied_keys and years_at_company > float(record["TotalWorkingYears"]):
        raise ValueError("Field 'YearsAtCompany' cannot exceed 'TotalWorkingYears'.")
    for role_tenure_field in ("YearsInCurrentRole", "YearsWithCurrManager"):
        if role_tenure_field in supplied_keys and float(record[role_tenure_field]) > years_at_company:
            raise ValueError(f"Field '{role_tenure_field}' cannot exceed 'YearsAtCompany'.")


def build_employee_record(ui_inputs: Mapping[str, Any]) -> pd.DataFrame:
    """
    Validate UI inputs and merge with dataset-level defaults to produce
    a complete single-row DataFrame ready for the prediction pipeline.

    Parameters
    ----------
    ui_inputs : Mapping[str, Any]
        Keys/values for employee attributes exposed in the Streamlit UI.

    Returns
    -------
    pd.DataFrame
        One-row DataFrame with the expected raw input schema and column order.
    """
    if not isinstance(ui_inputs, Mapping):
        raise TypeError(
            f"ui_inputs must be a mapping (dict), got {type(ui_inputs).__name__}."
        )

    missing = [field for field in REQUIRED_UI_FIELDS if field not in ui_inputs]
    if missing:
        raise ValueError(f"Missing required employee fields: {', '.join(missing)}")

    record: dict[str, Any] = dict(DEFAULT_RAW_VALUES)
    record.update(ui_inputs)  # user inputs overwrite defaults

    _validate_record_values(record, supplied_keys=set(ui_inputs.keys()))

    extra_columns = [col for col in record if col not in RAW_RECORD_COLUMNS]
    ordered_columns = [*RAW_RECORD_COLUMNS, *extra_columns]
    ordered_record = {col: record[col] for col in ordered_columns}
    return pd.DataFrame([ordered_record])
