"""
model_utils.py
--------------
Shared utilities for the IBM HR Attrition prediction app.

Contains:
  - engineer_features()     — re-exported from src.features (single source of truth)
  - build_employee_record() — fills in dataset-level defaults for
    features not exposed in the UI
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import engineer_features  # noqa: E402, F401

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


def build_employee_record(ui_inputs: dict) -> pd.DataFrame:
    """
    Merge user-supplied UI inputs with dataset-level defaults to produce
    a complete single-row DataFrame ready for the prediction pipeline.

    Parameters
    ----------
    ui_inputs : dict
        Keys/values for features exposed in the Streamlit UI.

    Returns
    -------
    pd.DataFrame
        One-row DataFrame with all raw feature columns the pipeline expects.
    """
    record = {}
    record.update(NUMERIC_DEFAULTS)
    record.update(ORDINAL_DEFAULTS)
    record.update(CATEGORICAL_DEFAULTS)
    record.update(ui_inputs)   # user inputs overwrite defaults
    return pd.DataFrame([record])
