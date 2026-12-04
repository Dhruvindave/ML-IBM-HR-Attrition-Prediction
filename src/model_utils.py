"""
model_utils.py
--------------
Shared utilities for the IBM HR Attrition prediction app.

Contains:
  - engineer_features()  — identical to the notebook definition
  - build_employee_record() — fills in dataset-level defaults for
    features not exposed in the UI
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature engineering  (mirror of main.ipynb — do NOT modify independently)
# ---------------------------------------------------------------------------

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create meaningful modeling features from the IBM HR Attrition dataset.

    The input DataFrame is never modified.
    """
    features = data.copy()

    # ------------------------------------------------------------------
    # 1. Remove identifiers, constants, and EDA-only derived columns
    # ------------------------------------------------------------------
    drop_columns = [
        "AttritionNumeric",
        "IncomeBucket",
        "DistanceGroup",
        "TenureGroup",
        "EmployeeNumber",
        "EmployeeCount",
        "StandardHours",
        "Over18",
    ]
    features = features.drop(columns=drop_columns, errors="ignore")

    # ------------------------------------------------------------------
    # 2. Career / tenure features
    # ------------------------------------------------------------------
    features["YearsBeforeCurrentCompany"] = (
        features["TotalWorkingYears"] - features["YearsAtCompany"]
    )

    company_tenure = features["YearsAtCompany"].replace(0, np.nan)
    features["RoleTenureRatio"]     = features["YearsInCurrentRole"]        / company_tenure
    features["ManagerTenureRatio"]  = features["YearsWithCurrManager"]      / company_tenure
    features["PromotionGapRatio"]   = features["YearsSinceLastPromotion"]   / company_tenure

    # ------------------------------------------------------------------
    # 3. Age representation
    # ------------------------------------------------------------------
    features["AgeGroup"] = pd.cut(
        features["Age"],
        bins=[17, 29, 39, 49, 60],
        labels=["<30", "30-39", "40-49", "50+"],
        include_lowest=True,
    )

    # ------------------------------------------------------------------
    # 4. EDA-driven interaction features
    # ------------------------------------------------------------------
    overtime = features["OverTime"].eq("Yes")
    young    = features["Age"].lt(30)
    single   = features["MaritalStatus"].eq("Single")

    features["YoungWithOverTime"]       = (young & overtime).astype("int8")
    features["SingleWithOverTime"]      = (single & overtime).astype("int8")
    features["YoungSingleWithOverTime"] = (young & single & overtime).astype("int8")

    return features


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
    a complete single-row DataFrame ready for engineer_features().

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

