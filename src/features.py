"""
features.py
-----------
Single source of truth for feature engineering, feature grouping, and
scikit-learn preprocessing transformers for the IBM HR Attrition dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_COLUMN = "Attrition"

LEVEL1_REMOVED_RAW_COLS = [
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
    "DailyRate",
    "HourlyRate",
    "MonthlyRate",
    "PerformanceRating",
]

LEVEL2_REMOVED_ENGINEERED_COLS = [
    "YearsBeforeCurrentCompany",
]

FINAL_RAW_FEATURES = [
    "Age",
    "BusinessTravel",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EnvironmentSatisfaction",
    "Gender",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "OverTime",
    "PercentSalaryHike",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

FINAL_ENGINEERED_FEATURES = [
    "RoleTenureRatio",
    "ManagerTenureRatio",
    "PromotionGapRatio",
    "AgeGroup",
    "YoungWithOverTime",
    "SingleWithOverTime",
    "YoungSingleWithOverTime",
]

FINAL_SELECTED_FEATURES = FINAL_RAW_FEATURES + FINAL_ENGINEERED_FEATURES

DROP_COLUMNS = [
    "AttritionNumeric",
    "IncomeBucket",
    "DistanceGroup",
    "TenureGroup",
    *LEVEL1_REMOVED_RAW_COLS,
    *LEVEL2_REMOVED_ENGINEERED_COLS,
]

ORDINAL_COLS = [
    "Education",
    "EnvironmentSatisfaction",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StockOptionLevel",
    "WorkLifeBalance",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
]

CATEGORICAL_COLS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "Over18",
    "OverTime",
]

MIN_EMPLOYEE_AGE = 18
MAX_EMPLOYEE_AGE = 120
AGE_BINS = [MIN_EMPLOYEE_AGE, 29, 39, 49, np.inf]
AGE_LABELS = ["<30", "30-39", "40-49", "50+"]


def engineer_features(
    data: pd.DataFrame, apply_level2_selection: bool = True
) -> pd.DataFrame:
    """
    Create modeling features from raw IBM HR Attrition records.

    The input DataFrame is never modified in place, and the transform is
    safe on both raw records and already-engineered feature frames.

    Parameters
    ----------
    data : pd.DataFrame
        Raw or partially engineered IBM HR Attrition records.
    apply_level2_selection : bool, default True
        When True (default for all downstream training and inference), drops
        ``LEVEL2_REMOVED_ENGINEERED_COLS`` so the returned frame matches
        ``FINAL_SELECTED_FEATURES``. Set False during Level-2 selection to
        inspect all generated engineered features.
    """
    features = data.copy()

    # 1. Remove EDA-only derived columns and Level-1 removed raw columns
    level1_and_eda_drops = [
        col
        for col in DROP_COLUMNS
        if col not in LEVEL2_REMOVED_ENGINEERED_COLS
    ]
    features = features.drop(columns=level1_and_eda_drops, errors="ignore")

    # 2. Career / tenure features
    features["YearsBeforeCurrentCompany"] = (
        features["TotalWorkingYears"] - features["YearsAtCompany"]
    )

    is_new_hire = features["YearsAtCompany"].eq(0)
    safe_company_tenure = features["YearsAtCompany"].replace(0, np.nan)

    features["RoleTenureRatio"] = np.where(
        is_new_hire,
        0.0,
        features["YearsInCurrentRole"] / safe_company_tenure,
    )
    features["ManagerTenureRatio"] = np.where(
        is_new_hire,
        0.0,
        features["YearsWithCurrManager"] / safe_company_tenure,
    )
    features["PromotionGapRatio"] = np.where(
        is_new_hire,
        0.0,
        features["YearsSinceLastPromotion"] / safe_company_tenure,
    )

    # 3. Age representation
    non_null_ages = features["Age"].dropna()
    invalid_ages = non_null_ages[
        (non_null_ages < MIN_EMPLOYEE_AGE) | (non_null_ages > MAX_EMPLOYEE_AGE)
    ]
    if not invalid_ages.empty:
        raise ValueError(
            f"Age must be between {MIN_EMPLOYEE_AGE} and {MAX_EMPLOYEE_AGE}; "
            f"received out-of-range values: {invalid_ages.tolist()}"
        )

    features["AgeGroup"] = pd.cut(
        features["Age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )

    # 4. EDA-driven interaction features
    overtime = features["OverTime"].eq("Yes")
    young = features["Age"].lt(30)
    single = features["MaritalStatus"].eq("Single")

    features["YoungWithOverTime"] = (young & overtime).astype("int8")
    features["SingleWithOverTime"] = (single & overtime).astype("int8")
    features["YoungSingleWithOverTime"] = (young & single & overtime).astype("int8")

    if apply_level2_selection:
        features = features.drop(
            columns=LEVEL2_REMOVED_ENGINEERED_COLS, errors="ignore"
        )

    return features


def make_feature_transformer() -> FunctionTransformer:
    """Wrap ``engineer_features`` in a scikit-learn ``FunctionTransformer``."""
    return FunctionTransformer(engineer_features, validate=False)


def get_feature_groups(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """
    Partition engineered feature columns into ordinal, numeric, and categorical groups.

    Expects ``X`` to already contain engineered columns and not contain ``Attrition``.
    """
    ordinal_features = [col for col in ORDINAL_COLS if col in X.columns]

    categorical_features = [col for col in CATEGORICAL_COLS if col in X.columns]
    categorical_features += [
        col
        for col in X.select_dtypes(include=["object", "str", "category"]).columns
        if col not in categorical_features
    ]
    categorical_features = list(dict.fromkeys(categorical_features))

    numeric_features = [
        col
        for col in X.select_dtypes(include=np.number).columns
        if col not in ordinal_features
    ]

    unhandled = set(X.columns) - set(
        ordinal_features + numeric_features + categorical_features
    )
    if unhandled:
        raise ValueError(f"Features need an encoding strategy: {sorted(unhandled)}")

    return ordinal_features, numeric_features, categorical_features


def build_preprocessor(
    X_sample: pd.DataFrame, scale_numeric: bool = True
) -> ColumnTransformer:
    """
    Build a ColumnTransformer for ordinal, numeric, and categorical features.

    Parameters
    ----------
    X_sample : pd.DataFrame
        Sample DataFrame containing engineered columns (e.g. ``engineer_features(X_train)``).
    scale_numeric : bool, default True
        Whether to apply ``StandardScaler`` to ordinal and numeric branches
        (enabled for linear models, disabled for tree-based models).
    """
    ordinal_features, numeric_features, categorical_features = get_feature_groups(
        X_sample
    )

    ordinal_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        ordinal_steps.append(("scaler", StandardScaler()))
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("ordinal", Pipeline(ordinal_steps), ordinal_features),
            ("numeric", Pipeline(numeric_steps), numeric_features),
            ("categorical", Pipeline(categorical_steps), categorical_features),
        ],
        remainder="drop",
    )
