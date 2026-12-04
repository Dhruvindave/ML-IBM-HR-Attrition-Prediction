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

DROP_COLUMNS = [
    "AttritionNumeric",
    "IncomeBucket",
    "DistanceGroup",
    "TenureGroup",
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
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

AGE_BINS = [17, 29, 39, 49, 60]
AGE_LABELS = ["<30", "30-39", "40-49", "50+"]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create modeling features from raw IBM HR Attrition records.

    The input DataFrame is never modified in place, and the transform is
    safe on both raw records and already-engineered feature frames.
    """
    features = data.copy()

    # 1. Remove identifiers, constants, and EDA-only derived columns
    features = features.drop(columns=DROP_COLUMNS, errors="ignore")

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
