"""Shared pytest fixtures for the IBM HR Attrition Prediction test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import (
    TARGET_COLUMN,
    build_preprocessor,
    engineer_features,
    make_feature_transformer,
)


def make_synthetic_dataset(n_rows: int = 50, seed: int = 42, include_target: bool = True) -> pd.DataFrame:
    """Create a deterministic synthetic IBM HR dataset matching the raw CSV schema."""
    rng = np.random.default_rng(seed)

    ages = np.array([18, 25, 29, 30, 36, 40, 49, 55, 60, 24] * ((n_rows // 10) + 1))[:n_rows]
    years_at_company = np.array([0, 2, 5, 10, 8, 12, 0, 15, 20, 1] * ((n_rows // 10) + 1))[:n_rows]
    total_working_years = years_at_company + np.array([0, 3, 2, 5, 4, 8, 2, 10, 12, 2] * ((n_rows // 10) + 1))[:n_rows]
    years_in_role = np.minimum(years_at_company, np.array([0, 1, 3, 4, 5, 7, 0, 8, 10, 1] * ((n_rows // 10) + 1))[:n_rows])
    years_with_mgr = np.minimum(years_at_company, np.array([0, 2, 2, 5, 3, 6, 0, 7, 9, 0] * ((n_rows // 10) + 1))[:n_rows])
    years_since_promo = np.minimum(years_at_company, np.array([0, 0, 1, 2, 3, 4, 0, 5, 6, 1] * ((n_rows // 10) + 1))[:n_rows])

    business_travel = np.resize(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n_rows)
    departments = np.resize(["Sales", "Research & Development", "Human Resources"], n_rows)
    education_fields = np.resize(
        ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"],
        n_rows,
    )
    genders = np.resize(["Female", "Male"], n_rows)
    job_roles = np.resize(
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources",
        ],
        n_rows,
    )
    marital_statuses = np.resize(["Single", "Married", "Divorced"], n_rows)
    overtime = np.resize(["Yes", "No", "Yes", "No", "No"], n_rows)

    df = pd.DataFrame(
        {
            "Age": ages,
            "BusinessTravel": business_travel,
            "DailyRate": rng.integers(100, 1500, size=n_rows),
            "Department": departments,
            "DistanceFromHome": rng.integers(1, 30, size=n_rows),
            "Education": rng.integers(1, 6, size=n_rows),
            "EducationField": education_fields,
            "EmployeeCount": np.ones(n_rows, dtype=int),
            "EmployeeNumber": np.arange(1, n_rows + 1),
            "EnvironmentSatisfaction": rng.integers(1, 5, size=n_rows),
            "Gender": genders,
            "HourlyRate": rng.integers(30, 101, size=n_rows),
            "JobInvolvement": rng.integers(1, 5, size=n_rows),
            "JobLevel": rng.integers(1, 6, size=n_rows),
            "JobRole": job_roles,
            "JobSatisfaction": rng.integers(1, 5, size=n_rows),
            "MaritalStatus": marital_statuses,
            "MonthlyIncome": rng.integers(2000, 19000, size=n_rows),
            "MonthlyRate": rng.integers(2000, 27000, size=n_rows),
            "NumCompaniesWorked": rng.integers(0, 10, size=n_rows),
            "Over18": ["Y"] * n_rows,
            "OverTime": overtime,
            "PercentSalaryHike": rng.integers(11, 26, size=n_rows),
            "PerformanceRating": rng.choice([3, 4], size=n_rows),
            "RelationshipSatisfaction": rng.integers(1, 5, size=n_rows),
            "StandardHours": np.full(n_rows, 80, dtype=int),
            "StockOptionLevel": rng.integers(0, 4, size=n_rows),
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": rng.integers(0, 7, size=n_rows),
            "WorkLifeBalance": rng.integers(1, 5, size=n_rows),
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_role,
            "YearsSinceLastPromotion": years_since_promo,
            "YearsWithCurrManager": years_with_mgr,
        }
    )

    if include_target:
        # Realistic synthetic signal so models learn stable probabilities across CV folds
        risk_signal = (
            (df["OverTime"] == "Yes").astype(int) * 2
            + (df["Age"] < 30).astype(int)
            + (df["MaritalStatus"] == "Single").astype(int)
            + (df["YearsAtCompany"] == 0).astype(int)
        )
        # Ensure enough positives (~30%) for 5-fold stratified CV on small n_rows
        attrition = np.where(risk_signal >= 3, "Yes", "No")
        # Guarantee at least 15 positives if n_rows == 50
        if (attrition == "Yes").sum() < max(10, n_rows // 4):
            top_idx = np.argsort(-risk_signal, kind="mergesort")[: max(10, n_rows // 3)]
            attrition = np.array(["No"] * n_rows, dtype=object)
            attrition[top_idx] = "Yes"
        df[TARGET_COLUMN] = attrition

    return df


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Small raw feature DataFrame with explicit edge cases (zero tenure, age bins, interactions)."""
    return pd.DataFrame(
        [
            {
                # Row 0: Zero-tenure new hire, <30, Single, OverTime=Yes -> all 3 interactions = 1
                "Age": 25,
                "BusinessTravel": "Travel_Frequently",
                "DailyRate": 800,
                "Department": "Sales",
                "DistanceFromHome": 5,
                "Education": 3,
                "EducationField": "Life Sciences",
                "EmployeeCount": 1,
                "EmployeeNumber": 101,
                "EnvironmentSatisfaction": 2,
                "Gender": "Male",
                "HourlyRate": 65,
                "JobInvolvement": 3,
                "JobLevel": 1,
                "JobRole": "Sales Representative",
                "JobSatisfaction": 2,
                "MaritalStatus": "Single",
                "MonthlyIncome": 2500,
                "MonthlyRate": 14000,
                "NumCompaniesWorked": 1,
                "Over18": "Y",
                "OverTime": "Yes",
                "PercentSalaryHike": 12,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 3,
                "StandardHours": 80,
                "StockOptionLevel": 0,
                "TotalWorkingYears": 3,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 2,
                "YearsAtCompany": 0,
                "YearsInCurrentRole": 0,
                "YearsSinceLastPromotion": 0,
                "YearsWithCurrManager": 0,
            },
            {
                # Row 1: Experienced employee, 30-39, Married, OverTime=Yes -> only Young/Single=0
                "Age": 35,
                "BusinessTravel": "Travel_Rarely",
                "DailyRate": 1100,
                "Department": "Research & Development",
                "DistanceFromHome": 10,
                "Education": 4,
                "EducationField": "Medical",
                "EmployeeCount": 1,
                "EmployeeNumber": 102,
                "EnvironmentSatisfaction": 4,
                "Gender": "Female",
                "HourlyRate": 75,
                "JobInvolvement": 3,
                "JobLevel": 3,
                "JobRole": "Research Scientist",
                "JobSatisfaction": 4,
                "MaritalStatus": "Married",
                "MonthlyIncome": 8500,
                "MonthlyRate": 18000,
                "NumCompaniesWorked": 2,
                "Over18": "Y",
                "OverTime": "Yes",
                "PercentSalaryHike": 15,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 4,
                "StandardHours": 80,
                "StockOptionLevel": 1,
                "TotalWorkingYears": 15,
                "TrainingTimesLastYear": 3,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 10,
                "YearsInCurrentRole": 4,
                "YearsSinceLastPromotion": 2,
                "YearsWithCurrManager": 5,
            },
            {
                # Row 2: 40-49, Single, OverTime=Yes -> SingleWithOverTime=1, Young*=0
                "Age": 45,
                "BusinessTravel": "Non-Travel",
                "DailyRate": 950,
                "Department": "Human Resources",
                "DistanceFromHome": 2,
                "Education": 2,
                "EducationField": "Human Resources",
                "EmployeeCount": 1,
                "EmployeeNumber": 103,
                "EnvironmentSatisfaction": 3,
                "Gender": "Female",
                "HourlyRate": 50,
                "JobInvolvement": 2,
                "JobLevel": 2,
                "JobRole": "Human Resources",
                "JobSatisfaction": 3,
                "MaritalStatus": "Single",
                "MonthlyIncome": 5200,
                "MonthlyRate": 12000,
                "NumCompaniesWorked": 4,
                "Over18": "Y",
                "OverTime": "Yes",
                "PercentSalaryHike": 14,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 2,
                "StandardHours": 80,
                "StockOptionLevel": 0,
                "TotalWorkingYears": 18,
                "TrainingTimesLastYear": 4,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 8,
                "YearsInCurrentRole": 4,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 6,
            },
            {
                # Row 3: 50+, <30 false, Single=No (Divorced), OverTime=No -> all interactions = 0
                "Age": 55,
                "BusinessTravel": "Travel_Rarely",
                "DailyRate": 1250,
                "Department": "Research & Development",
                "DistanceFromHome": 15,
                "Education": 5,
                "EducationField": "Technical Degree",
                "EmployeeCount": 1,
                "EmployeeNumber": 104,
                "EnvironmentSatisfaction": 4,
                "Gender": "Male",
                "HourlyRate": 90,
                "JobInvolvement": 4,
                "JobLevel": 4,
                "JobRole": "Manager",
                "JobSatisfaction": 4,
                "MaritalStatus": "Divorced",
                "MonthlyIncome": 15000,
                "MonthlyRate": 22000,
                "NumCompaniesWorked": 3,
                "Over18": "Y",
                "OverTime": "No",
                "PercentSalaryHike": 18,
                "PerformanceRating": 4,
                "RelationshipSatisfaction": 3,
                "StandardHours": 80,
                "StockOptionLevel": 2,
                "TotalWorkingYears": 30,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 4,
                "YearsAtCompany": 20,
                "YearsInCurrentRole": 10,
                "YearsSinceLastPromotion": 5,
                "YearsWithCurrManager": 10,
            },
            {
                # Row 4: <30, Married, OverTime=Yes -> YoungWithOverTime=1, Single*=0
                "Age": 28,
                "BusinessTravel": "Travel_Rarely",
                "DailyRate": 700,
                "Department": "Sales",
                "DistanceFromHome": 8,
                "Education": 3,
                "EducationField": "Marketing",
                "EmployeeCount": 1,
                "EmployeeNumber": 105,
                "EnvironmentSatisfaction": 3,
                "Gender": "Female",
                "HourlyRate": 60,
                "JobInvolvement": 3,
                "JobLevel": 2,
                "JobRole": "Sales Executive",
                "JobSatisfaction": 3,
                "MaritalStatus": "Married",
                "MonthlyIncome": 4800,
                "MonthlyRate": 15000,
                "NumCompaniesWorked": 1,
                "Over18": "Y",
                "OverTime": "Yes",
                "PercentSalaryHike": 13,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 3,
                "StandardHours": 80,
                "StockOptionLevel": 1,
                "TotalWorkingYears": 6,
                "TrainingTimesLastYear": 3,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 4,
                "YearsInCurrentRole": 2,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 2,
            },
        ]
    )


@pytest.fixture
def synthetic_training_df() -> pd.DataFrame:
    """Deterministic 50-row synthetic IBM HR dataset including Attrition target."""
    return make_synthetic_dataset(n_rows=50, seed=42, include_target=True)


@pytest.fixture
def fitted_synthetic_pipeline(synthetic_training_df: pd.DataFrame) -> Pipeline:
    """Lightweight deterministic fitted sklearn Pipeline for inference/preprocessing tests."""
    X = synthetic_training_df.drop(columns=[TARGET_COLUMN])
    y = synthetic_training_df[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    X_eng = engineer_features(X)
    preprocessor = build_preprocessor(X_eng, scale_numeric=True)
    pipeline = Pipeline(
        [
            ("feature_engineering", make_feature_transformer()),
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture
def sample_ui_inputs() -> dict:
    """Minimal dictionary of employee inputs exposed by the Streamlit UI."""
    return {
        "Age": 32,
        "MonthlyIncome": 5400,
        "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development",
        "DistanceFromHome": 7,
        "JobLevel": 2,
        "JobRole": "Research Scientist",
        "JobSatisfaction": 3,
        "MaritalStatus": "Single",
        "NumCompaniesWorked": 2,
        "OverTime": "Yes",
        "WorkLifeBalance": 3,
        "EnvironmentSatisfaction": 3,
        "YearsAtCompany": 4,
        "YearsSinceLastPromotion": 1,
    }
