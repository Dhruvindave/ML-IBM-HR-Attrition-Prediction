# Feature Selection and Data Prioritization

## 1. Purpose

This document describes the feature-selection process applied to the IBM HR Analytics Employee Attrition dataset. The objective is to identify and retain features that provide meaningful information for predicting employee attrition while eliminating irrelevant, redundant, or mathematically dependent variables.

Feature selection was conducted in two sequential levels:

1. **Level 1 — Raw Feature Selection:** Evaluate the original dataset features before feature engineering.
2. **Level 2 — Engineered Feature Selection:** Evaluate newly engineered features to determine whether they provide additional predictive information beyond the selected raw features.

The experiments and supporting analysis are maintained in `main.ipynb`. The final selection decisions are implemented in `src/features.py` and consumed by the reproducible training pipeline.

## 2. Dataset and Evaluation Scope

The IBM HR Analytics dataset contains 1,470 employee records and 35 columns, comprising 34 candidate predictors and one target variable (`Attrition`).

The target variable is imbalanced, with approximately 16.12% of employees belonging to the attrition class.

To prevent information leakage, feature-selection experiments involving target associations, correlations, VIF, and comparative model performance were conducted using the training partition.

| Parameter | Value |
|---|---:|
| Total observations | 1,470 |
| Original predictors | 34 |
| Target variable | Attrition |
| Training observations | 1,176 |
| Testing observations | 294 |
| Train-test split | 80:20 |
| Random state | 42 |

The held-out test partition was excluded from feature-selection decisions and reserved for final model evaluation.

## 3. Feature Selection Methodology

Feature selection was not based on a single statistical measure or feature-importance ranking. Multiple evaluation techniques were considered to understand the relevance, redundancy, and predictive contribution of individual features.

The selection process considered:

- **Data quality:** Missing values, unique-value counts, constant features, and identifier-like variables.
- **Statistical association:** Relationships between individual predictors and the target variable using suitable statistical tests.
- **Multicollinearity:** Correlation analysis and Variance Inflation Factor (VIF) to identify redundant information.
- **Domain relevance:** Whether a feature represents a meaningful employee, job, compensation, satisfaction, or work-history attribute.
- **Predictive contribution:** Comparative cross-validation experiments to assess whether retaining or removing a feature affects model performance.

Statistical association was not interpreted as evidence of causation. Similarly, a feature's predictive contribution was evaluated in the context of the modelling objective rather than treated as proof of a causal relationship with attrition.

---

## 4. Level 1 — Raw Feature Selection

### 4.1 Objective

The first level evaluated all 34 original predictors before introducing engineered features.

The objective was to identify features that were:

- Structurally non-informative.
- Irrelevant or weakly associated with the target.
- Redundant with other predictors.
- Meaningful from a business and predictive perspective.

Following the analysis, 26 raw features were retained and 8 were excluded.

### 4.2 Removed Raw Features

The following features were excluded from the original dataset.

| Feature | Decision | Reason |
|---|---|---|
| `EmployeeCount` | Removed | Constant value across all observations, providing no predictive information. |
| `StandardHours` | Removed | Constant value of 80 across all observations. |
| `Over18` | Removed | Constant value of Y across all observations. |
| `EmployeeNumber` | Removed | Unique employee identifier with no meaningful generalization value. |
| `DailyRate` | Removed | Dataset-specific rate variable without sufficient predictive relevance in the selection analysis. |
| `HourlyRate` | Removed | No meaningful target association in the training data (Mann–Whitney p = 0.515; Spearman ρ = -0.019). |
| `MonthlyRate` | Removed | No meaningful target association in the training data (Mann–Whitney p = 0.451; Spearman ρ = +0.022). |
| `PerformanceRating` | Removed | Near-constant distribution, no detected target association (Mann–Whitney p = 0.809), and substantial correlation with `PercentSalaryHike` (r = 0.774). |

The first four exclusions were based on structural properties of the dataset. The remaining exclusions were based on statistical relevance, variability, and redundancy.

### 4.3 Retained Raw Features

The following 26 original predictors were retained for subsequent feature engineering and modelling.

| Feature | Selection rationale |
|---|---|
| `Age` | Demonstrated a negative association with attrition (Spearman ρ = -0.195). Also supports age-group and interaction features. |
| `BusinessTravel` | Demonstrated meaningful differences in attrition across travel categories (Cramér's V = 0.137, p < 0.0001). |
| `Department` | Provides organizational context. Retained despite substantial overlap with `JobRole` because it represents a different organizational level and its removal slightly reduced cross-validation performance. |
| `DistanceFromHome` | Demonstrated a positive association with attrition (Spearman ρ = +0.091, p = 0.002). |
| `Education` | Retained as a baseline employee qualification attribute with low multicollinearity (VIF = 1.06). |
| `EducationField` | Captures differences in educational backgrounds (Cramér's V = 0.112, p = 0.012). |
| `EnvironmentSatisfaction` | Provides an independent ordinal satisfaction signal (Spearman ρ = -0.107, p = 0.0003). |
| `Gender` | Retained for further predictive and fairness assessment rather than relying exclusively on marginal statistical association. |
| `JobInvolvement` | Captures employee involvement and demonstrated a negative association with attrition (Spearman ρ = -0.109, p = 0.0002). |
| `JobLevel` | Strong association with attrition (Mann–Whitney p < 0.0001). Represents organizational grade. |
| `JobRole` | Demonstrated a strong categorical association with attrition (Cramér's V = 0.269, p < 0.0001). |
| `JobSatisfaction` | Provides an independent ordinal satisfaction measure (Spearman ρ = -0.104, p = 0.0004). |
| `MaritalStatus` | Demonstrated a meaningful categorical association (Cramér's V = 0.173). Also required for the `SingleWithOverTime` interaction. |
| `MonthlyIncome` | Strong association with attrition (Mann–Whitney p < 0.0001). Captures continuous compensation differences. |
| `NumCompaniesWorked` | Represents previous employment mobility and work-history patterns. |
| `OverTime` | One of the stronger categorical attrition signals (Cramér's V = 0.212, p < 0.0001). Also supports interaction features. |
| `PercentSalaryHike` | Retained as a continuous compensation-growth measure, particularly after excluding the redundant `PerformanceRating` variable. |
| `RelationshipSatisfaction` | Represents a distinct employee satisfaction dimension. |
| `StockOptionLevel` | Demonstrated a negative association with attrition (Spearman ρ = -0.173, p < 0.0001). |
| `TotalWorkingYears` | Strong numerical association with attrition (Spearman ρ = -0.207). Also supports the engineered-feature evaluation. |
| `TrainingTimesLastYear` | Retained as an HR development and training measure. |
| `WorkLifeBalance` | Demonstrated a negative association with attrition (Spearman ρ = -0.070, p = 0.017). |
| `YearsAtCompany` | Captures organizational tenure and supports tenure-derived features. |
| `YearsInCurrentRole` | Captures role tenure and supports `RoleTenureRatio`. |
| `YearsSinceLastPromotion` | Captures promotion stagnation and supports `PromotionGapRatio`. |
| `YearsWithCurrManager` | Captures manager continuity and supports `ManagerTenureRatio`. |

### 4.4 Handling Correlated Features

High correlation was treated as an indication of potential redundancy rather than an automatic reason for exclusion.

Two notable examples were investigated:

**JobLevel and MonthlyIncome**

These variables demonstrated a strong positive correlation (r = 0.947).

Although their information overlaps, they represent different business concepts:

- `JobLevel` represents organizational seniority.
- `MonthlyIncome` represents actual compensation.

Both were retained because compensation can vary within organizational levels, and each may contribute additional predictive information.

**Department and JobRole**

These categorical variables demonstrated substantial association (Cramér's V = 0.945).

However:

- `Department` represents the broader organizational structure.
- `JobRole` represents the employee's specific occupational position.

Both were retained because they provide different levels of organizational information. The comparative cross-validation analysis also indicated a slight performance reduction when `Department` was removed.

### 4.5 Level 1 Outcome

| Metric | Count |
|---|---:|
| Original predictors | 34 |
| Removed predictors | 8 |
| Retained predictors | 26 |

The resulting 26 raw features form the input for feature engineering and the second level of feature selection.

---

## 5. Feature Engineering

After completing raw feature selection, additional variables were generated to capture relationships and patterns that might not be adequately represented by the original predictors.

Eight engineered features were evaluated.

| Feature | Intended information |
|---|---|
| `YearsBeforeCurrentCompany` | Work experience accumulated before joining the current organization. |
| `RoleTenureRatio` | Relative time spent in the current role compared with organizational tenure. |
| `ManagerTenureRatio` | Relative duration of the current manager relationship compared with organizational tenure. |
| `PromotionGapRatio` | Relative promotion delay in the context of current-role tenure. |
| `AgeGroup` | Captures potential non-linear age-related attrition patterns. |
| `YoungWithOverTime` | Interaction between employees under 30 and overtime. |
| `SingleWithOverTime` | Interaction between single marital status and overtime. |
| `YoungSingleWithOverTime` | Combined interaction between younger age, single marital status, and overtime. |

These variables were subsequently evaluated in Level 2.

---

## 6. Level 2 — Engineered Feature Selection

### 6.1 Objective

The second level evaluated whether engineered features provided meaningful additional information beyond the 26 selected raw predictors.

The evaluation considered:

- Redundancy with original predictors.
- Statistical association with attrition.
- Multicollinearity introduced by feature engineering.
- Incremental predictive contribution through comparative cross-validation.

The objective was not to retain every engineered feature automatically, but to justify its inclusion based on the available evidence.

### 6.2 Removed Engineered Feature

| Feature | Decision | Reason |
|---|---|---|
| `YearsBeforeCurrentCompany` | Removed | Exact mathematical dependency on `TotalWorkingYears` and `YearsAtCompany`. |

The feature was calculated as:

`YearsBeforeCurrentCompany = TotalWorkingYears - YearsAtCompany`

Consequently, it did not introduce new information beyond the original predictors.

The mathematical dependency was confirmed through an exact identity check, with zero maximum error. Including this feature introduced perfect multicollinearity (R² = 1.0 and infinite VIF).

It was therefore excluded to eliminate redundant information.

### 6.3 Retained Engineered Features

| Feature | Decision | Evidence and rationale |
|---|---|---|
| `RoleTenureRatio` | Retained | Demonstrated a negative association with attrition (r = -0.139, p = 0.00022). Removing the tenure-ratio group reduced Logistic Regression CV PR-AUC from 0.6740 to 0.6480. |
| `ManagerTenureRatio` | Retained | Demonstrated a negative association with attrition (r = -0.150, p = 0.00014). Captures manager continuity relative to organizational tenure. |
| `PromotionGapRatio` | Retained | Although its linear association was weak (p = 0.483), removing it reduced Random Forest CV ROC-AUC from 0.8115 to 0.7998, indicating potential value for non-linear modelling. |
| `AgeGroup` | Retained | Captured a non-linear, U-shaped age pattern, with higher attrition patterns among employees under 30 and those aged 50+ (Cramér's V = 0.192, p = 2.2 × 10⁻⁹). |
| `YoungWithOverTime` | Retained | Captured the interaction between early-career status and overtime (r = +0.264, p = 1.6 × 10⁻¹⁹). |
| `SingleWithOverTime` | Retained | Captured the interaction between single marital status and overtime (r = +0.267, p = 5.7 × 10⁻²⁰). |
| `YoungSingleWithOverTime` | Retained | Represented a three-way interaction with an observed attrition rate of 67.5% in the identified cohort (r = +0.237, p = 4.9 × 10⁻¹⁶). |

### 6.4 Comparative Cross-Validation Analysis

Comparative experiments were conducted using stratified 5-fold cross-validation on the training partition.

The objective was to understand the incremental contribution of engineered features to different model families.

| Feature configuration | Features | LR ROC-AUC | LR PR-AUC | RF ROC-AUC | RF PR-AUC |
|---|---:|---:|---:|---:|---:|
| Before Level 2 | 34 | 0.8499 | 0.6729 | 0.8155 | 0.5619 |
| Final Level 2 | 33 | 0.8501 | 0.6740 | 0.8115 | 0.5670 |
| Without PromotionGapRatio | 32 | 0.8504 | 0.6726 | 0.7998 | 0.5592 |
| Without all three tenure ratios | 30 | 0.8443 | 0.6480 | 0.8206 | 0.5903 |
| Without AgeGroup | 32 | 0.8491 | 0.6731 | 0.8103 | 0.5628 |

**Key observations:**

1. Removing `YearsBeforeCurrentCompany` did not materially harm performance. The feature was excluded because it duplicated information already present in the raw predictors.
2. Removing `PromotionGapRatio` reduced Random Forest ROC-AUC from 0.8115 to 0.7998, supporting its retention for tree-based modelling.
3. Removing all three tenure ratios reduced Logistic Regression PR-AUC from 0.6740 to 0.6480, suggesting that these features provide useful information for the linear model.
4. Removing `AgeGroup` produced relatively small metric changes. Its retention was primarily supported by the observed non-linear age pattern and statistical association.

The results also demonstrate that feature usefulness is model-dependent. A feature may contribute differently across model families and evaluation metrics.

### 6.5 Multicollinearity After Level 2

After removing `YearsBeforeCurrentCompany`, the exact linear dependency was eliminated.

However, some high VIF values remained among conceptually related predictors.

| Feature | VIF |
|---|---:|
| `JobLevel` | 10.712 |
| `MonthlyIncome` | 10.275 |
| `YearsWithCurrManager` | 7.131 |
| `YearsInCurrentRole` | 6.339 |
| `YearsAtCompany` | 6.228 |
| `TotalWorkingYears` | 4.918 |
| `YearsSinceLastPromotion` | 4.227 |
| `RoleTenureRatio` | 3.579 |
| `ManagerTenureRatio` | 3.544 |
| `PromotionGapRatio` | 3.100 |

The remaining multicollinearity was evaluated in the context of feature relevance and business meaning.

Variables were not automatically removed solely because their VIF exceeded a conventional threshold. In particular, job level and income represent distinct concepts, while the tenure variables capture different aspects of employee history.

---

## 7. Final Selected Feature Set

The final model input consists of **33 features: 26 raw predictors and 7 engineered predictors**.

### 7.1 Final Raw Features

```python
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
```

### 7.2 Final Engineered Features

```python
FINAL_ENGINEERED_FEATURES = [
    "RoleTenureRatio",
    "ManagerTenureRatio",
    "PromotionGapRatio",
    "AgeGroup",
    "YoungWithOverTime",
    "SingleWithOverTime",
    "YoungSingleWithOverTime",
]
```

### 7.3 Final Selection Summary

| Selection stage | Candidate features | Removed | Retained |
|---|---:|---:|---:|
| Level 1 — Raw selection | 34 | 8 | 26 |
| Level 2 — Engineered selection | 8 | 1 | 7 |
| Final feature set | 34 combined candidates | 1 engineered feature | 33 |

The final 33-feature set represents the outcome of the two-level selection process and serves as the feature contract for downstream modelling.

---

## 8. Implementation Consistency

The final selection decisions are implemented in `src/features.py`.

The module maintains the selected raw and engineered feature lists and applies the corresponding feature-engineering operations through `engineer_features()`.

The notebook also provides consistency checks to ensure that the experimental results and implementation remain aligned.

The expected consistency conditions are:

- Level 1 retained raw features match `FINAL_RAW_FEATURES`.
- Level 2 retained engineered features match `FINAL_ENGINEERED_FEATURES`.
- The combined final feature set matches `FINAL_SELECTED_FEATURES`.
- The output of `engineer_features()` matches the expected final feature structure.

The training pipeline consumes these finalized decisions rather than repeating the exploratory feature-selection experiments.

This separation keeps experimentation and implementation independent while ensuring that the final pipeline reproduces the decisions documented in the notebook.

---

## 9. Limitations and Considerations

### 9.1 Dataset Generalizability

The IBM HR Analytics dataset is a synthetic, cross-sectional dataset. Its observed patterns may not represent real organizational workforce dynamics.

The selected features and their relationships should therefore not be assumed to generalize directly to other organizations.

### 9.2 Association Does Not Imply Causation

Statistical associations and model performance do not establish causal relationships.

The selected features indicate potentially useful predictive information, not necessarily factors that cause employees to leave an organization.

### 9.3 Fairness and Sensitive Attributes

Features such as `Age`, `Gender`, and `MaritalStatus` were retained for analytical evaluation and, in some cases, feature construction.

Their inclusion requires additional consideration before real-world deployment, including:

- Subgroup performance analysis.
- Fairness and disparate-impact assessment.
- Review of applicable employment and privacy requirements.
- Evaluation of whether sensitive attributes should be excluded or restricted in the intended application.

### 9.4 Feature Selection Stability

The selection decisions are based on the available dataset and training-partition experiments.

Their stability should be reassessed using independent datasets and representative workforce populations.

### 9.5 Model-Specific Feature Contribution

The contribution of a feature may vary across model families.

A feature that improves Logistic Regression may not necessarily improve Random Forest performance, and vice versa.

Feature-selection conclusions should therefore be interpreted in the context of the modelling objective and evaluation metrics.

This project is intended for educational and analytical purposes. The resulting model should not be used as an automated employment decision system.

---

## 10. Conclusion

The two-level feature-selection process reduced the original 34 predictors to 26 retained raw features and evaluated eight engineered features, excluding one mathematically redundant variable.

The resulting model input contains 33 features.

The final decisions were informed by data-quality checks, statistical associations, multicollinearity diagnostics, domain relevance, and comparative cross-validation experiments.

By separating raw and engineered feature selection, the process