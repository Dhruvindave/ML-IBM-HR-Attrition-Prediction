# Data Analysis — Employee Attrition

## 1. Objective

Exploratory Data Analysis (EDA) was performed to understand employee attrition patterns, investigate relationships between employee attributes and attrition, and identify potentially relevant factors for predictive modeling.

The analysis includes:
- Descriptive analysis of demographic, organizational, compensation, and work-related attributes.
- Investigation of relationships between individual features and attrition.
- Inferential statistical tests to evaluate observed associations.
- Multicollinearity analysis to identify overlapping information among numerical predictors.

## 2. Dataset Overview

The analysis uses the IBM HR Analytics Employee Attrition dataset.

| Property | Value |
|---|---:|
| Total observations | 1,470 |
| Total columns | 35 |
| Employees who left | 237 |
| Employees who stayed | 1,233 |
| Overall attrition rate | 16.1% |

The dataset contains employee demographics, job information, compensation, work conditions, satisfaction ratings, and tenure-related attributes (26 integer columns and 9 string/categorical columns; 0 missing values and 0 duplicate rows).

> **Provenance & Licensing Note:** This local copy (`src/data/employee_attrition.csv`) is a redistributed synthetic IBM Watson Analytics sample dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). Because the original IBM Watson Analytics Community page is retired, primary IBM license terms remain unverified, while public mirrors ([Kaggle](https://www.kaggle.com/datasets/pavansubhash/ibm-hr-analytics-employee-attrition-performance), [IBM/employee-attrition-aif360](https://github.com/IBM/employee-attrition-aif360)) list the CSV under ODbL/DbCL. See [docs/problem_specification.md](problem_specification.md#82-dataset-provenance-attribution-and-licensing) for full provenance, data relevance, and generalization boundaries.

## 3. Descriptive Analysis

### 3.1 Demographic Patterns

**Age**

Younger employees exhibit higher attrition rates compared with older employees. Age also demonstrates a negative association with attrition.

**Marital Status**

Single employees exhibit higher attrition rates compared with married employees.

**Business interpretation:** These patterns suggest that employee demographics may be associated with different retention outcomes. They should be treated as descriptive associations rather than causal explanations.

### 3.2 Job and Organizational Factors

**OverTime**

Employees working overtime exhibit substantially higher attrition rates than employees who do not work overtime.

**Business interpretation:** Extended working hours may indicate workload pressure or insufficient work-life balance. Organizations can investigate workload distribution and overtime practices.

**Business Travel**

Employees who travel frequently exhibit higher attrition patterns than employees who travel rarely or do not travel.

**Job Role and Department**

Attrition patterns vary across job roles and departments. Certain roles, particularly Sales Representatives and Laboratory Technicians, show elevated attrition patterns.

**Business interpretation:** Retention challenges may differ across organizational functions. Role-specific working conditions, workload, and career progression warrant further investigation.

### 3.3 Compensation and Career Progression

**Monthly Income**

Monthly income demonstrates a negative association with attrition. Employees in lower income ranges generally exhibit higher attrition patterns.

**Tenure and Career Experience**

Age, TotalWorkingYears, YearsAtCompany, and other tenure-related variables demonstrate negative associations with attrition.

**Business interpretation:** Compensation competitiveness, career development, and organizational tenure may be relevant areas for retention analysis.

### 3.4 Work Environment and Satisfaction

The analysis also examines job satisfaction, environment satisfaction, relationship satisfaction, job involvement, and work-life balance.

These attributes provide additional context for understanding employee experiences and potential retention challenges.

## 4. Inferential Statistical Analysis

Inferential statistical tests were added to evaluate whether the patterns observed during descriptive EDA have statistical support.

The analysis covers seven non-constant categorical features and fourteen numerical features.

### 4.1 Chi-Square Tests and Cramér's V

Chi-square tests of independence were performed to evaluate associations between categorical features and attrition.

Bias-corrected Cramér's V was calculated to measure association strength independently of statistical significance.

| Feature | Cramér's V (corrected) | Association strength | Result |
|---|---:|---|---|
| OverTime | 0.2448 | Moderate | Significant |
| JobRole | 0.2307 | Moderate | Significant |
| MaritalStatus | 0.1734 | Weak | Significant |
| BusinessTravel | 0.1229 | Weak | Significant |
| EducationField | 0.0866 | Negligible | Significant |
| Department | 0.0774 | Negligible | Significant |
| Gender | 0.0137 | Negligible | Not significant |

**Key observations:**

- OverTime and JobRole demonstrate the strongest categorical associations with attrition.
- MaritalStatus and BusinessTravel show weaker associations.
- Department and EducationField are statistically significant but have negligible association strengths.
- Gender does not demonstrate a statistically significant association.

The expected-frequency diagnostics were also examined. EducationField had 8.33% of expected cell frequencies below five, with a minimum expected frequency of 4.35, satisfying the commonly used Cochran guideline.

### 4.2 Mann-Whitney U Tests

Two-sided Mann-Whitney U tests were performed to compare numerical feature distributions between employees who left and employees who stayed.

Rank-biserial correlation was used to quantify the direction and magnitude of distributional differences.

Selected results:

| Feature | Rank-biserial correlation |
|---|---:|
| TotalWorkingYears | -0.3117 |
| MonthlyIncome | -0.3113 |
| YearsAtCompany | -0.2979 |
| YearsInCurrentRole | -0.2799 |
| YearsWithCurrManager | -0.2720 |
| Age | -0.2686 |
| DailyRate | -0.0894 |

**Key observations:**

- TotalWorkingYears and MonthlyIncome show some of the largest distributional differences between attrition groups.
- Organizational and role-related tenure variables also demonstrate notable differences.
- Negative rank-biserial values indicate that employees who left generally have lower values for these features than employees who stayed, given the implemented group ordering.

Mann-Whitney U evaluates differences in distributions and stochastic ordering. A statistically significant result does not necessarily establish a difference in medians.

For example, YearsSinceLastPromotion has identical group medians of 1.0 despite having a raw p-value of 0.0412.

### 4.3 Multiple-Testing Correction

Benjamini-Hochberg False Discovery Rate (FDR) correction was applied across the complete family of 21 hypothesis tests:

- Seven categorical feature tests.
- Fourteen numerical feature tests.

The significance threshold was set to FDR = 0.05.

| Result | Number of tests |
|---|---:|
| Tests with raw p-value below 0.05 | 16 |
| Tests significant after BH correction | 14 |
| Total hypothesis tests | 21 |

Two tests lost statistical significance after correction:

- YearsSinceLastPromotion: raw p = 0.0412, adjusted p = 0.0577.
- TrainingTimesLastYear: raw p = 0.0473, adjusted p = 0.0621.

DailyRate remained statistically significant after correction, with an adjusted p-value of 0.0435, despite having a relatively small rank-biserial effect size of -0.0894.

**Interpretation:** Multiple-testing correction reduces the likelihood of identifying false-positive findings when conducting numerous statistical tests. Statistical significance should still be considered alongside effect size and business relevance.

## 5. Correlation and Multicollinearity Analysis

Correlation analysis identified relationships among numerical employee attributes.

Notable observations include:

- YearsAtCompany is strongly correlated with YearsInCurrentRole and YearsWithCurrManager.
- MonthlyIncome has a moderate positive correlation with TotalWorkingYears.
- Several tenure-related variables contain overlapping information.

### 5.1 Variance Inflation Factor (VIF)

VIF was calculated using the fourteen numerical predictor features to assess multicollinearity.

The target and identifier columns were excluded, and an intercept was included in the regression calculations.

Selected results:

| Feature | VIF |
|---|---:|
| TotalWorkingYears | 4.646 |
| YearsAtCompany | 4.564 |
| YearsWithCurrManager | 2.748 |
| YearsInCurrentRole | 2.685 |
| MonthlyIncome | 2.529 |
| Age | 1.990 |
| YearsSinceLastPromotion | 1.669 |

All fourteen numerical predictors have VIF values below 5.

**Interpretation:** The results indicate some overlap among tenure-related predictors, but none exceed the commonly used VIF threshold of 5. Multicollinearity should still be considered when interpreting individual predictor contributions.

VIF measures linear relationships among predictors, not their association with attrition.

## 6. Combined Factor Analysis

The analysis also investigated combinations of employee attributes to identify segments with elevated attrition rates.

| Employee segment | Attrition rate | Sample size |
|---|---:|---:|
| Single, under 30, working overtime | 67.5% | 40 |
| Sales Representatives working overtime | 66.7% | 24 |
| Employees under 30 working overtime | 53.2% | 94 |
| Laboratory Technicians working overtime | 50.0% | 62 |
| Single employees working overtime | 49.6% | 131 |
| Overall dataset | 16.1% | 1,470 |

**Key observations:**

- Younger employees working overtime exhibit elevated attrition rates.
- Overtime is associated with higher attrition across multiple employee segments.
- Certain job roles exhibit particularly elevated attrition when combined with overtime.
- Combined-factor analysis reveals patterns that may not be apparent when examining individual features independently.

**Business interpretation:** These patterns suggest that retention challenges may involve overlapping workplace and employee characteristics. Organizations can investigate workload distribution, role-specific working conditions, and employee engagement.

These segment rates are descriptive observations and should not be interpreted as causal effects or individual employee risk estimates.

## 7. Overall Business Implications

The analysis highlights several areas that organizations may investigate when developing employee retention strategies.

| Area | Analytical observation | Potential business consideration |
|---|---|---|
| Workload | Strong categorical association between overtime and attrition | Review workload distribution and overtime practices |
| Job roles | Moderate association between job role and attrition | Investigate role-specific retention challenges |
| Career progression | Lower tenure values are associated with attrition | Strengthen onboarding and career development |
| Compensation | Monthly income shows a notable distributional difference | Evaluate compensation competitiveness |
| Employee experience | Satisfaction-related attributes provide additional context | Monitor employee experience and workplace conditions |

These considerations represent potential areas for organizational investigation, not proven interventions.

## 8. Analytical Limitations

- The dataset represents a static employee snapshot and does not provide detailed employee entry and exit timelines.
- It does not distinguish voluntary resignation from involuntary termination.
- Statistical tests identify associations and distributional differences, not causal relationships.
- Multiple hypothesis testing requires correction to reduce false discoveries.
- Some employee interaction segments have relatively small sample sizes, making their observed attrition rates less stable.
- The dataset represents IBM HR Analytics data. Findings cannot be directly generalized to Michelin or another organization without organization-specific validation.
- VIF evaluates linear multicollinearity among numerical predictors and does not capture every possible dependency.

## 9. Conclusion

The exploratory and inferential analyses indicate that employee attrition is associated with multiple demographic, organizational, compensation, and work-related attributes.

OverTime and JobRole demonstrate the strongest categorical associations. Numerical comparisons highlight differences in employee age, income, and tenure between attrition groups. Multiple-testing correction retains statistical significance for fourteen of the twenty-one evaluated hypotheses.

Multicollinearity analysis identifies overlapping information among tenure-related variables, although all numerical predictors remain below VIF = 5.

Together, these findings provide an analytical foundation for feature selection, feature engineering, and predictive modeling.

The subsequent modeling stage evaluates how effectively these patterns can be used to distinguish employees with different attrition outcomes.