# Employee Attrition Analysis — Business Problem Specification

## Document purpose

This document formalizes the business context, analytical problem, machine-learning formulation, decision context, evaluation approach, data limitations, and responsible-use boundaries for the IBM HR Analytics Employee Attrition project.

**Project context:** This is an analytical project using a synthetic, cross-sectional dataset. It is not a Michelin workforce model, an operational HR system, or a validated prospective attrition-prediction service.

**Evidence labels used in this specification**
- **Fact:** Directly supported by the dataset or project implementation.
- **Assumption:** A working assumption needed to conduct the analysis, but not independently verified.
- **Proposal:** A suggested future business or operational approach, not a claim about an existing organization.

---

## 1. Business Context and Objective

### 1.1 Business Context

Employee attrition can create operational challenges for organizations. Employee departures may lead to additional recruitment and onboarding requirements, loss of organizational knowledge, increased workload for remaining employees, and potential disruptions to team continuity.

Understanding workforce characteristics and patterns associated with employee attrition can help organizations investigate these challenges and make more informed workforce-management decisions.

However, identifying patterns associated with attrition is not equivalent to establishing why an employee leaves or predicting when an employee will leave. Such conclusions require appropriate data, business context, and further validation.

**Dataset fact:** This project uses the IBM HR Analytics Employee Attrition dataset, a synthetic dataset containing 1,470 employee records and 35 columns. It is used as an analytical benchmark and does not represent Michelin's workforce or any other specific organization's employee population.

### 1.2 Project Objective

The primary objective is to analyze employee attributes associated with the observed attrition labels and develop an end-to-end machine-learning classification pipeline to distinguish employee records labeled `Attrition = Yes` from those labeled `Attrition = No`.

The project aims to:

- Explore workforce characteristics and identify patterns associated with observed attrition labels.
- Develop and evaluate classification models capable of distinguishing between the two attrition classes.
- Examine the trade-off between identifying positive attrition records and incorrectly flagging negative records.
- Evaluate classification thresholds in the context of different false-positive and false-negative trade-offs.
- Demonstrate how model outputs could be structured as analytical inputs to a responsible, human-reviewed workforce decision-support process.

### 1.3 Intended Business Value

The project explores how data-driven analysis could support a better understanding of employee attrition patterns and inform further investigation by relevant workforce stakeholders.

The intended value is to demonstrate a potential analytical approach—not to claim that the model reduces employee attrition, identifies employees who will leave, or establishes the causes of employee departures.

Any real-world use would require validation on representative organizational data, a clearly defined prediction horizon, an appropriate business-cost framework, fairness and privacy review, and stakeholder approval.

**Important limitation:** Since the dataset is a synthetic, cross-sectional snapshot without employee-level time or departure-type information, this project is currently a retrospective binary classification experiment. It does not establish a prospective attrition-risk prediction system.

---

## 2. Business Problem Definition

### 2.1 Problem Statement

Organizations need to understand workforce characteristics and patterns associated with employee attrition to investigate potential workforce-retention challenges.

However, workforce data may contain multiple employee attributes and overlapping patterns, making it difficult to identify which characteristics are associated with observed attrition outcomes through basic descriptive analysis alone.

This project addresses the following analytical business question:

> Can employee workforce data be used to identify patterns associated with observed attrition outcomes and distinguish employee records labeled as attrition cases from those labeled as non-attrition cases?

The objective is to evaluate whether machine learning can provide useful classification capabilities beyond descriptive analysis, while examining the limitations and potential risks of using such predictions in a workforce-management context.

### 2.2 Business Problem Decomposition

The problem is considered from three perspectives:

1. **Workforce understanding:** Identify employee characteristics and patterns associated with observed attrition labels through exploratory data analysis.
2. **Attrition classification:** Develop a classification model that estimates the likelihood of an employee record belonging to the `Attrition = Yes` class.
3. **Decision-support exploration:** Examine how classification outputs and different decision thresholds could inform further investigation, subject to human review and appropriate organizational validation.

### 2.3 Business Decision Context

In a potential organizational application, model outputs could be used as an additional analytical signal to help authorized workforce stakeholders identify patterns or employee groups that may warrant further investigation.

However, model predictions should not independently determine employee-related actions. Any intervention would require human judgment, relevant organizational context, and appropriate safeguards.

The project does not assume that every employee classified as `Attrition = Yes` requires a retention intervention, or that every employee classified as `Attrition = No` is unlikely to leave.

### 2.4 Problem Boundaries

**Within scope**
- Analysis of employee attributes associated with observed attrition labels.
- Binary classification of records into `Attrition = Yes` and `Attrition = No`.
- Evaluation of model performance, classification thresholds, and false-positive/false-negative trade-offs.
- Exploration of potential applications of classification outputs in a human-reviewed decision-support process.

**Outside scope**
- Predicting the exact date or timeframe of an employee's departure.
- Distinguishing voluntary resignation from involuntary termination, retirement, or other departure reasons.
- Establishing causal relationships between employee characteristics and attrition.
- Recommending or automatically executing employee-specific retention actions.
- Quantifying financial losses or retention benefits without organization-specific cost and outcome data.

**Boundary:** Given the limitations of the available synthetic, cross-sectional dataset, the problem addressed here is an employee-attrition classification experiment rather than a validated organizational workforce-retention solution.

---

## 3. ML Problem Formulation

### 3.1 Learning Task

This project is formulated as a **supervised binary classification problem**.

The model learns patterns from labeled employee records, using available employee attributes as input features and the observed `Attrition` column as the target variable.

The objective is to estimate whether an employee record belongs to one of two classes:

- `Yes`: The employee record is labeled as having attrition.
- `No`: The employee record is labeled as having no attrition.

Formally, the model learns a mapping:

\[
**f(X) = P(Y = 1 | X)**
\]

Where:
- \(X\) represents the employee attributes provided to the model.
- \(Y\) represents the binary attrition target.
- \(Y=1\) corresponds to `Attrition = Yes`.
- \(Y=0\) corresponds to `Attrition = No`.
- \(P(Y=1 \mid X)\) represents the model-estimated probability of the positive class, given the input features.

This probability represents the model's estimated likelihood of an employee record belonging to the observed positive class. It should not be interpreted as a calibrated probability of future employee departure.

### 3.2 Input Features

The dataset contains employee-related attributes that can broadly be grouped into the following categories:

| Feature category | Examples |
|---|---|
| Demographic attributes | Age, Gender, MaritalStatus |
| Job-related attributes | JobRole, JobLevel, Department, JobInvolvement |
| Compensation-related attributes | MonthlyIncome, PercentSalaryHike, StockOptionLevel |
| Experience and tenure | TotalWorkingYears, YearsAtCompany, YearsInCurrentRole |
| Work-related attributes | OverTime, BusinessTravel, DistanceFromHome |
| Satisfaction-related attributes | JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction |

These are examples of available dataset attributes, not a definitive list of features retained by the final model. The exact training feature set must be taken from the final preprocessing and model pipeline.

### 3.3 Target Variable

The target variable is `Attrition`, with values `Yes` and `No`. The positive class is `Yes` and the negative class is `No`.

The dataset does not establish whether a positive label represents voluntary resignation, involuntary termination, retirement, or another departure type.

### 3.4 Model Output

For an input employee record, the trained model produces a positive-class score:

\[
p_hat = P(Y = 1 | X)
\]

A classification threshold is applied to convert this score into a predicted class:

\[
Predicted Class =

- 1 (Yes), if `p_hat >= t`
- 0 (No), if `p_hat < t`
\]

where \(t\) is the selected classification threshold.

The default threshold of 0.50 is not necessarily optimal. Different thresholds change the balance between false negatives and false positives. Threshold selection is therefore treated as an evaluation and decision trade-off, not an inherent property of the model.

### 3.5 Learning and Evaluation Approach

The project follows a supervised-learning workflow:

1. Prepare the employee dataset and separate input features from the target.
2. Split the available data into training and testing subsets.
3. Apply preprocessing and feature transformations through a machine-learning pipeline.
4. Train and compare classification algorithms.
5. Perform cross-validation and hyperparameter optimization using training data.
6. Evaluate the selected model on held-out test data.
7. Examine classification thresholds and associated precision-recall trade-offs.

Evaluation may include ROC-AUC, PR-AUC, precision, recall, F1-score, confusion matrices, and probability calibration measures, depending on the final implemented evaluation pipeline.

The emphasis is not solely on overall accuracy. Since the positive attrition class is underrepresented, the ability to identify positive cases and the consequences of different classification errors are also important.

### 3.6 ML Problem Limitations

- The data is a synthetic, cross-sectional snapshot rather than a longitudinal employee history.
- No observation timestamps or employee exit dates are available.
- No explicit prediction horizon can be defined.
- The target does not distinguish voluntary and involuntary departures.
- The model identifies statistical associations in the available data; it does not establish causal relationships.
- Model performance on this dataset does not establish generalization to a real organization's workforce.

Consequently, the model is evaluated as a retrospective binary classification system. A prospective employee-attrition prediction system would require appropriately timestamped historical data, a clearly defined prediction horizon, and validation on representative organizational data.

---

## 4. Target Variable and Prediction Interpretation

### 4.1 Target Variable Definition

The target variable is `Attrition`, provided in the IBM HR Analytics Employee Attrition dataset.

| Target value | Encoded value | Meaning |
|---|---:|---|
| No | 0 | Employee record is labeled as non-attrition |
| Yes | 1 | Employee record is labeled as attrition |

The project treats `Attrition = Yes` as the positive class and `Attrition = No` as the negative class.

The observed target distribution is:

| Class | Records | Proportion |
|---|---:|---:|
| No | 1,233 | 83.88% |
| Yes | 237 | 16.12% |
| **Total** | **1,470** | **100%** |

This distribution indicates class imbalance. Model evaluation should therefore consider class-specific performance rather than relying exclusively on accuracy.

### 4.2 Interpretation of the Positive Class

A positive target label indicates that the employee record is associated with `Attrition = Yes` in the supplied dataset.

The dataset does not provide sufficient information to establish:
- Whether the employee voluntarily resigned or left for another reason.
- The exact date or timeframe of the departure.
- Whether the employee was actively considering leaving at the time represented by the other features.
- Whether any particular employee characteristic caused the attrition outcome.

The positive label must therefore be interpreted strictly according to the dataset's recorded target definition.

### 4.3 Prediction Interpretation

For a given employee record, the trained model produces an estimated positive-class score:

\[
p_hat = P(Y = 1 | X)
\]

where \(X\) represents input employee attributes and \(Y=1\) represents the dataset's positive attrition label.

For example, a score of 0.78 indicates that the model assigns a 78% estimated probability to the record belonging to the `Attrition = Yes` class, according to patterns learned during training.

It does **not** mean that the employee has a 78% chance of resigning in the future.

Unless probability calibration has been evaluated and established as adequate, the score should not automatically be interpreted as a well-calibrated probability.

### 4.4 Classification Threshold and Predicted Label

The positive-class score is converted into a predicted class using a decision threshold:

\[
The predicted class is determined using the following rule:

- Predict `Attrition = Yes` if `p_hat >= t`.
- Predict `Attrition = No` if `p_hat < t`.

Where:
- `p_hat` represents the model-estimated probability of the positive class.
- `t` represents the selected classification threshold.
\]

For example, with a threshold of 0.50:
- A score of 0.78 results in a predicted positive class (`Yes`).
- A score of 0.32 results in a predicted negative class (`No`).

Changing the threshold changes classification decisions even when the underlying model remains unchanged.

The selected threshold should be evaluated against the relative consequences of false negatives and false positives, rather than treated as an inherent property of the model.

### 4.5 Prediction Scope and Limitations

The current target supports retrospective classification of employee records based on their supplied attributes and attrition labels.

It does not support:
- Predicting future attrition within 30, 60, 90 days, or any other defined period.
- Estimating the time remaining before an employee leaves.
- Predicting voluntary resignation specifically.
- Identifying an employee's intention to leave.
- Establishing the causes of employee attrition.

A prospective attrition prediction system would require additional longitudinal data, including reliable observation dates, employee exit dates, clearly defined departure types, and a specified prediction horizon.

**Interpretation rule:** Terms such as *positive attrition prediction*, *attrition probability*, and *high predicted attrition score* refer to the model's classification of the dataset's `Attrition = Yes` label. They must not be interpreted as confirmed or time-bound predictions of future employee departures.

---

## 5. Stakeholders and Decision Workflow

### 5.1 Potential Stakeholders

The following stakeholders represent a proposed organizational context for using employee-attrition analytics. Their involvement is illustrative and does not imply that a particular organization currently follows this workflow.

| Stakeholder | Potential responsibility |
|---|---|
| HR / People Analytics Team | Review attrition patterns, interpret analytical findings, and investigate relevant workforce trends. |
| HR Business Partners | Provide organizational context and assess whether further employee-related discussions or support may be appropriate. |
| Department Managers | Contribute relevant team and operational context, subject to organizational policies and appropriate authorization. |
| Data Science Team | Develop, validate, monitor, and document the model, including its limitations and performance. |
| HR Leadership | Evaluate whether the analytical approach provides sufficient business value and approve any proposed organizational use. |

### 5.2 Proposed Decision Workflow

The following workflow illustrates how an attrition classification model could contribute to a responsible, human-reviewed analytical process.

1. **Data preparation:** Collect relevant employee data from an authorized source, check data quality, and process it using a consistent preprocessing pipeline.
2. **Model inference:** Process available employee attributes and produce a positive-class score representing the estimated likelihood of the record belonging to the `Attrition = Yes` class.
3. **Analytical prioritization:** Use model scores and classification outputs to organize records for further analytical review. Thresholds should be selected using an explicit evaluation framework rather than arbitrary risk categories.
4. **Human review and contextual assessment:** Authorized HR stakeholders review relevant information and consider organizational context before deciding whether further investigation is appropriate. A model prediction alone is not evidence of an employee's intention to leave or sufficient justification for an intervention.
5. **Appropriate follow-up:** Where justified, stakeholders may consider supportive and non-punitive actions, such as reviewing workforce trends, examining workplace concerns, or initiating appropriate voluntary feedback and support processes. Any employee-level action must follow applicable policies, privacy requirements, and human-review procedures.
6. **Outcome evaluation:** If deployed in a real organization, evaluate effectiveness using appropriate business and model-performance measures, including error outcomes, fairness, and whether interventions produce measurable improvements.

The current synthetic dataset does not allow this project to measure actual retention improvements or intervention effectiveness.

### 5.3 Human Oversight and Responsible Use

The model is intended to provide analytical support, not replace HR judgment or independently make employment-related decisions.

Proposed safeguards:
- Model scores must not be treated as confirmed predictions of future employee departures.
- Predictions must not independently determine promotions, compensation, performance ratings, termination, or other employment decisions.
- Access to employee-level information should be restricted to authorized stakeholders.
- Any employee-level review or intervention should have a legitimate purpose and appropriate human oversight.
- Model performance and potential differences across demographic groups should be evaluated before real-world deployment.
- Employees should not be labeled, penalized, or treated adversely solely because of a model-generated score.

### 5.4 Current Project vs. Proposed Organizational Workflow

| Area | Current project | Proposed organizational application |
|---|---|---|
| Data source | Synthetic IBM HR Analytics dataset | Authorized, representative organizational workforce data |
| Model output | Positive-class classification score and predicted label | Validated analytical signal with a defined business interpretation |
| Users | Project users and evaluators | Authorized HR and workforce stakeholders |
| Decision process | Model evaluation and demonstration | Human-reviewed investigation and appropriate follow-up |
| Business outcome | No real retention outcome measured | Business impact evaluated through an approved measurement framework |

**Scope statement:** This project demonstrates the analytical and technical components of a potential employee-attrition decision-support workflow. It does not implement or validate an operational HR decision system.

---

## 6. Business Costs and Error Trade-offs

### 6.1 Business Context of Classification Errors

The model performs binary classification, where employee records are classified as `Attrition = Yes` or `Attrition = No`.

Different classification errors may have different implications in a potential workforce-management application.

**False Negative (FN):** An employee record labeled `Attrition = Yes` is incorrectly predicted as `Attrition = No`.
- The model fails to identify a positive attrition record.
- In a potential organizational application, an attrition-related pattern or concern may not receive further analytical attention.
- If an appropriate supportive intervention could have been beneficial, an opportunity for further investigation might be missed.

**False Positive (FP):** An employee record labeled `Attrition = No` is incorrectly predicted as `Attrition = Yes`.
- The model incorrectly identifies a negative attrition record as positive.
- This could lead to unnecessary reviews or allocation of HR resources.
- If interpreted without context, it could expose employees to unnecessary attention or incorrect assumptions.

These are potential implications. The current synthetic dataset does not quantify their actual financial or organizational impact.

### 6.2 Classification Outcomes and Their Implications

| Actual / Predicted | Predicted Yes | Predicted No |
|---|---|---|
| Actual Yes | True Positive (TP) | False Negative (FN) |
| Actual No | False Positive (FP) | True Negative (TN) |

| Outcome | Interpretation | Potential implication |
|---|---|---|
| True Positive | Correctly identifies a positive attrition record | Positive case is identified for further analytical review |
| True Negative | Correctly identifies a negative attrition record | Avoids unnecessary positive classification |
| False Positive | Incorrectly identifies a negative record as positive | Potentially unnecessary review and resource allocation |
| False Negative | Fails to identify a positive record | Potentially missed opportunity for further investigation |

### 6.3 Cost-Benefit Considerations

In a real organizational setting, the cost of a false negative may differ from the cost of a false positive.

- A false negative may represent a missed opportunity to investigate a potential attrition-related concern.
- A false positive may result in unnecessary HR review, resource consumption, or inappropriate employee attention.
- Any actual retention intervention may involve additional costs, including staff time and resources.
- The potential benefit of an intervention depends on whether it is appropriate and effective; identifying a positive attrition record does not guarantee that an intervention will prevent a departure.

The relative importance of these costs depends on the organization's workforce context, available resources, intervention effectiveness, and business priorities.

No organization-specific financial costs, intervention success rates, or attrition-related losses are available in the current dataset. Therefore, this project does not assign monetary values to classification errors or claim a quantified return on investment.

### 6.4 Conceptual Cost Framework

A potential business-cost framework can be expressed as:

\[
**Total Business Cost =** (FN × Cost_FN) + (FP × Cost_FP) + Review Cost + Intervention Cost
\]

where:
- **FN**: Number of false negatives.
- **FP**: Number of false positives.
- **Cost_FN**: Estimated cost associated with each false negative.
- **Cost_FP**: Estimated cost associated with each false positive.
- **Review** Cost: Cost of reviewing flagged employee records.
- **Intervention** Cost: Cost of subsequent interventions.



This is a conceptual framework, not a calculated business metric. Cost components would need to be defined using organization-specific operational and financial evidence before supporting business decisions.

### 6.5 Classification Threshold and Error Trade-off

The classification threshold determines how positive-class scores are converted into predicted labels.

Reducing the threshold generally increases the number of records classified as positive. This can increase recall and reduce false negatives, but may also increase false positives.

Increasing the threshold generally results in fewer positive classifications. This can improve precision in some cases, but may also increase false negatives.

The appropriate threshold therefore depends on the relative consequences of the two error types.

This project evaluates threshold selection using classification metrics, including precision, recall, and the F-beta score. In particular, F2 gives greater weight to recall than precision.

However, maximizing F2 does not directly minimize business costs. It is a model-selection criterion used to explore a particular precision-recall trade-off.

A genuinely business-optimal threshold would require validated estimates of error costs, review capacity, intervention costs, and intervention effectiveness.

### 6.6 Decision Considerations for Real-World Application

Before using the model in an organizational setting, evaluate:
- **Error consequences:** Determine the relative operational implications of false negatives and false positives.
- **Review capacity:** Establish how many records authorized stakeholders can reasonably review.
- **Intervention costs:** Understand the resources required for any proposed follow-up action.
- **Intervention effectiveness:** Evaluate whether the proposed action produces a measurable and beneficial outcome.
- **Fairness:** Examine whether classification errors or model performance differ across relevant employee groups.
- **Employee impact:** Ensure model outputs are not used to penalize or disadvantage employees.

**Business decision principle:** The classification threshold should not be selected solely to maximize a statistical metric. Any operational threshold should reflect validated business priorities, resource constraints, and responsible-use requirements.

---

## 7. Business and ML Success Criteria

### 7.1 Machine Learning Success Criteria

The ML component is evaluated based on its ability to distinguish employee records labeled `Attrition = Yes` from those labeled `Attrition = No`.

| Evaluation dimension | Metric / method | Purpose |
|---|---|---|
| Discrimination | ROC-AUC | Evaluate the model's ability to distinguish positive and negative classes across thresholds. |
| Positive-class retrieval | Recall | Measure the proportion of actual positive records correctly identified. |
| Prediction reliability | Precision | Measure the proportion of predicted positive records that are actually positive. |
| Precision-recall balance | F1-score / F2-score | Evaluate the trade-off between precision and recall, with F2 placing greater emphasis on recall. |
| Imbalanced-class evaluation | PR-AUC | Evaluate precision-recall performance, particularly for the minority positive class. |
| Classification errors | Confusion matrix | Examine true positives, true negatives, false positives, and false negatives. |
| Probability quality | Calibration evaluation | Assess whether predicted probabilities correspond meaningfully to observed positive-class frequencies. |

The project does not define success through accuracy alone because the target classes are imbalanced. Model selection and threshold evaluation should consider combined evidence from these metrics rather than relying on a single performance measure.

### 7.2 Model Validation Criteria

To reduce the risk of overestimating model performance:
- Separate training and testing data to evaluate generalization on held-out records.
- Perform cross-validation and hyperparameter optimization using training data.
- Keep the held-out test set separate from model and threshold selection.
- Apply preprocessing and feature transformations through the training pipeline to reduce data leakage.
- Evaluate the selected model using appropriate classification and probability-quality metrics.
- Document the selected classification threshold and the reasoning behind its selection.

The final evaluation must reflect the model and threshold-selection procedure actually implemented in the repository.

### 7.3 Business Success Criteria

In a real organizational application, business success would require evidence that the analytical approach contributes to meaningful workforce outcomes.

| Business dimension | Potential measure | Evidence required |
|---|---|---|
| Workforce understanding | Identification of relevant attrition patterns | Validated organizational workforce data |
| Review efficiency | HR review effort per identified case | Operational workflow and review-time data |
| Intervention effectiveness | Outcomes following appropriate interventions | Intervention records and outcome tracking |
| Retention impact | Change in relevant attrition outcomes | Longitudinal workforce data and a suitable evaluation design |
| Responsible use | Fairness, privacy, and employee-impact assessments | Governance review and ongoing monitoring |

These are proposed evaluation dimensions, not achieved outcomes of the current project.

The current dataset does not support measuring actual retention improvements, intervention effectiveness, financial return, or HR productivity gains.

### 7.4 Current Project Success Definition

For the current project, success is defined primarily by:
1. A reproducible machine-learning pipeline for binary attrition classification.
2. Appropriate preprocessing, model training, cross-validation, and hyperparameter optimization.
3. Evaluation using metrics suitable for an imbalanced binary classification problem.
4. Explicit examination of false-positive and false-negative trade-offs.
5. A documented threshold-selection approach.
6. Transparent communication of dataset limitations, model assumptions, and responsible-use considerations.
7. A functional demonstration of the analytical workflow.

These criteria assess technical completeness, evaluation quality, and transparency without claiming unmeasured organizational impact.

### 7.5 Future Business Validation Requirements

Before the approach could be considered for real organizational use:
- Evaluate the model using representative, authorized organizational workforce data.
- Define the prediction target and prediction horizon using reliable timestamps.
- Establish business-specific error costs and operational review capacity.
- Validate model calibration and performance on temporally separated data.
- Assess fairness and potential differences in error rates across relevant employee groups.
- Evaluate whether proposed interventions produce measurable benefits.
- Establish appropriate privacy, governance, monitoring, and human-review procedures.

**Success principle:** A technically successful classification model is not automatically a successful business solution. Business success requires evidence that the model supports beneficial, measurable, and responsible organizational outcomes.

---

## 8. Dataset Description, Assumptions and Limitations

### 8.1 Dataset Overview

This project uses the IBM HR Analytics Employee Attrition dataset for exploratory analysis and supervised binary classification.

| Dataset characteristic | Description |
|---|---|
| Dataset name | IBM HR Analytics Employee Attrition |
| Number of records | 1,470 |
| Number of columns | 35 |
| Target variable | `Attrition` |
| Target classes | `Yes`, `No` |
| Data type | Structured, tabular data |
| Data nature | Synthetic, cross-sectional snapshot |
| Intended use | Exploratory analysis and binary classification |

The dataset is a benchmark for demonstrating machine-learning techniques. It does not contain actual Michelin employee records and should not be interpreted as representative of Michelin's workforce.

### 8.2 Dataset Provenance, Attribution, and Licensing

To maintain traceability, the project distinguishes between the **original dataset source**, **attribution**, **original license status**, and **redistribution terms**:

| Provenance dimension | Verified status / details |
|---|---|
| **Original dataset name** | IBM HR Analytics Employee Attrition & Performance (`WA_Fn-UseC_-HR-Employee-Attrition.csv`) |
| **Original creator / publisher** | Created by IBM data scientists as a fictional/synthetic sample dataset for **IBM Watson Analytics** (historically published on the IBM Watson Analytics Community blog at `https://www.ibm.com/communities/analytics/watson-analytics-blog/hr-employee-attrition/`, which has since been retired and is no longer live). |
| **Repository copy** | Redistributed local CSV stored at `src/data/employee_attrition.csv` (1,470 rows, 35 columns; 0 missing values, 0 duplicate rows). |
| **Known public redistributions** | Kaggle: [`pavansubhash/ibm-hr-analytics-employee-attrition-performance`](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (explicitly attributing IBM Watson Analytics as the original source); IBM GitHub: [`IBM/employee-attrition-aif360`](https://github.com/IBM/employee-attrition-aif360). |
| **Original IBM publisher license** | **Unverified.** Because the original IBM Watson Analytics Community page is no longer live, primary IBM-issued license text for that original upload cannot be independently verified. |
| **Redistribution terms** | Both the Kaggle redistribution listing and `IBM/employee-attrition-aif360` distribute the dataset CSV under the **Open Database License (ODbL)** / **Database Contents License (DbCL)** (whereas repository code in `IBM/employee-attrition-aif360` is licensed under Apache-2.0). These redistribution terms apply to those mirrors and do not establish an independently verified primary license from the retired IBM community portal. |

No claim is made that the dataset was collected from Michelin or that its statistical characteristics represent any real organization's workforce.

### 8.2.1 Data Relevance, Representativeness, and Decision Suitability

The project explicitly separates **analytical relevance**, **workforce representativeness**, and **employment-decision suitability**:

- **Relevance to the analytical problem:** The dataset provides 1,470 labeled employee records across 35 columns (26 integer attributes, 9 string/categorical attributes, and the binary `Attrition` target with 16.12% positive prevalence). It covers core workforce dimensions—demographics (`Age`, `Gender`, `MaritalStatus`), role and organizational structure (`Department`, `JobRole`, `JobLevel`), compensation (`MonthlyIncome`, `PercentSalaryHike`, `StockOptionLevel`), work conditions (`OverTime`, `BusinessTravel`, `DistanceFromHome`), satisfaction scales (`JobSatisfaction`, `EnvironmentSatisfaction`, `RelationshipSatisfaction`, `WorkLifeBalance`, `JobInvolvement`), and tenure (`TotalWorkingYears`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`)—making it well suited for demonstrating binary classification, leakage-free preprocessing, feature selection, and recall-oriented threshold tuning.
- **Representativeness of a real workforce:** Because the dataset is a synthetic, cross-sectional sample created for software demonstration, it is **not** representative of Michelin's workforce or any actual employer. In addition to lacking timestamps and departure causes, several fields exhibit synthetic artifacts (such as `PerformanceRating` restricted to `{3, 4}` and uncorrelated rate fields `DailyRate`, `HourlyRate`, and `MonthlyRate`, which are removed in Level-1 feature selection).
- **Suitability for actual employment decisions:** **Not suitable.** Findings and model scores are valid only as an educational and methodological demonstration on this benchmark dataset and must never be used to make or automate real HR or employment decisions.

### 8.3 Target Distribution

| Attrition label | Records | Percentage |
|---|---:|---:|
| No | 1,233 | 83.88% |
| Yes | 237 | 16.12% |
| **Total** | **1,470** | **100%** |

The target distribution demonstrates class imbalance, with positive attrition records representing approximately 16.12% of the dataset. This imbalance is considered during model evaluation and threshold selection.

### 8.4 Dataset Characteristics and Limitations

1. **Synthetic data:** The dataset cannot establish actual workforce patterns, employee behavior, or organizational attrition trends.
2. **Cross-sectional structure:** It represents a snapshot rather than longitudinal employee histories and does not provide a sequence of employee observations over time.
3. **Missing temporal information:** It does not contain the required observation timestamps or employee exit dates to establish when an attrition event occurred. Consequently, a prospective prediction horizon cannot be defined.
4. **Undefined departure type:** The target does not distinguish voluntary resignation from involuntary termination, retirement, or other departure types.
5. **Limited organizational context:** It does not provide sufficient organization-specific information about HR policies, workforce planning, retention interventions, recruitment costs, or business outcomes.
6. **Generalization limitations:** Model performance on this dataset does not establish that the model will generalize to a real organization's workforce or to employee populations with different characteristics.
7. **Potential feature and measurement limitations:** Available features may not capture all relevant factors associated with employee attrition. Their definitions and distributions may also reflect assumptions embedded in the synthetic data-generation process.

### 8.5 Project Assumptions

| Assumption | Rationale / limitation |
|---|---|
| The supplied `Attrition` label is treated as the target for model training and evaluation. | The project has no independent source to verify the underlying employee outcomes. |
| Available employee attributes are treated as candidate predictors. | Predictive associations are evaluated empirically rather than assumed to be causal. |
| Records are treated as independent observations for the classification experiment. | The dataset does not provide employee identifiers or longitudinal histories sufficient to establish dependencies across observations. |
| Supplied feature values are treated as usable representations after appropriate data-quality checks. | The underlying synthetic data-generation process cannot be independently validated through the dataset alone. |
| Classification scores are interpreted relative to the dataset's observed positive class. | They are not treated as probabilities of future employee departures. |

These assumptions support the analytical experiment but should not be interpreted as verified characteristics of a real workforce.

### 8.6 Implications for Real-World Application

Applying this approach to an actual organizational environment would require:
- Authorized and representative employee records.
- Reliable observation dates and employee exit dates.
- Clearly defined attrition categories and target labels.
- A specified prediction horizon and appropriate temporal validation.
- Organization-specific operational and business-cost information.
- Assessment of data quality, representativeness, fairness, and privacy.

**Data limitation principle:** All findings and model-performance results in this project are specific to the supplied synthetic dataset. They should not be generalized to Michelin or another organization without independent validation.

---

## 9. Responsible AI, Fairness and Privacy

### 9.1 Responsible AI Principles

Employee-attrition analytics involves information about individuals and may influence decisions affecting their professional lives.

Although this project uses synthetic data, its intended analytical application introduces considerations relating to fairness, privacy, transparency, accountability, and human oversight.

The project adopts the following principles:
- **Fairness:** Examine model performance and classification errors across relevant employee groups.
- **Privacy:** Access, process, and share employee-related information only for legitimate and authorized purposes.
- **Transparency:** Clearly document dataset limitations, model behavior, assumptions, and intended use.
- **Human oversight:** Use model outputs to support analysis rather than independently determine employee-related decisions.
- **Accountability:** Any real-world deployment should have clearly defined ownership, governance, monitoring, and review procedures.

### 9.2 Sensitive and Protected Attributes

The dataset contains attributes that may introduce fairness and discrimination risks in an employee-related prediction system.

| Attribute | Potential concern |
|---|---|
| Age | Predictions may reflect age-related patterns that could disadvantage particular age groups. |
| Gender | The model may learn associations that produce different prediction outcomes across gender groups. |
| MaritalStatus | Predictions may reflect demographic or personal-life associations that are not appropriate grounds for employee-related decisions. |

These attributes require careful consideration because predictive associations do not automatically represent legitimate or fair decision criteria.

The inclusion of an attribute in the dataset does not establish that it is appropriate to use in an operational HR model.

### 9.3 Potential Fairness Risks

1. **Disparate model performance:** Precision, recall, false-positive rates, or false-negative rates may differ across demographic groups.
2. **Historical or synthetic-data bias:** Patterns may reflect assumptions or biases in the data-generation process. Good performance on synthetic data does not establish fairness on real workforce data.
3. **Proxy discrimination:** Removing an explicitly sensitive attribute does not necessarily eliminate its influence; other features may act as proxies.
4. **Unequal impact of classification errors:** False positives and false negatives may be distributed unevenly across employee groups, potentially exposing some groups to greater scrutiny or causing others to be overlooked.
5. **Misinterpretation of predictions:** Treating a high attrition score as evidence of dissatisfaction, disloyalty, or intention to resign could result in inappropriate assumptions and adverse treatment.

### 9.4 Fairness Evaluation and Mitigation

Before any real-world application, fairness should be evaluated using appropriate organizational data and a clearly defined assessment methodology.

Proposed evaluation activities:
- Compare model performance across relevant demographic groups.
- Examine group-level precision, recall, false-positive rates, and false-negative rates.
- Assess whether model errors create disproportionate employee-level impacts.
- Conduct feature-ablation experiments to compare models with and without sensitive attributes such as `Gender` and `MaritalStatus`.
- Investigate whether other features act as proxies for sensitive attributes.
- Document fairness limitations and involve appropriate organizational stakeholders in reviewing results.

The proposed feature-ablation experiment should compare predictive metrics, including ROC-AUC and PR-AUC, alongside group-level fairness measures.

Removing sensitive attributes should not automatically be considered a fairness solution. The resulting model must still be assessed for proxy effects and unequal outcomes.

Because the current dataset is synthetic, any fairness findings would be limited to this dataset and would not establish fairness for a real employee population.

### 9.5 Privacy and Data Protection

The current project uses a synthetic dataset and does not intentionally process actual employee personal records.

Any adaptation to real workforce data would require appropriate privacy and data-protection safeguards:
- Use employee information only for a clearly defined and authorized purpose.
- Restrict access to employee-level data and prediction outputs.
- Avoid collecting or retaining unnecessary personal information.
- Apply appropriate data security, storage, and access-control measures.
- Avoid exposing identifiable employee information in public demonstrations, logs, reports, or model outputs.
- Define suitable data-retention and deletion procedures.
- Review applicable privacy, employment, and data-protection requirements before deployment.

The use of synthetic data in this project does not remove the need to consider privacy risks in a future real-world implementation.

### 9.6 Human Oversight and Restrictions on Use

Model predictions should not independently determine or influence employment decisions without appropriate human review and organizational safeguards.

The following uses are outside the intended scope:
- Automated employee termination or disciplinary decisions.
- Decisions concerning promotion, compensation, or performance evaluation based solely on model outputs.
- Labeling employees as disloyal, dissatisfied, or likely to resign.
- Restricting employee opportunities or access to organizational benefits based on predicted attrition.
- Initiating intrusive monitoring or interventions solely because an employee receives a high model score.

Any potential use should focus on legitimate workforce analysis and appropriate, supportive processes, with employee dignity and privacy respected.

### 9.7 Governance Requirements for Future Deployment

| Governance area | Required consideration |
|---|---|
| Data governance | Establish data ownership, authorization, quality, and permitted usage. |
| Fairness assessment | Evaluate group-level performance and potential discriminatory outcomes. |
| Privacy and security | Establish appropriate access controls, retention policies, and data protection measures. |
| Model transparency | Document features, limitations, evaluation results, and prediction interpretation. |
| Human oversight | Define who can review outputs and who is accountable for subsequent decisions. |
| Model monitoring | Monitor performance, data changes, and potential fairness degradation over time. |
| Organizational approval | Obtain appropriate review and authorization before operational use. |

**Responsible AI principle:** Employee-attrition predictions should be treated as limited analytical signals, not judgments about individual employees. Any real-world application must prioritize fairness, privacy, transparency, human oversight, and protection against adverse employee impact.

---

## 10. Project Scope and Exclusions

### 10.1 Project Scope

The scope is to develop and evaluate an end-to-end machine-learning classification pipeline using the IBM HR Analytics Employee Attrition dataset.

**1. Data Understanding and Exploration**
- Inspect dataset structure, feature distributions, and target distribution.
- Perform data-quality checks and exploratory data analysis.
- Investigate relationships between employee attributes and observed attrition labels.
- Identify potential data limitations and feature-related concerns.

**2. Data Preprocessing and Feature Engineering**
- Prepare numerical and categorical features for machine learning.
- Apply appropriate missing-value handling, encoding, and scaling where required.
- Develop relevant features based on available employee attributes.
- Implement preprocessing within reproducible machine-learning pipelines.

**3. Model Development**
- Formulate employee attrition as a supervised binary classification problem.
- Train and compare suitable classification algorithms.
- Apply cross-validation and hyperparameter optimization.
- Evaluate model behavior on held-out test data.

**4. Model Evaluation and Threshold Selection**
- Evaluate classification performance using appropriate metrics, including ROC-AUC, PR-AUC, precision, recall, and F-scores.
- Examine confusion matrices and classification error trade-offs.
- Evaluate alternative classification thresholds.
- Assess probability calibration where applicable.

**5. Analytical Demonstration**
- Demonstrate model inference through the project's application interface.
- Present model outputs and classification results in an interpretable manner.
- Communicate limitations and responsible-use considerations alongside predictions.

**6. Documentation and Reproducibility**
- Document the business problem, ML formulation, assumptions, and limitations.
- Maintain reproducible preprocessing and model-training procedures.
- Document model evaluation and threshold-selection methodology.
- Explain intended analytical use and restrictions on interpreting model outputs.

### 10.2 Project Exclusions

| Exclusion | Reason |
|---|---|
| Production deployment within an organization's HR infrastructure | No organizational integration or production authorization has been established. |
| Prediction of future employee departures within a defined period | The dataset lacks the temporal information required to define a prediction horizon. |
| Prediction of voluntary resignation specifically | The target does not distinguish departure types. |
| Identification of employee intentions or reasons for leaving | The dataset does not contain sufficient evidence to establish individual intentions or causal explanations. |
| Automated HR decisions | The project is an analytical demonstration, not an autonomous employment decision system. |
| Actual retention interventions | No organizational intervention process is implemented or evaluated. |
| Measurement of retention improvement or financial ROI | No real organizational outcomes or validated cost data are available. |
| Claims of generalization to Michelin's workforce | The dataset is synthetic and is not Michelin employee data. |
| Formal certification of model fairness or legal compliance | These require context-specific assessment, governance, and appropriate organizational review. |

### 10.3 Potential Future Extensions

- Develop a prospective attrition prediction framework using timestamped longitudinal employee data.
- Define a business-specific prediction horizon and target population.
- Evaluate the model using temporal validation and representative organizational data.
- Establish an evidence-based cost framework for classification errors and potential interventions.
- Conduct comprehensive fairness and feature-ablation experiments.
- Evaluate model explainability and the stability of feature contributions.
- Establish model monitoring, data-drift detection, and retraining procedures.
- Integrate the analytical workflow with authorized organizational systems, subject to appropriate governance and approval.
- Evaluate the effectiveness of supportive workforce interventions using a suitable outcome-measurement design.

These are potential extensions and are not claimed as completed project capabilities.

### 10.4 Final Scope Statement

This project demonstrates an end-to-end Data Science workflow for analyzing employee attrition patterns and developing a supervised binary classification model using the synthetic IBM HR Analytics Employee Attrition dataset.

It covers data exploration, preprocessing, feature engineering, model development, validation, performance evaluation, threshold analysis, and an application-level demonstration.

The project also considers the business implications of classification errors and the responsible use of employee-related predictions.

The resulting model is an experimental analytical artifact. Its performance does not establish prospective attrition prediction capability, causal explanations, organizational retention impact, or suitability for deployment in a real HR environment.

Any such application would require additional representative data, business-specific validation, fairness and privacy assessments, and appropriate organizational governance.
