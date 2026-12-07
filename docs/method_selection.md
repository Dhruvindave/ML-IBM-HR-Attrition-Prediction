# Method Selection

### 1.1 Candidate Algorithm Selection

Employee attrition prediction is formulated as a binary classification problem, where the objective is to estimate whether an employee is likely to leave the organization.

The candidate algorithms were selected to evaluate different modelling assumptions and capture different types of relationships within the employee data.

Given the dataset's relatively small sample size (1,470 records), mixed feature types, and imbalanced target distribution, the modelling strategy considered both predictive capability and model complexity.

The following classification algorithms were evaluated:

| Algorithm | Selection Rationale |
|---|---|
| **Logistic Regression** | Establishes an interpretable linear baseline and estimates attrition probabilities. Its coefficients also provide insight into the direction and magnitude of feature associations on the log-odds scale. |
| **Decision Tree** | Evaluates whether nonlinear decision boundaries and feature interactions can improve attrition prediction through rule-based classification. |
| **Random Forest** | Evaluates whether an ensemble of decision trees can improve generalization and capture complex feature relationships while reducing the variance associated with individual trees. |

### 1.2 Preprocessing Strategy Across Candidates

To ensure that preprocessing assumptions were appropriate for different algorithm families, two preprocessing configurations were evaluated:

- **Scaled preprocessing:** Applies standardization to numerical and ordinal features, alongside imputation and one-hot encoding. Used for Logistic Regression and also tested with tree-based models.
- **Unscaled preprocessing:** Applies imputation and categorical encoding without numerical standardization. Used for tree-based models, which generally do not require feature scaling.

This resulted in five candidate pipeline configurations:

1. Logistic Regression with scaled preprocessing.
2. Random Forest with scaled preprocessing.
3. Random Forest with unscaled preprocessing.
4. Decision Tree with scaled preprocessing.
5. Decision Tree with unscaled preprocessing.

Each candidate was evaluated through stratified five-fold cross-validation and hyperparameter optimization, with ROC-AUC as the model-selection objective.

The final candidate was selected based on its cross-validation performance rather than its performance on the held-out test set.

## 1.3 Theoretical Foundation, Advantages and Limitations

### A. Logistic Regression

**Theoretical Foundation**

Logistic Regression is a linear classification algorithm that estimates the probability of an observation belonging to a particular class.

For binary classification, it models the log-odds of attrition as a linear combination of input features:

\[
z = \beta_0 + \sum_{j=1}^{p}\beta_jx_j
\]

The linear output is transformed into a probability using the sigmoid function:

\[
P(Y=1|X)=\frac{1}{1+e^{-z}}
\]

Here, \(Y=1\) represents employee attrition, while \(X\) represents the employee characteristics.

The model learns its coefficients by minimizing binary cross-entropy (log-loss), with L2 regularization applied to control model complexity.

**Advantages**
- Highly interpretable compared with more complex nonlinear models.
- Produces probability estimates suitable for threshold-based decision-making.
- Computationally efficient and suitable for relatively small datasets.
- Coefficients provide insight into the direction of feature associations.

**Limitations**
- Assumes a linear relationship between input features and the log-odds of attrition.
- May fail to capture complex nonlinear patterns without additional feature engineering.
- Can be affected by multicollinearity among highly correlated features.
- Performance may be limited when important feature interactions are not explicitly represented.

**Relevance to the HR Attrition Problem**

Logistic Regression provides an interpretable baseline for estimating employee attrition probabilities. Its ability to produce probability estimates and explain feature associations makes it particularly relevant to an HR decision-support application.

### B. Decision Tree

**Theoretical Foundation**

A Decision Tree is a non-parametric supervised learning algorithm that recursively partitions the feature space into smaller regions based on decision rules.

At each node, the algorithm selects a feature and splitting threshold that maximizes the reduction in impurity.

For classification, impurity is measured using Gini impurity:

\[
Gini(D)=1-\sum_{k=1}^{K}p_k^2
\]

Where \(p_k\) represents the proportion of observations belonging to class \(k\) within a node.

The quality of a split is determined by the weighted impurity reduction:

\[
\begin{aligned}
\Delta Gini = Gini(D)-\bigg[&
\frac{|D_L|}{|D|}Gini(D_L)\\
&+\frac{|D_R|}{|D|}Gini(D_R)
\bigg]
\end{aligned}
\]

The algorithm recursively selects splits that improve class separation until its stopping conditions are reached.

**Advantages**
- Captures nonlinear relationships without requiring explicit transformations.
- Naturally identifies feature interactions through sequential decision rules.
- Does not require numerical feature standardization.
- Produces interpretable decision paths that can be communicated to non-technical stakeholders.

**Limitations**
- Highly susceptible to overfitting when tree depth and complexity are not controlled.
- Small changes in training data can produce substantially different tree structures.
- Individual trees can have high variance and unstable predictions.
- Complex trees can become difficult to interpret.

**Relevance to the HR Attrition Problem**

Decision Trees allow the project to investigate nonlinear employee attrition patterns and conditional relationships between employee characteristics. For example, attrition may depend on combinations of overtime, job satisfaction, and years at the company rather than individual features independently.

### C. Random Forest

**Theoretical Foundation**

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees to produce a more stable prediction.

It uses two major mechanisms:

1. **Bootstrap Aggregation (Bagging):** Multiple training samples are generated through random sampling with replacement from the original training dataset. Each sample is used to train an individual decision tree.
2. **Random Feature Selection:** At each split, only a randomly selected subset of features is considered, introducing additional diversity among trees.

For classification, Random Forest aggregates the probability estimates of individual trees:

\[
P(Y=k|X)=\frac{1}{M}\sum_{m=1}^{M}P_m(Y=k|X)
\]

The final class is selected based on the highest aggregated class probability.

Where \(M\) represents the total number of trees and \(P_m\) represents the probability estimate from the \(m^{th}\) tree.

The ensemble combines predictions from multiple trees, generally reducing the variance associated with relying on a single decision tree.

**Advantages**
- Captures nonlinear relationships and complex feature interactions.
- Generally more robust to overfitting than an individual Decision Tree.
- Handles mixed numerical and encoded categorical features.
- Provides feature-importance estimates for exploratory analysis.
- Less sensitive to individual training observations because predictions are aggregated across multiple trees.

**Limitations**
- Less interpretable than Logistic Regression and individual Decision Trees.
- Requires more computational resources than a single tree.
- Feature importance can be biased toward certain feature types or influenced by correlated features.
- Probability estimates may require additional calibration before being interpreted as reliable attrition probabilities.
- The ensemble can be less straightforward to communicate to HR stakeholders.

**Relevance to the HR Attrition Problem**

Random Forest was evaluated to determine whether nonlinear relationships and feature interactions could improve employee attrition prediction. Its ensemble structure also provides a useful comparison against individual Decision Trees by reducing the instability associated with a single tree.

---

### 1.4 Comparative Summary

| Evaluation criterion | Logistic Regression | Decision Tree | Random Forest |
|---|---|---|---|
| Relationship modelling | Linear log-odds | Nonlinear | Nonlinear |
| Feature interactions | Requires explicit representation | Captures naturally | Captures naturally |
| Interpretability | High | High for small trees | Relatively low |
| Overfitting risk | Depends on regularization and features | High | Generally lower than a single tree |
| Feature scaling | Generally beneficial | Not required | Not required |
| Computational complexity | Low | Low | Higher |
| Probability output | Yes | Yes | Yes |

**Overall Assessment**

The three algorithms represent different modelling assumptions and complexity levels.

Logistic Regression establishes an interpretable probabilistic baseline, Decision Trees investigate nonlinear decision boundaries, and Random Forest evaluates whether combining multiple trees improves predictive generalization.

Their comparative evaluation provides a structured basis for selecting a model that balances predictive performance, interpretability, and suitability for HR decision support.

### 1.5 Implementation-Specific Configuration

The theoretical model configurations were aligned with the actual scikit-learn implementations used in the experiments.

**Logistic Regression**
- Maximum iterations: 3,000
- Regularization: L2 (default)
- Solver: L-BFGS (default)
- Regularization strength (`C`): 1.0
- Class weighting: None

**Decision Tree**
- Splitting criterion: Gini impurity (default)
- Tree depth: 3 or 5, depending on the preprocessing configuration
- Minimum samples per leaf: 1 or 5
- Minimum samples required to split: 10 for the tree-preprocessing variant
- Class weighting: Balanced for the logistic-preprocessing variant

**Random Forest**
- Number of estimators: 400
- Maximum depth: 20 for the logistic-preprocessing variant; unrestricted for the tree-preprocessing variant
- Minimum samples per leaf: 3
- Feature sampling: Square root of the available features (default)
- Bootstrap sampling: Enabled (default)

The hyperparameters were selected through GridSearchCV using stratified five-fold cross-validation, with ROC-AUC as the optimization metric.

Note: Parameters described as defaults were not independently optimized unless explicitly included in the hyperparameter grid.

### 1.6 Comparative Model Evaluation

The following results were obtained from the five-fold cross-validation experiments:

| Candidate configuration | CV ROC-AUC |
|---|---:|
| Logistic Regression | **0.8453** |
| Random Forest (Logistic Preprocessor) | 0.8118 |
| Random Forest (Tree Preprocessor) | 0.8114 |
| Decision Tree (Tree Preprocessor) | 0.6984 |
| Decision Tree (Logistic Preprocessor) | 0.6963 |

**Observations**

- **Logistic Regression:** Achieved the highest CV ROC-AUC, indicating the strongest ranking performance among the evaluated candidates.
- **Random Forest:** Captured nonlinear relationships but did not outperform Logistic Regression. Its performance was also nearly identical across the two preprocessing configurations.
- **Decision Tree:** Achieved the lowest ROC-AUC, indicating comparatively weaker predictive performance in this experiment.

Based on these results, Logistic Regression was selected as the final candidate model.

### 1.7 Final Model Justification

Logistic Regression was selected based on the following considerations:

- **Predictive performance:** Achieved the highest cross-validation ROC-AUC of 0.8453.
- **Interpretability:** Provides coefficient-based insights into feature associations, supporting communication with HR stakeholders.
- **Probability estimates:** Allows attrition risk to be evaluated using configurable classification thresholds.
- **Model complexity:** Provides a practical balance between predictive performance, computational efficiency, and interpretability.
- **Business suitability:** Supports recall-oriented threshold optimization to identify a greater proportion of potential attrition cases.

The evaluated nonlinear models did not provide sufficient predictive improvement to justify their additional complexity in this experiment.

### 1.8 Decision Threshold Optimization

The default classification threshold of 0.50 was not considered sufficient for the business objective because missing an actual attrition case (False Negative) may be more costly than initiating an unnecessary retention discussion (False Positive).

Therefore, the classification threshold was optimized using F2-score, which assigns greater importance to recall than precision.

\[
F_2 =
5 \times
\frac{Precision \times Recall}
{4 \times Precision + Recall}
\]

The threshold was optimized using `TunedThresholdClassifierCV` with stratified five-fold cross-validation.

| Parameter | Value |
|---|---:|
| Optimization metric | F2-score |
| Cross-validation folds | 5 |
| Thresholds evaluated | 100 |
| Selected threshold | 0.2119 |
| Cross-validation F2-score | 0.6438 |

**Held-Out Test Evaluation**

The final model was evaluated on the untouched test set containing 294 observations, including 47 actual attrition cases.

| Metric | Default (0.50) | Tuned (0.2119) |
|---|---:|---:|
| ROC-AUC | 0.8121 | 0.8121 |
| PR-AUC | 0.5762 | 0.5762 |
| Accuracy | 87.41% | 80.61% |
| Precision | 65.63% | 42.65% |
| Recall | 44.68% | 61.70% |
| F1-score | 0.5316 | 0.5043 |
| F2-score | 0.4773 | 0.5664 |

The tuned threshold improved attrition recall from 44.68% to 61.70%, identifying 29 of the 47 actual attrition cases compared with 21 at the default threshold.

This improvement came at the cost of lower precision and accuracy, reflecting the trade-off between identifying more potential attrition cases and generating additional false positives.

The threshold adjustment does not change ROC-AUC or PR-AUC because these metrics evaluate the underlying probability scores across classification thresholds.

### 1.9 Final Selection

Logistic Regression with scaled preprocessing was selected as the final model, achieving a cross-validation ROC-AUC of 0.8453.

A separate threshold optimization step selected 0.2119 using the F2-score objective.

This combination provides a reasonable balance between predictive discrimination, interpretability, and recall-oriented decision-making for the employee attrition use case.

The model is intended as an exploratory HR decision-support tool rather than an automated employment decision system.

### 1.10 Methodological Limitations

- The dataset contains only 1,470 records, limiting the amount of information available for model training.
- The IBM HR dataset is synthetic and may not represent actual organizational attrition patterns.
- The available data is cross-sectional and does not establish when an employee will leave.
- Modelled feature associations should not be interpreted as causal explanations of attrition.
- The selected threshold reflects the F2 optimization objective rather than a validated financial cost-benefit analysis.
- The held-out test set contains only 47 attrition cases, limiting the precision of minority-class performance estimates.
- Further calibration assessment, subgroup fairness evaluation, and external validation are required before operational deployment.