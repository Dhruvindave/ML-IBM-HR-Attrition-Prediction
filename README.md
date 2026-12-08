# IBM HR Attrition Prediction

An end-to-end machine learning project that predicts employee attrition risk on the IBM HR Analytics dataset (`N = 1,470`, `16.12%` attrition prevalence). It spans exploratory data analysis, reproducible feature engineering inside a `scikit-learn` `Pipeline`, stratified cross-validation model selection, F2-oriented decision threshold tuning, and a containerized Streamlit risk-scoring dashboard deployed on AWS.

**[🚀 Live Demo](https://tinyurl.com/v78ebmmj)** · **[GitHub Repository](https://github.com/Dhruvindave/ML-IBM-HR-Attrition-Prediction)**

---

## Key Features

- **Single-Source Feature Engineering (`src/features.py`):** `engineer_features()` is wrapped in a `FunctionTransformer` inside the serialized `scikit-learn` `Pipeline`, eliminating training-serving skew and safely handling `YearsAtCompany == 0` new hires.
- **Reproducible CLI Training & Evaluation (`src/train.py`, `src/evaluate.py`):** Automated 80/20 stratified train/test split, 5-fold stratified `GridSearchCV` model selection (optimizing ROC-AUC strictly on CV), `TunedThresholdClassifierCV` threshold optimization (optimizing F2-score), and JSON metric reporting (`artifacts/metrics.json`).
- **Leakage-Free Preprocessing:** `ColumnTransformer` with missing-value imputation (`SimpleImputer`), scaling (`StandardScaler` for linear models), and `OneHotEncoder(handle_unknown="ignore")`, fit strictly on training folds.
- **Interactive Streamlit Risk Predictor (`app.py`):** Dark-themed UI with an uncalibrated model-estimated attrition score, relative score vs. dataset baseline, per-employee log-odds feature attribution (`LR coefficient × transformed feature`), and cohort benchmarks. The score is not a calibrated probability of future departure.
- **Containerized AWS Deployment (`Dockerfile`, `docker-compose.yml`):** Multi-stage `python:3.12-slim` image running as non-root `appuser` with a read-only root filesystem, healthcheck (`/_stcore/health`), and resource limits on port `8504`. The application is deployed on AWS and publicly accessible through the live demo.

---

## Project Structure

```text
ML-IBM-HR-Attrition-Prediction/
├── app.py                            # Streamlit web application
├── main.ipynb                        # EDA, statistical checks, and modeling notebook
├── final_attrition_pipeline.joblib   # Serialized end-to-end sklearn Pipeline
├── artifacts/
│   └── metrics.json                  # CV comparison, tuned threshold, and test metrics
├── src/
│   ├── __init__.py
│   ├── data/
│   │   └── employee_attrition.csv    # IBM HR dataset (1,470 rows, 35 columns)
│   ├── features.py                   # engineer_features(), feature groups, build_preprocessor()
│   ├── train.py                      # Reproducible CLI training & threshold tuning
│   ├── evaluate.py                   # CLI evaluation & classification metrics
│   ├── model_utils.py                # UI default-imputation helper (build_employee_record)
│   └── strategies/                   # EDA and modeling planning notes
├── .streamlit/config.toml            # Streamlit dark theme configuration
├── Dockerfile                        # Multi-stage production container image
├── docker-compose.yml                # Hardened Compose service definition (port 8504)
├── requirements.txt                  # Full development + app dependencies
└── requirements-app.txt              # Pinned runtime dependencies for Docker/Streamlit
```

---

## Model Comparison & Evaluation

All candidate pipelines are evaluated via **Stratified 5-Fold Cross-Validation** (`random_state=42`) on the training split (`n = 1,176`), optimizing **ROC-AUC** for model selection. The selected Logistic Regression model is subsequently evaluated on an independent held-out test set. Threshold optimization is performed using `TunedThresholdClassifierCV`, optimizing **F2-score** through cross-validation.

Authoritative metrics and tuned thresholds are persisted in [`artifacts/metrics.json`](artifacts/metrics.json) and consumed dynamically by `src/evaluate.py` and `app.py`.

### Cross-Validation Model Selection

| Model Variant | CV ROC-AUC | Selected Hyperparameters |
| --- | ---: | --- |
| **Logistic Regression** | **0.8501** | `C=1.0`, `class_weight=None` |
| Random Forest (Tree Preprocessor) | 0.8214 | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=1` |
| Random Forest (Logistic Preprocessor) | 0.8210 | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=1` |
| Decision Tree (Logistic Preprocessor) | 0.7008 | `max_depth=5`, `min_samples_leaf=5`, `min_samples_split=2` |
| Decision Tree (Tree Preprocessor) | 0.7008 | `max_depth=5`, `min_samples_leaf=5`, `min_samples_split=2` |

### Held-Out Test Performance (`n = 294`, `47` attrition cases)

Missing an actual leaver (False Negative) may be more consequential than conducting an unnecessary retention check-in (False Positive). Therefore, the decision threshold was tuned using 5-fold `TunedThresholdClassifierCV`, optimizing **F2-score** (`tuned_threshold = 0.17143`, CV `F2 = 0.6527`).

| Metric | Default Threshold (`0.5000`) | Tuned F2 Threshold (`0.17143`) |
| --- | ---: | ---: |
| **ROC-AUC** | **0.8153** | **0.8153** |
| **PR-AUC** | **0.5743** | **0.5743** |
| Accuracy | 86.73% | 76.87% |
| Precision (Attrition) | 62.50% | 37.35% |
| **Recall (Attrition)** | 42.55% (`20/47`) | **65.96% (`31/47`)** |
| F1-score | 0.5063 | 0.4769 |
| **F2-score** | 0.4545 | **0.5720** |
| Log Loss | 0.3551 | 0.3551 |
| Brier Score | 0.1002 | 0.1002 |

At the tuned `0.17143` threshold, the test confusion matrix is `TN=195, FP=52, FN=16, TP=31`.

**Interpretation:** Threshold tuning increases recall from `42.55%` to `65.96%`, identifying 11 additional attrition cases out of 47. This comes at the cost of lower precision (`62.50%` to `37.35%`) and lower accuracy. ROC-AUC and PR-AUC remain unchanged because they evaluate ranking performance rather than predictions at a particular classification threshold. Log Loss and Brier Score also remain unchanged because the underlying predicted scores are unchanged.

---

## Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/Dhruvindave/ML-IBM-HR-Attrition-Prediction.git
cd ML-IBM-HR-Attrition-Prediction

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce Training & Evaluation

Run the standalone CLI pipeline to retrain the model, tune the threshold, and regenerate `final_attrition_pipeline.joblib` and `artifacts/metrics.json`:

```bash
python -m src.train
python -m src.evaluate
```

### 3. Run the Streamlit App Locally

```bash
streamlit run app.py
```

### 4. Run with Docker / Docker Compose

```bash
docker compose up --build
```

Or build and run directly with Docker:

```bash
docker build -t ibm-hr-attrition .
docker run -p 8504:8504 ibm-hr-attrition
```

Then open [http://localhost:8504](http://localhost:8504).

---

## Automated Testing & CI

The project uses **pytest** (with **pytest-cov** for coverage reporting) to validate feature engineering, UI record preparation, preprocessing transformations, inference & threshold logic, and reproducible training orchestration using fast, deterministic synthetic fixtures.

### Install Testing Dependencies

Installing the full development environment includes `pytest` and `pytest-cov`:

```bash
pip install -r requirements.txt
```

Or add testing tools on top of the lean runtime requirements:

```bash
pip install -r requirements-app.txt pytest pytest-cov
```

### Run the Test Suite

Run the complete test suite:

```bash
pytest -v
```

Run an individual test module:

```bash
pytest tests/test_features.py -v
```

Run with source-code coverage reporting:

```bash
pytest --cov=src --cov-report=term-missing
```

### What the Test Suite Validates

- [`tests/test_features.py`](tests/test_features.py): `engineer_features()` tenure ratio math, zero-tenure (`YearsAtCompany == 0`) `0.0` ratio safety, `AgeGroup` bin boundaries, `OverTime` interaction flags, schema selection (`FINAL_SELECTED_FEATURES`), immutability, and idempotency.
- [`tests/test_model_utils.py`](tests/test_model_utils.py): `build_employee_record()` single-row DataFrame construction, dataset-level default imputation, explicit UI override preservation, dtypes, and invalid-input handling.
- [`tests/test_preprocessing.py`](tests/test_preprocessing.py): `get_feature_groups()` and `build_preprocessor()` integration via `FunctionTransformer`, unseen categorical handling (`OneHotEncoder(handle_unknown="ignore")`), missing-value imputation, and train/inference transformation consistency.
- [`tests/test_inference.py`](tests/test_inference.py): Pipeline serialization round-trip consistency, single/batch score bounds and class predictions, `resolve_threshold()` / `evaluate_pipeline()` threshold behavior, and `app.py` tuned risk-tier logic (`ATTRITION_THRESHOLD`, `get_risk_tier()`, `get_top_drivers()`).
- [`tests/test_training.py`](tests/test_training.py): `build_model_pipeline()`, `get_candidate_specs()`, `train_and_evaluate()` orchestration (with `GridSearchCV` mocked) on synthetic data, artifact creation, metrics JSON schema, and `random_state` determinism.

### GitHub Actions CI

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) automatically runs on pushes and pull requests to `master`:

1. Checks out the repository and sets up Python 3.12.
2. Installs pinned application and testing dependencies (`requirements-app.txt`, `pytest`, `pytest-cov`).
3. Executes `pytest -v --cov=src --cov-report=term-missing`.
4. Validates the container image build via `docker build -t hr-attrition-test .`.

---

## Tech Stack

- **Language:** Python 3.12
- **Data & Numerics:** Pandas, NumPy
- **Machine Learning:** scikit-learn (`Pipeline`, `ColumnTransformer`, `FunctionTransformer`, `GridSearchCV`, `TunedThresholdClassifierCV`), joblib
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Packaging & Deployment:** Docker, Docker Compose, AWS

---

## Limitations & Responsible Use

- **Dataset Provenance & Licensing:** Uses a redistributed copy (`src/data/employee_attrition.csv`) of the fictional **IBM HR Analytics Employee Attrition & Performance** dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`), created by IBM data scientists for IBM Watson Analytics. Because the original IBM Watson Analytics Community portal is retired, primary IBM license terms remain unverified; public mirrors ([Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), [IBM/employee-attrition-aif360](https://github.com/IBM/employee-attrition-aif360)) list the CSV under ODbL/DbCL. Full provenance and data-relevance analysis is documented in [`docs/problem_specification.md`](docs/problem_specification.md).
- **Synthetic Cross-Sectional Snapshot:** The IBM HR Analytics dataset is a static synthetic dataset without hire/exit timestamps or distinction between voluntary resignation and involuntary turnover, and does not represent Michelin or any real organization's workforce.
- **Uncalibrated Model Scores:** Predicted values are uncalibrated `predict_proba` scores used with an F2-tuned decision threshold (`0.17143`), not calibrated probabilities of future departure. The threshold is specific to this project's evaluation objective and is not a universal HR risk boundary.
- **Non-Causal Explanations:** Log-odds feature contributions reflect learned model associations, not causal impact.
- **Demographic Attributes:** The raw dataset includes `Age`, `Gender`, and `MaritalStatus`; this project is intended for educational and exploratory analysis only and must not be used as an automated employment decision tool.
- **Human Oversight:** Model outputs should not be used as the sole basis for decisions about employees. Any real-world application would require appropriate organizational validation, fairness assessment, governance, and human oversight.
