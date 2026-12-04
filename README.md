# IBM HR Attrition Prediction

An end-to-end machine learning project that predicts employee attrition risk on the IBM HR Analytics dataset (`N = 1,470`, `16.12%` attrition prevalence). It spans exploratory data analysis, reproducible feature engineering inside a `scikit-learn` `Pipeline`, stratified cross-validation model selection, F2-oriented decision threshold tuning, and a containerized Streamlit risk-scoring dashboard.

**[🚀 Live Demo](https://tinyurl.com/v78ebmmj)** · **[GitHub Repository](https://github.com/Dhruvindave/ML-IBM-HR-Attrition-Prediction)**

---

## Key Features

- **Single-Source Feature Engineering (`src/features.py`):** `engineer_features()` is wrapped in a `FunctionTransformer` inside the serialized `scikit-learn` `Pipeline`, eliminating training-serving skew and safely handling `YearsAtCompany == 0` new hires.
- **Reproducible CLI Training & Evaluation (`src/train.py`, `src/evaluate.py`):** Automated 80/20 stratified train/test split, 5-fold stratified `GridSearchCV` model selection (optimizing ROC-AUC strictly on CV), `TunedThresholdClassifierCV` threshold optimization (optimizing F2-score), and JSON metric reporting (`artifacts/metrics.json`).
- **Leakage-Free Preprocessing:** `ColumnTransformer` with missing-value imputation (`SimpleImputer`), scaling (`StandardScaler` for linear models), and `OneHotEncoder(handle_unknown="ignore")`, fit strictly on training folds.
- **Interactive Streamlit Risk Predictor (`app.py`):** Dark-themed UI with risk probability gauge, relative risk vs. dataset baseline, per-employee log-odds feature attribution (`LR coefficient × transformed feature`), and cohort benchmarks.
- **Containerized Deployment (`Dockerfile`, `docker-compose.yml`):** Multi-stage `python:3.12-slim` image running as non-root `appuser` with a read-only root filesystem, healthcheck (`/_stcore/health`), and resource limits on port `8504`.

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

All candidate pipelines are evaluated via **Stratified 5-Fold Cross-Validation** (`random_state=42`) on the training split (`n = 1,176`) optimizing **ROC-AUC**.

### Cross-Validation Model Selection

| Model Variant | CV ROC-AUC | Selected Hyperparameters |
| --- | ---: | --- |
| **Logistic Regression** | **0.8453** | `C=1.0`, `class_weight=None` |
| Random Forest (Logistic Preprocessor) | 0.8118 | `n_estimators=400`, `max_depth=20`, `min_samples_leaf=3` |
| Random Forest (Tree Preprocessor) | 0.8112 | `n_estimators=400`, `max_depth=None`, `min_samples_leaf=3` |
| Decision Tree (Tree Preprocessor) | 0.6772 | `max_depth=5`, `min_samples_leaf=1`, `min_samples_split=10` |
| Decision Tree (Logistic Preprocessor) | 0.6767 | `max_depth=3`, `min_samples_leaf=5`, `class_weight="balanced"` |

### Held-Out Test Performance (`n = 294`, `47` attrition cases)

Because missing an actual leaver (False Negative) is typically costlier than a proactive retention check-in (False Positive), the decision threshold was tuned via 5-fold `TunedThresholdClassifierCV` optimizing **F2-score** (`tuned_threshold = 0.2119`, CV `F2 = 0.6438`).

| Metric | Default Threshold (`0.5000`) | Tuned F2 Threshold (`0.2119`) |
| --- | ---: | ---: |
| **ROC-AUC** | 0.8121 | **0.8121** |
| **PR-AUC** | 0.5762 | **0.5762** |
| **Accuracy** | 87.41% | 80.61% |
| **Precision (Attrition)** | 65.63% | 42.65% |
| **Recall (Attrition)** | 44.68% (`21/47`) | **61.70% (`29/47`)** |
| **F1-score** | 0.5316 | 0.5043 |
| **F2-score** | 0.4773 | **0.5664** |
| **Log Loss** | 0.3573 | 0.3573 |
| **Brier Score** | 0.1008 | 0.1008 |

At the tuned `0.2119` threshold, the test confusion matrix is `TN=208, FP=39, FN=18, TP=29`.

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

## Tech Stack

- **Language:** Python 3.12
- **Data & Numerics:** Pandas, NumPy
- **Machine Learning:** scikit-learn (`Pipeline`, `ColumnTransformer`, `FunctionTransformer`, `GridSearchCV`, `TunedThresholdClassifierCV`), joblib
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Packaging:** Docker, Docker Compose

---

## Limitations & Responsible Use

- **Synthetic Cross-Sectional Snapshot:** The IBM HR Analytics dataset is a static synthetic dataset without hire/exit timestamps or distinction between voluntary resignation and involuntary turnover.
- **Non-Causal Explanations:** Log-odds feature contributions reflect learned model associations, not causal impact.
- **Demographic Attributes:** The raw dataset includes `Age`, `Gender`, and `MaritalStatus`; this project is intended for educational and exploratory analysis only and must not be used as an automated employment decision tool.
