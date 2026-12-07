"""
app.py — IBM HR Attrition Risk Predictor
=========================================
Streamlit front-end for the trained sklearn Pipeline.

Layout:
  • Header with branding
  • Employee profile form (main screen, NOT sidebar)
  • One-click prediction
  • Risk gauge + probability badge
  • Top risk-driver bar chart (model coefficients × feature values)
  • Demographic & tenure context cards
  • Dataset benchmark comparisons (interactive)
  • Footer / methodology note
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

# Make project root (`src.*`) importable without installing the package
ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model_utils import build_employee_record

MODEL_PATH = ROOT / "final_attrition_pipeline.joblib"
DATA_PATH = ROOT / "src" / "data" / "employee_attrition.csv"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

# Fallback values used only if artifacts/metrics.json is unavailable
DEFAULT_ATTRITION_THRESHOLD = 0.17143
DEFAULT_MEDIUM_RISK_THRESHOLD = DEFAULT_ATTRITION_THRESHOLD / 2.0
DEFAULT_HERO_ROC_AUC = 0.8153
DEFAULT_HERO_ACCURACY = 0.7687
DEFAULT_HERO_RECALL = 0.6596

CUSTOM_CSS = """
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f172a 100%);
    color: #e2e8f0;
}
[data-testid="stHeader"] { background: transparent; }

/* ── Hero / title section ── */
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1.05rem;
    margin-top: 0.4rem;
}

/* ── Section headings ── */
.section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 0.6rem;
}

/* ── Form card ── */
.form-card {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 16px;
    padding: 2rem 2.2rem;
    backdrop-filter: blur(8px);
    margin-bottom: 1.5rem;
}

/* ── Metric / result cards ── */
.result-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(129, 140, 248, 0.25);
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    text-align: center;
    margin-bottom: 1rem;
}
.risk-high   { border-color: #f87171; }
.risk-medium { border-color: #fbbf24; }
.risk-low    { border-color: #34d399; }

.risk-pct {
    font-size: 3.4rem;
    font-weight: 800;
    line-height: 1;
}
.risk-high   .risk-pct { color: #f87171; }
.risk-medium .risk-pct { color: #fbbf24; }
.risk-low    .risk-pct { color: #34d399; }

.risk-label {
    font-size: 0.95rem;
    font-weight: 600;
    margin-top: 0.3rem;
    letter-spacing: 0.06em;
}
.risk-high   .risk-label { color: #f87171; }
.risk-medium .risk-label { color: #fbbf24; }
.risk-low    .risk-label { color: #34d399; }

/* ── Info chips ── */
.chip {
    display: inline-block;
    background: rgba(56,189,248,0.12);
    color: #38bdf8;
    border: 1px solid rgba(56,189,248,0.3);
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 0.2rem 0.15rem;
}

/* ── Stat row ── */
.stat-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1rem;
    flex-wrap: wrap;
}
.stat-box {
    flex: 1;
    min-width: 120px;
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(148,163,184,0.15);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: center;
}
.stat-val { font-size: 1.5rem; font-weight: 700; color: #e2e8f0; }
.stat-key { font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Streamlit widget overrides ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stRadio"] label,
div[data-testid="stNumberInput"] label {
    color: #cbd5e1 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}
div[data-baseweb="select"] > div {
    background-color: rgba(15,23,42,0.8) !important;
    border-color: rgba(56,189,248,0.25) !important;
    color: #e2e8f0 !important;
}
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
    color: #38bdf8 !important;
}
/* Submit button */
div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    background: linear-gradient(90deg, #38bdf8, #818cf8) !important;
    color: #0f172a !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 1.5rem !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
}
div[data-testid="stFormSubmitButton"] > button:hover { opacity: 0.88 !important; }

/* ── Divider ── */
.soft-divider {
    border: none;
    border-top: 1px solid rgba(148,163,184,0.12);
    margin: 1.8rem 0;
}
/* ── Disclaimer footer ── */
.footer-note {
    color: #475569;
    font-size: 0.75rem;
    margin-top: 2.5rem;
    text-align: center;
}
</style>
"""


# ──────────────────────────────────────────────────────────────────────────────
# Reusable business logic & configuration helpers (import-safe, no side effects)
# ──────────────────────────────────────────────────────────────────────────────
def read_metrics_file(metrics_path: pathlib.Path = METRICS_PATH) -> dict[str, Any]:
    """Read evaluation metrics JSON from disk if present."""
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return {}


def resolve_thresholds(
    metrics_meta: dict[str, Any] | None = None,
    metrics_path: pathlib.Path = METRICS_PATH,
) -> tuple[float, float]:
    """Return (high_risk_threshold, medium_risk_threshold) from metrics metadata or defaults."""
    meta = read_metrics_file(metrics_path) if metrics_meta is None else metrics_meta
    high = float(meta.get("tuned_threshold", DEFAULT_ATTRITION_THRESHOLD))
    medium = float(meta.get("medium_risk_threshold", high / 2.0))
    return high, medium


def resolve_hero_metrics(metrics_meta: dict[str, Any] | None = None) -> tuple[float, float, float]:
    """Return (roc_auc, accuracy, recall) for the hero summary banner."""
    meta = read_metrics_file() if metrics_meta is None else metrics_meta
    tuned_test_metrics = meta.get("test_evaluation_tuned", {}).get("metrics", {})
    roc_auc = float(tuned_test_metrics.get("roc_auc", DEFAULT_HERO_ROC_AUC))
    accuracy = float(tuned_test_metrics.get("accuracy", DEFAULT_HERO_ACCURACY))
    recall = float(tuned_test_metrics.get("recall", DEFAULT_HERO_RECALL))
    return roc_auc, accuracy, recall


def get_risk_tier(
    prob: float,
    attrition_threshold: float | None = None,
    medium_risk_threshold: float | None = None,
) -> tuple[str, str, str, str]:
    """Map predicted attrition probability to tier label, CSS class, emoji, and gauge color."""
    if attrition_threshold is None or medium_risk_threshold is None:
        default_high, default_med = resolve_thresholds()
        if attrition_threshold is None:
            attrition_threshold = default_high
        if medium_risk_threshold is None:
            medium_risk_threshold = (
                default_med if attrition_threshold == default_high else attrition_threshold / 2.0
            )

    if prob >= attrition_threshold:
        return "High Risk", "risk-high", "🔴", "#f87171"
    if prob >= medium_risk_threshold:
        return "Medium Risk", "risk-medium", "🟡", "#fbbf24"
    return "Low Risk", "risk-low", "🟢", "#34d399"


def prepare_ui_employee_record(ui_inputs: dict[str, Any]) -> pd.DataFrame:
    """Derive tenure estimates from UI fields when omitted and build a validated record."""
    enriched = dict(ui_inputs)
    age = enriched["Age"]
    years_at_company = enriched["YearsAtCompany"]
    enriched.setdefault("TotalWorkingYears", max(years_at_company, age - 22))
    enriched.setdefault("YearsInCurrentRole", min(3, years_at_company))
    enriched.setdefault("YearsWithCurrManager", min(3, years_at_company))
    return build_employee_record(enriched)


def predict_attrition(
    pipeline: Any,
    raw_df: pd.DataFrame,
    threshold: float | None = None,
) -> tuple[float, int]:
    """Run pipeline.predict_proba() on prepared raw inputs and apply binary threshold."""
    if threshold is None:
        threshold, _ = resolve_thresholds()
    prob = float(pipeline.predict_proba(raw_df)[0, 1])
    pred = int(prob >= threshold)
    return prob, pred


def get_top_drivers(pipeline: Any, X_single: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """
    Compute per-feature contribution using LR coefficients × transformed values.
    Returns a DataFrame with columns [feature, contribution, abs_contrib, direction].
    """
    if "feature_engineering" in pipeline.named_steps:
        X_single = pipeline.named_steps["feature_engineering"].transform(X_single)

    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_transformed = pre.transform(X_single)
    feat_names = pre.get_feature_names_out()
    coefs = model.coef_[0]

    contributions = X_transformed[0] * coefs

    driver_df = (
        pd.DataFrame({"feature": feat_names, "contribution": contributions})
        .assign(abs_contrib=lambda d: d["contribution"].abs())
        .sort_values("abs_contrib", ascending=False)
        .head(top_n)
        .copy()
    )
    driver_df["direction"] = np.where(driver_df["contribution"] > 0, "Risk ↑", "Risk ↓")

    # Clean up OHE suffix for display
    driver_df["feature"] = (
        driver_df["feature"]
        .str.replace(r"^categorical__", "", regex=True)
        .str.replace(r"^ordinal__", "", regex=True)
        .str.replace(r"^numeric__", "", regex=True)
        .str.replace("_", " ")
        .str.title()
    )
    return driver_df


# ──────────────────────────────────────────────────────────────────────────────
# Cached resource initialization (invoked at runtime, not import time)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_pipeline(model_path: pathlib.Path = MODEL_PATH):
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_dataset(data_path: pathlib.Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(data_path)


@st.cache_data(show_spinner=False)
def load_metrics(metrics_path: pathlib.Path = METRICS_PATH) -> dict[str, Any]:
    return read_metrics_file(metrics_path)


def initialize_app(
    model_path: pathlib.Path = MODEL_PATH,
    data_path: pathlib.Path = DATA_PATH,
    metrics_path: pathlib.Path = METRICS_PATH,
) -> dict[str, Any]:
    """Load cached pipeline, reference dataset, and threshold/metric configuration."""
    pipeline = load_pipeline(model_path)
    df_ref = load_dataset(data_path)
    metrics_meta = load_metrics(metrics_path)

    attrition_threshold, medium_risk_threshold = resolve_thresholds(
        metrics_meta, metrics_path=metrics_path
    )
    hero_roc_auc, hero_accuracy, hero_recall = resolve_hero_metrics(metrics_meta)

    return {
        "pipeline": pipeline,
        "df_ref": df_ref,
        "metrics_meta": metrics_meta,
        "dataset_attrition_rate": float(df_ref["Attrition"].eq("Yes").mean()),
        "attrition_threshold": attrition_threshold,
        "medium_risk_threshold": medium_risk_threshold,
        "hero_roc_auc": hero_roc_auc,
        "hero_accuracy": hero_accuracy,
        "hero_recall": hero_recall,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Streamlit UI rendering
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    """Configure the Streamlit page and render the interactive HR Attrition app."""
    st.set_page_config(
        page_title="IBM HR Attrition Risk Predictor",
        page_icon="🔮",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    app_state = initialize_app()
    pipeline = app_state["pipeline"]
    df_ref = app_state["df_ref"]
    dataset_attrition_rate = app_state["dataset_attrition_rate"]
    attrition_threshold = app_state["attrition_threshold"]
    medium_risk_threshold = app_state["medium_risk_threshold"]
    hero_roc_auc = app_state["hero_roc_auc"]
    hero_accuracy = app_state["hero_accuracy"]
    hero_recall = app_state["hero_recall"]

    # ── HERO ──────────────────────────────────────────────────────────────────
    col_logo, col_title = st.columns([1, 6])
    with col_logo:
        st.markdown("<div style='padding-top:0.6rem;font-size:3rem;'>🔮</div>",
                    unsafe_allow_html=True)
    with col_title:
        st.markdown(f"""
        <div class="hero-title">IBM HR Attrition Risk Predictor</div>
        <div class="hero-sub">
            Powered by a Logistic Regression pipeline trained on {len(df_ref):,} IBM HR records.
            &nbsp;|&nbsp; ROC-AUC <strong>{hero_roc_auc:.3f}</strong>
            &nbsp;|&nbsp; Accuracy <strong>{hero_accuracy*100:.1f}%</strong>
            &nbsp;|&nbsp; Recall <strong>{hero_recall*100:.1f}%</strong>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)

    # ── FORM ──────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">👤 Employee Profile</div>', unsafe_allow_html=True)
    st.caption("Fill in the employee details below. Non-essential fields are pre-filled with dataset medians.")

    with st.form("prediction_form"):
        st.markdown('<div class="form-card">', unsafe_allow_html=True)

        # ── Row 1 — Identity & Role ───────────────────────────────────────────
        st.markdown("**Identity & Role**")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            age = st.slider("Age", min_value=18, max_value=60, value=36,
                            help="Employee's current age")
        with c2:
            job_role = st.selectbox("Job Role", options=[
                "Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative", "Manager",
                "Sales Representative", "Research Director", "Human Resources"
            ])
        with c3:
            department = st.selectbox("Department", options=[
                "Research & Development", "Sales", "Human Resources"
            ])
        with c4:
            job_level = st.selectbox("Job Level", options=[1, 2, 3, 4, 5],
                                     format_func=lambda x: {
                                         1: "1 — Entry", 2: "2 — Junior", 3: "3 — Mid",
                                         4: "4 — Senior", 5: "5 — Executive"
                                     }[x])

        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

        # ── Row 2 — Compensation & Travel ────────────────────────────────────
        st.markdown("**Compensation & Travel**")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            monthly_income = st.number_input(
                "Monthly Income ($)", min_value=1009, max_value=19999,
                value=4919, step=100,
                help="Gross monthly salary in USD"
            )
        with c2:
            business_travel = st.selectbox("Business Travel", options=[
                "Non-Travel", "Travel_Rarely", "Travel_Frequently"
            ], format_func=lambda x: x.replace("_", " "))
        with c3:
            distance = st.slider("Distance from Home (km)", min_value=1, max_value=29, value=7)
        with c4:
            percent_hike = st.slider("Last Salary Hike (%)", min_value=11, max_value=25, value=14)

        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

        # ── Row 3 — Work Conditions ───────────────────────────────────────────
        st.markdown("**Work Conditions**")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            overtime = st.radio("OverTime", options=["No", "Yes"], horizontal=True,
                                help="Does the employee regularly work overtime?")
        with c2:
            work_life = st.selectbox("Work-Life Balance", options=[1, 2, 3, 4],
                                     index=2,
                                     format_func=lambda x: {
                                         1: "1 — Bad", 2: "2 — Good",
                                         3: "3 — Better", 4: "4 — Best"
                                     }[x])
        with c3:
            env_satisfaction = st.selectbox("Environment Satisfaction", options=[1, 2, 3, 4],
                                            index=2,
                                            format_func=lambda x: {
                                                1: "1 — Low", 2: "2 — Medium",
                                                3: "3 — High", 4: "4 — Very High"
                                            }[x])
        with c4:
            job_satisfaction = st.selectbox("Job Satisfaction", options=[1, 2, 3, 4],
                                            index=3,
                                            format_func=lambda x: {
                                                1: "1 — Low", 2: "2 — Medium",
                                                3: "3 — High", 4: "4 — Very High"
                                            }[x])

        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

        # ── Row 4 — Tenure & Career ───────────────────────────────────────────
        st.markdown("**Tenure & Career**")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            years_at_company = st.slider("Years at Company", min_value=0, max_value=40, value=5)
        with c2:
            years_since_promotion = st.slider("Years Since Last Promotion",
                                              min_value=0, max_value=15, value=1)
        with c3:
            num_companies = st.slider("Num. Previous Companies", min_value=0, max_value=9, value=2,
                                      help="Number of companies worked at before this one")
        with c4:
            training_times = st.slider("Training Sessions Last Year",
                                       min_value=0, max_value=6, value=3)

        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

        # ── Row 5 — Personal ──────────────────────────────────────────────────
        st.markdown("**Personal**")
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            marital_status = st.selectbox("Marital Status",
                                          options=["Single", "Married", "Divorced"])
        with c2:
            education_field = st.selectbox("Education Field", options=[
                "Life Sciences", "Medical", "Marketing",
                "Technical Degree", "Human Resources", "Other"
            ])
        with c3:
            education = st.selectbox("Education Level", options=[1, 2, 3, 4, 5],
                                     index=2,
                                     format_func=lambda x: {
                                         1: "1 — Below College", 2: "2 — College",
                                         3: "3 — Bachelor", 4: "4 — Master",
                                         5: "5 — Doctor"
                                     }[x])
        with c4:
            gender = st.radio("Gender", options=["Male", "Female"], horizontal=True)

        st.markdown("</div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("🔍  Predict Attrition Risk")

    # ── RESULTS ───────────────────────────────────────────────────────────────
    if submitted:
        ui_inputs = {
            "Age":                     age,
            "MonthlyIncome":           monthly_income,
            "BusinessTravel":          business_travel,
            "Department":              department,
            "DistanceFromHome":        distance,
            "Education":               education,
            "EducationField":          education_field,
            "Gender":                  gender,
            "JobLevel":                job_level,
            "JobRole":                 job_role,
            "JobSatisfaction":         job_satisfaction,
            "MaritalStatus":           marital_status,
            "NumCompaniesWorked":      num_companies,
            "OverTime":                overtime,
            "PercentSalaryHike":       percent_hike,
            "TrainingTimesLastYear":   training_times,
            "WorkLifeBalance":         work_life,
            "EnvironmentSatisfaction": env_satisfaction,
            "YearsAtCompany":          years_at_company,
            "YearsSinceLastPromotion": years_since_promotion,
        }

        raw_df = prepare_ui_employee_record(ui_inputs)
        prob, _ = predict_attrition(pipeline, raw_df, threshold=attrition_threshold)
        prob_pct = prob * 100

        # Risk tier based on tuned decision threshold loaded from artifacts/metrics.json
        tier, tier_cls, tier_emoji, gauge_color = get_risk_tier(
            prob,
            attrition_threshold=attrition_threshold,
            medium_risk_threshold=medium_risk_threshold,
        )

        st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">📊 Prediction Results</div>',
                    unsafe_allow_html=True)

        col_result, col_gauge, col_drivers = st.columns([1.2, 1.8, 3])

        with col_result:
            st.markdown(f"""
            <div class="result-card {tier_cls}">
                <div class="risk-pct">{prob_pct:.1f}%</div>
                <div class="risk-label">{tier_emoji} {tier}</div>
                <div style="color:#64748b;font-size:0.75rem;margin-top:0.6rem;">
                    Dataset baseline: {dataset_attrition_rate*100:.1f}% &nbsp;|&nbsp; Threshold: {attrition_threshold*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            rel = prob / dataset_attrition_rate
            rel_label = f"{rel:.1f}×" if rel >= 1 else f"{rel:.2f}×"
            rel_color = "#f87171" if rel >= 2 else "#fbbf24" if rel >= 1 else "#34d399"
            st.markdown(f"""
            <div style="text-align:center;margin-top:0.5rem">
                <span style="font-size:0.8rem;color:#94a3b8;">Relative risk vs average:&nbsp;</span>
                <span style="font-size:1rem;font-weight:700;color:{rel_color}">{rel_label}</span>
            </div>
            """, unsafe_allow_html=True)

        with col_gauge:
            med_pct = medium_risk_threshold * 100
            high_pct = attrition_threshold * 100
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "font": {"size": 32, "color": gauge_color}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#475569",
                             "tickfont": {"color": "#94a3b8", "size": 10}},
                    "bar": {"color": gauge_color, "thickness": 0.25},
                    "bgcolor": "rgba(0,0,0,0)",
                    "bordercolor": "rgba(0,0,0,0)",
                    "steps": [
                        {"range": [0, med_pct],    "color": "rgba(52,211,153,0.12)"},
                        {"range": [med_pct, high_pct], "color": "rgba(251,191,36,0.12)"},
                        {"range": [high_pct, 100], "color": "rgba(248,113,113,0.12)"},
                    ],
                    "threshold": {
                        "line": {"color": "#e2e8f0", "width": 2},
                        "thickness": 0.75,
                        "value": high_pct,
                    },
                },
                title={"text": "Attrition Probability",
                       "font": {"color": "#94a3b8", "size": 13}},
            ))
            fig_gauge.update_layout(
                height=230,
                margin=dict(t=30, b=0, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_drivers:
            try:
                driver_df = get_top_drivers(pipeline, raw_df, top_n=8)
                colors = ["#f87171" if d == "Risk ↑" else "#34d399"
                          for d in driver_df["direction"]]
                fig_drivers = go.Figure(go.Bar(
                    x=driver_df["contribution"],
                    y=driver_df["feature"],
                    orientation="h",
                    marker_color=colors,
                    text=driver_df["direction"],
                    textposition="auto",
                ))
                fig_drivers.update_layout(
                    title={"text": "Top Risk Drivers (LR coefficient × feature value)",
                           "font": {"color": "#94a3b8", "size": 12}},
                    xaxis={"title": "Contribution to Log-Odds",
                           "gridcolor": "rgba(148,163,184,0.1)",
                           "color": "#94a3b8"},
                    yaxis={"autorange": "reversed", "color": "#e2e8f0",
                           "tickfont": {"size": 11}},
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=270,
                    margin=dict(t=40, b=10, l=10, r=10),
                )
                st.plotly_chart(fig_drivers, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not compute risk drivers: {e}")

        # ── Context chips ─────────────────────────────────────────────────────
        chips_html = "".join([
            f'<span class="chip">{c}</span>' for c in [
                f"Age {age}", f"{marital_status}", f"{job_role}",
                f"{'OT: Yes' if overtime == 'Yes' else 'No OT'}",
                f"${monthly_income:,}/mo", f"{business_travel.replace('_',' ')}",
                f"{years_at_company}yr tenure", f"Promoted {years_since_promotion}yr ago",
            ]
        ])
        st.markdown(f"<div style='margin-top:0.5rem'>{chips_html}</div>",
                    unsafe_allow_html=True)

        # ── Dataset benchmarks ────────────────────────────────────────────────
        st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">📈 Contextual Benchmarks</div>',
                    unsafe_allow_html=True)
        st.caption("How this employee compares to the training dataset across key attrition signals.")

        bench_col1, bench_col2 = st.columns(2)

        with bench_col1:
            role_rates = (
                df_ref.groupby("JobRole")["Attrition"]
                .apply(lambda s: s.eq("Yes").mean() * 100)
                .reset_index(name="AttritionRate")
                .sort_values("AttritionRate")
            )
            colors_role = [
                "#38bdf8" if r == job_role else "rgba(56,189,248,0.3)"
                for r in role_rates["JobRole"]
            ]
            fig_role = px.bar(
                role_rates, x="AttritionRate", y="JobRole", orientation="h",
                title=f"Attrition Rate by Job Role (highlighted: {job_role})",
                labels={"AttritionRate": "Attrition %", "JobRole": ""},
            )
            fig_role.update_traces(marker_color=colors_role)
            fig_role.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                title_font_color="#94a3b8",
                title_font_size=12,
                xaxis={"gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                yaxis={"color": "#e2e8f0", "tickfont": {"size": 10}},
                height=300,
                margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_role, use_container_width=True)

        with bench_col2:
            stayed = df_ref[df_ref["Attrition"] == "No"]["MonthlyIncome"]
            left = df_ref[df_ref["Attrition"] == "Yes"]["MonthlyIncome"]
            fig_income = go.Figure()
            fig_income.add_trace(go.Histogram(
                x=stayed, name="Stayed", opacity=0.6,
                marker_color="#34d399", nbinsx=30,
            ))
            fig_income.add_trace(go.Histogram(
                x=left, name="Left", opacity=0.6,
                marker_color="#f87171", nbinsx=30,
            ))
            fig_income.add_vline(
                x=monthly_income, line_dash="dash",
                line_color="#38bdf8", line_width=2,
                annotation_text=f"  This employee: ${monthly_income:,}",
                annotation_font_color="#38bdf8",
                annotation_font_size=11,
            )
            fig_income.update_layout(
                barmode="overlay",
                title={"text": "Monthly Income Distribution: Stayed vs Left",
                       "font": {"color": "#94a3b8", "size": 12}},
                xaxis={"title": "Monthly Income ($)",
                       "gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                yaxis={"title": "Count",
                       "gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                legend_font_color="#e2e8f0",
                height=300,
                margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_income, use_container_width=True)

        bench_col3, bench_col4 = st.columns(2)

        with bench_col3:
            ot_rates = (
                df_ref.groupby("OverTime")["Attrition"]
                .apply(lambda s: s.eq("Yes").mean() * 100)
                .reset_index(name="AttritionRate")
            )
            colors_ot = [
                "#38bdf8" if r == overtime else "rgba(56,189,248,0.3)"
                for r in ot_rates["OverTime"]
            ]
            fig_ot = px.bar(
                ot_rates, x="OverTime", y="AttritionRate",
                title=f"Attrition Rate by OverTime (this employee: {overtime})",
                labels={"AttritionRate": "Attrition %", "OverTime": "OverTime"},
                color_discrete_sequence=["#38bdf8"],
            )
            fig_ot.update_traces(marker_color=colors_ot)
            fig_ot.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                title_font_color="#94a3b8",
                title_font_size=12,
                xaxis={"gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                yaxis={"gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                height=260,
                margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_ot, use_container_width=True)

        with bench_col4:
            ms_rates = (
                df_ref.groupby("MaritalStatus")["Attrition"]
                .apply(lambda s: s.eq("Yes").mean() * 100)
                .reset_index(name="AttritionRate")
            )
            colors_ms = [
                "#38bdf8" if r == marital_status else "rgba(56,189,248,0.3)"
                for r in ms_rates["MaritalStatus"]
            ]
            fig_ms = px.bar(
                ms_rates, x="MaritalStatus", y="AttritionRate",
                title=f"Attrition Rate by Marital Status (this employee: {marital_status})",
                labels={"AttritionRate": "Attrition %", "MaritalStatus": "Marital Status"},
            )
            fig_ms.update_traces(marker_color=colors_ms)
            fig_ms.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                title_font_color="#94a3b8",
                title_font_size=12,
                xaxis={"gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                yaxis={"gridcolor": "rgba(148,163,184,0.1)", "color": "#94a3b8"},
                height=260,
                margin=dict(t=40, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_ms, use_container_width=True)

        # ── Quick-stat summary row ────────────────────────────────────────────
        st.markdown("<hr class='soft-divider'>", unsafe_allow_html=True)
        role_avg_income = df_ref[df_ref["JobRole"] == job_role]["MonthlyIncome"].median()
        dept_attrition = df_ref[df_ref["Department"] == department]["Attrition"].eq("Yes").mean() * 100
        role_attrition = df_ref[df_ref["JobRole"] == job_role]["Attrition"].eq("Yes").mean() * 100

        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-box">
                <div class="stat-val">{prob_pct:.1f}%</div>
                <div class="stat-key">Predicted Risk</div>
            </div>
            <div class="stat-box">
                <div class="stat-val">{dataset_attrition_rate*100:.1f}%</div>
                <div class="stat-key">Dataset Average</div>
            </div>
            <div class="stat-box">
                <div class="stat-val">{role_attrition:.1f}%</div>
                <div class="stat-key">{job_role[:16]} Rate</div>
            </div>
            <div class="stat-box">
                <div class="stat-val">{dept_attrition:.1f}%</div>
                <div class="stat-key">{department[:12]} Dept Rate</div>
            </div>
            <div class="stat-box">
                <div class="stat-val">${role_avg_income:,.0f}</div>
                <div class="stat-key">Role Median Income</div>
            </div>
            <div class="stat-box">
                <div class="stat-val">${monthly_income:,}</div>
                <div class="stat-key">This Employee</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── FOOTER ────────────────────────────────────────────────────────────────
    st.markdown("""
    <p class="footer-note">
        🔬 <strong>Methodology:</strong> Logistic Regression trained on IBM HR Analytics dataset (1,470 records,
        80/20 stratified split, random_state=42). Preprocessing via sklearn ColumnTransformer
        (ordinal passthrough + StandardScaler, numeric SimpleImputer + StandardScaler,
        categorical SimpleImputer + OneHotEncoder). Risk drivers computed as
        <em>LR coefficient × transformed feature value</em> (log-odds contribution).
        This tool is for demonstration and educational purposes only.
    </p>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
