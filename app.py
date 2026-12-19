# ==============================================================================
# APPLICATION: app.py (Production Release — 2-Column Bedside Monitor, OOD Guardrails,
#              Unified Leak-Free OOF Age Policies, 2D Risk Contours,
#              4-Hr BP Trajectory, DCA/OOF Fairness & Monotonicity Audit)
# PROJECT: Intradialytic Hypotension (IDH) Clinical Decision Support System
# LAUNCH COMMAND:
#   streamlit run app.py
# ==============================================================================

import os
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots
from pydantic import ValidationError
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.models.inference import InferenceEngine
from src.pdf_report import build_bedside_handoff_pdf, build_ward_triage_pdf

warnings.filterwarnings("ignore")

# ==============================================================================
# PAGE CONFIGURATION & CLINICAL DESIGN SYSTEM
# ==============================================================================
st.set_page_config(
    page_title="IDH Clinical Decision Support System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        padding: 14px 20px;
        border-radius: 10px;
        background: linear-gradient(90deg, rgba(37, 99, 235, 0.12) 0%, rgba(16, 185, 129, 0.10) 100%);
        border: 1px solid rgba(148, 163, 184, 0.28);
        margin-bottom: 12px;
    }
    .hero-title {
        font-size: 1.42rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.3;
    }
    .hero-sub {
        font-size: 0.88rem;
        opacity: 0.85;
        margin-top: 3px;
        margin-bottom: 0;
    }
    .alert-danger {
        padding: 13px 16px;
        border-radius: 8px;
        background-color: rgba(220, 38, 38, 0.13);
        border-left: 5px solid #dc2626;
        margin-bottom: 10px;
        line-height: 1.45;
    }
    .alert-safe {
        padding: 13px 16px;
        border-radius: 8px;
        background-color: rgba(16, 185, 129, 0.13);
        border-left: 5px solid #10b981;
        margin-bottom: 10px;
        line-height: 1.45;
    }
    .alert-warning {
        padding: 13px 16px;
        border-radius: 8px;
        background-color: rgba(245, 158, 11, 0.15);
        border-left: 5px solid #f59e0b;
        margin-bottom: 10px;
        line-height: 1.45;
    }
    .rx-box {
        padding: 14px 16px;
        border-radius: 8px;
        background-color: rgba(37, 99, 235, 0.10);
        border-left: 5px solid #2563eb;
        margin-top: 8px;
        margin-bottom: 10px;
        line-height: 1.5;
    }
    .hemo-pill {
        padding: 8px 10px;
        border-radius: 7px;
        background-color: rgba(148, 163, 184, 0.13);
        border: 1px solid rgba(148, 163, 184, 0.25);
        font-size: 0.86rem;
        text-align: center;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED BACKEND & ARTIFACT LOADERS
# ==============================================================================
@st.cache_resource
def load_inference_engine() -> InferenceEngine:
    return InferenceEngine("models/champion_inference_pipeline.joblib")


@st.cache_resource
def load_clinical_artifacts():
    required_files = [
        "models/tuned_models_bundle.pkl",
        "models/shap_bundle.pkl",
        "models/counterfactual_bundle.pkl",
        "models/fairness_bundle.pkl",
        "models/calibration_bundle.pkl",
    ]
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(
            f"Missing required model artifacts: {missing}. "
            "Ensure all pipeline modules (including src/calibration_audit.py) have been run."
        )

    tuned_bundle = joblib.load("models/tuned_models_bundle.pkl")
    shap_bundle = joblib.load("models/shap_bundle.pkl")
    cf_bundle = joblib.load("models/counterfactual_bundle.pkl")
    fairness_bundle = joblib.load("models/fairness_bundle.pkl")
    calibration_bundle = joblib.load("models/calibration_bundle.pkl")
    return tuned_bundle, shap_bundle, cf_bundle, fairness_bundle, calibration_bundle


@st.cache_resource
def load_utility_audit_bundle(
    bundle_path: str = "models/utility_audit_bundle.pkl",
    fatigue_csv_path: str = "reports/ward_alert_fatigue.csv",
    fairness_csv_path: str = "reports/oof_fairness_audit.csv",
) -> dict:
    """Loads Tab 5 utility & OOF fairness artifacts once for app-wide policy unification."""
    fatigue_df = None
    fairness_df = None
    meta = {}

    b_path = Path(bundle_path)
    if b_path.exists():
        try:
            bundle = joblib.load(b_path)
            fatigue_df = bundle.get("fatigue_df")
            fairness_df = bundle.get("oof_fairness_df")
            meta = bundle.get("oof_meta", {}) or {}
        except Exception:
            pass

    f_csv = Path(fatigue_csv_path)
    if fatigue_df is None and f_csv.exists():
        fatigue_df = pd.read_csv(f_csv)

    oof_csv = Path(fairness_csv_path)
    if fairness_df is None and oof_csv.exists():
        fairness_df = pd.read_csv(oof_csv)

    return {
        "fatigue_df": fatigue_df,
        "oof_fairness_df": fairness_df,
        "oof_meta": meta,
    }


@st.cache_resource
def load_monotone_estimator() -> tuple[object | None, str | None]:
    """Searches saved model bundles for a fitted Monotone-Constrained LightGBM estimator."""
    candidate_paths = (
        Path("models/monotonicity_benchmark_bundle.pkl"),
        Path("models/monotonicity_bundle.pkl"),
        Path("models/utility_audit_bundle.pkl"),
    )
    preferred_keys = (
        "monotone_model",
        "monotone_estimator",
        "monotone_lgbm",
        "mono_model",
        "model_monotone",
        "monotone_pipeline",
    )
    for path in candidate_paths:
        if not path.exists():
            continue
        try:
            obj = joblib.load(path)
        except Exception:
            continue
        if isinstance(obj, dict):
            for k in preferred_keys:
                cand = obj.get(k)
                if cand is not None and hasattr(cand, "predict_proba"):
                    return cand, f"{path.name}['{k}']"
            for k, cand in obj.items():
                if "mono" in str(k).lower() and hasattr(cand, "predict_proba"):
                    return cand, f"{path.name}['{k}']"
        elif hasattr(obj, "predict_proba"):
            return obj, path.name
    return None, None


@st.cache_resource
def load_shap_explainer(_engine):
    model = _engine.pipeline[-1]
    return shap.TreeExplainer(model)


try:
    engine = load_inference_engine()
    tuned_bundle, shap_bundle, cf_bundle, fairness_bundle, calibration_bundle = load_clinical_artifacts()
    utility_bundle = load_utility_audit_bundle()
except Exception as exc:
    st.error(f"Failed to initialize CDSS backend: {exc}")
    st.stop()

# Unpack unified Champion model and holdout cohort
X_test = tuned_bundle["X_test"]
y_test = tuned_bundle["y_test"]
champ_data = tuned_bundle["models"]["LightGBM (Weighted)"]
champion_model = champ_data["best_estimator"]
y_prob_test = champ_data["y_prob_test"]

base_clinical_thresh = float(engine.clinical_threshold)  # 0.47
max_f1_thresh = float(engine.max_f1_threshold)           # 0.53

archetypes = shap_bundle["archetypes"]
importance_df = shap_bundle["importance_df"]

actionable_levers = cf_bundle["actionable_levers"]
lever_grids = cf_bundle["lever_grids"]
lever_display_names = cf_bundle["lever_display_names"]
lever_summary_df = cf_bundle["lever_summary_df"]
cf_rows_dict = cf_bundle["cf_rows_dict"]

# Normalize legacy "051" column names on load while keeping backward compatibility with older .pkl files
cf_df = cf_bundle["cf_df"].rename(columns={"Rescued_Below_051": "Rescued_Below_Cutoff"})
audit_df = fairness_bundle["audit_df"].rename(columns={"Recall_051_Pct": "Recall_Baseline_Pct"})
disparity_df = fairness_bundle["disparity_df"].rename(
    columns={"Recall_051_Disparity_Pct": "Recall_Baseline_Disparity_Pct"}
)

brier_score = float(calibration_bundle["brier_score"])
ece_score = float(calibration_bundle["ece"])
rel_df = calibration_bundle["reliability_df"]
ci_df = calibration_bundle["bootstrap_ci_df"]
age_mit_df = calibration_bundle["age_mitigation_df"]
age_disp_before = float(calibration_bundle["age_recall_disparity_before"])
age_disp_after = float(calibration_bundle["age_recall_disparity_after"])

feature_names = list(X_test.columns)
PLOTLY_CFG = {"displayModeBar": False}

AGE_QUARTILE_LABELS = ["Q1 (Youngest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Eldest)"]

SUBGROUP_ORDER = {
    "Patient Sex": ["Female (2)", "Male (1)"],
    "Age Cohort": AGE_QUARTILE_LABELS,
    "Fluid Overload Tier": ["Low Fluid Gain", "Moderate Fluid Gain", "High Fluid Overload"],
}

POLICY_UNIFORM = f"Uniform ({base_clinical_thresh:.2f})"
POLICY_OOF_QUARTILES = "Leak-Free OOF Quartiles"
POLICY_SMOOTH_OOF = "Smooth OOF Age Curve"
POLICY_OPTIONS = [POLICY_UNIFORM, POLICY_OOF_QUARTILES, POLICY_SMOOTH_OOF]

CLINICAL_FEATURE_LABELS = {
    "Systolic_BP": "Systolic BP (Pre-Dialysis)",
    "Diastolic_BP": "Diastolic BP (Pre-Dialysis)",
    "Pulse": "Heart Rate (Pulse)",
    "Pulse_Pressure": "Pulse Pressure (SBP − DBP)",
    "Mean_Arterial_Pressure": "Mean Arterial Pressure (MAP)",
    "Shock_Index": "Shock Index (Pulse / SBP)",
    "Pulse_BP_Ratio": "Pulse-to-BP Ratio",
    "Dry_Weight": "Target Dry Weight",
    "Pre_Weight": "Pre-Dialysis Weight",
    "Weight_Gain": "Fluid Weight Gain (IDWG)",
    "Relative_Weight_Gain": "Relative Fluid Gain (% Dry Wt)",
    "Transmembrane_Pressure": "Transmembrane Pressure (TMP)",
    "TMP_Weight_Ratio": "TMP-to-Weight Ratio",
    "BP_Weight_Interaction": "BP × Weight Interaction",
    "Dialysate_Temperature": "Dialysate Temp (°C)",
    "Blood_Flow": "Blood Flow Rate (Qb)",
    "Dialysate_Flow": "Dialysate Flow Rate (Qd)",
    "Dialysate_Conductivity": "Dialysate Conductivity",
    "Arterial_Pressure": "Arterial Line Pressure",
    "Venous_Pressure": "Venous Line Pressure",
    "Patient_Temperature": "Body Temperature",
    "Age": "Patient Age",
}


# ==============================================================================
# UNIFIED LEAK-FREE OOF POLICY CONTEXT (SHARED ACROSS TABS 1, 2, 4 & 5)
# ==============================================================================
def build_oof_policy_context(u_bundle: dict, default_t: float) -> dict:
    """Derives app-wide quartile boundaries, OOF thresholds & smooth curve anchors from Tab 5 artifacts."""
    meta = u_bundle.get("oof_meta", {}) or {}
    oof_df = u_bundle.get("oof_fairness_df")

    raw_cuts = meta.get("train_quartile_cutoffs_yrs") or [59.0, 70.0, 79.0]
    q_cuts = [float(x) for x in raw_cuts]

    default_oof_q = {
        "Q1 (Youngest)": 0.31,
        "Q2 (Lower-Mid)": default_t,
        "Q3 (Upper-Mid)": 0.39,
        "Q4 (Eldest)": 0.37,
    }
    raw_oof_q = meta.get("oof_thresholds") or default_oof_q
    oof_q_thresholds = {lbl: float(raw_oof_q.get(lbl, default_t)) for lbl in AGE_QUARTILE_LABELS}

    # Build smooth piecewise-linear age curve anchored at quartile midpoints using Smooth OOF cohort means
    smooth_defaults = {
        "Q1 (Youngest)": 0.340,
        "Q2 (Lower-Mid)": 0.448,
        "Q3 (Upper-Mid)": 0.394,
        "Q4 (Eldest)": 0.373,
    }
    if oof_df is not None and not oof_df.empty:
        s_rows = oof_df[oof_df["Policy"].astype(str).str.contains("Smooth OOF", case=False, na=False)]
        for _, r in s_rows.iterrows():
            lbl = str(r["Age_Cohort"])
            if lbl in smooth_defaults:
                smooth_defaults[lbl] = float(r["Mean_Threshold"])

    q1_max, q2_max, q3_max = q_cuts[0], q_cuts[1], q_cuts[2]
    smooth_age_knots = [q1_max - 10.0, (q1_max + q2_max) / 2.0, (q2_max + q3_max) / 2.0, q3_max + 8.0]
    smooth_thresh_knots = [smooth_defaults[lbl] for lbl in AGE_QUARTILE_LABELS]

    return {
        "has_artifact": bool(meta.get("oof_thresholds") and oof_df is not None and not oof_df.empty),
        "q_cuts": q_cuts,
        "oof_q_thresholds": oof_q_thresholds,
        "smooth_mean_map": smooth_defaults,
        "smooth_age_knots": smooth_age_knots,
        "smooth_thresh_knots": smooth_thresh_knots,
        "oof_fairness_df": oof_df,
        "fatigue_df": u_bundle.get("fatigue_df"),
    }


policy_ctx = build_oof_policy_context(utility_bundle, base_clinical_thresh)


def get_age_quartile_label(age_years: float, ctx: dict) -> str:
    q1_max, q2_max, q3_max = ctx["q_cuts"]
    age_f = float(age_years)
    if age_f <= q1_max:
        return "Q1 (Youngest)"
    if age_f <= q2_max:
        return "Q2 (Lower-Mid)"
    if age_f <= q3_max:
        return "Q3 (Upper-Mid)"
    return "Q4 (Eldest)"


def get_effective_safety_cutoff(age_years: float, active_policy: str, ctx: dict) -> tuple[float, str]:
    """Returns calibrated safety cutoff and short tag for the selected app-wide policy."""
    if active_policy == POLICY_UNIFORM:
        return base_clinical_thresh, f"Uniform ({base_clinical_thresh:.2f})"

    q_label = get_age_quartile_label(age_years, ctx)
    q_short = q_label.split()[0]

    if active_policy == POLICY_SMOOTH_OOF:
        t_val = float(np.interp(float(age_years), ctx["smooth_age_knots"], ctx["smooth_thresh_knots"]))
        t_rounded = round(t_val, 3)
        return t_rounded, f"Smooth OOF {q_short} ({t_rounded:.3f})"

    # Default: Leak-Free OOF Quartiles
    t_val = float(ctx["oof_q_thresholds"].get(q_label, base_clinical_thresh))
    return t_val, f"OOF {q_short} ({t_val:.2f})"


def get_policy_fairness_slice(oof_df: pd.DataFrame | None, keyword: str) -> pd.DataFrame | None:
    """Extracts and sorts Q1-Q4 rows from oof_fairness_df matching a policy keyword."""
    if oof_df is None or oof_df.empty:
        return None
    sub = oof_df[oof_df["Policy"].astype(str).str.contains(keyword, case=False, na=False)].copy()
    if sub.empty:
        return None
    sub["Age_Cohort"] = pd.Categorical(sub["Age_Cohort"], categories=AGE_QUARTILE_LABELS, ordered=True)
    return sub.sort_values("Age_Cohort").reset_index(drop=True)


# ==============================================================================
# LIVE TREESHAP, 2D CONTOUR, 4-HR BP TRAJECTORY & HANDOFF HELPERS
# ==============================================================================
def explain_patient_live(_engine, explainer, raw_patient_dict: dict, top_n: int = 8) -> pd.DataFrame:
    raw_df = pd.DataFrame([raw_patient_dict])[_engine.expected_features]
    preprocessor = _engine.pipeline[:-1]
    X_trans = preprocessor.transform(raw_df)

    if isinstance(X_trans, pd.DataFrame):
        feat_cols = list(X_trans.columns)
        X_vals = X_trans
    else:
        feat_cols = list(_engine.pipeline[-1].feature_name_)
        X_vals = pd.DataFrame(X_trans, columns=feat_cols)

    shap_vals = explainer.shap_values(X_vals)
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1])[0]
    else:
        sv_arr = np.asarray(shap_vals)
        sv = sv_arr[0, :, 1] if sv_arr.ndim == 3 else sv_arr[0]

    impact_df = pd.DataFrame({
        "Feature": feat_cols,
        "SHAP_Impact": sv,
        "Abs_Impact": np.abs(sv),
    }).sort_values("Abs_Impact", ascending=False).head(top_n)

    impact_df["Label"] = impact_df["Feature"].map(
        lambda c: CLINICAL_FEATURE_LABELS.get(c, c.replace("_", " "))
    )
    return impact_df.sort_values("SHAP_Impact", ascending=True)


def build_risk_gauge_plotly(prob: float, clin_t: float, f1_t: float) -> go.Figure:
    bar_color = "#dc2626" if prob >= f1_t else ("#f59e0b" if prob >= clin_t else "#10b981")

    fig = go.Figure()
    fig.add_vrect(x0=0.0, x1=clin_t, fillcolor="#10b981", opacity=0.14, line_width=0)
    fig.add_vrect(x0=clin_t, x1=f1_t, fillcolor="#f59e0b", opacity=0.22, line_width=0)
    fig.add_vrect(x0=f1_t, x1=1.0, fillcolor="#dc2626", opacity=0.12, line_width=0)

    fig.add_trace(go.Bar(
        x=[prob],
        y=["IDH Risk"],
        orientation="h",
        marker=dict(color=bar_color, line=dict(color="rgba(15,23,42,0.55)", width=1.2)),
        width=0.46,
        text=[f"  {prob:.1%}"],
        textposition="outside",
        textfont=dict(size=13),
        hovertemplate="Predicted Crash Risk: <b>%{x:.2%}</b><extra></extra>",
    ))

    fig.add_vline(x=clin_t, line_dash="dash", line_color="#d97706", line_width=2)
    fig.add_vline(x=f1_t, line_dash="dot", line_color="#dc2626", line_width=2)

    fig.add_annotation(
        x=clin_t, y=1.18, yref="paper", text=f"Safety ({clin_t:.0%})",
        showarrow=False, xanchor="right", font=dict(size=11, color="#d97706"),
    )
    fig.add_annotation(
        x=f1_t, y=1.18, yref="paper", text=f"High Risk ({f1_t:.0%})",
        showarrow=False, xanchor="left", font=dict(size=11, color="#dc2626"),
    )

    fig.update_layout(
        height=112,
        margin=dict(l=8, r=42, t=24, b=22),
        xaxis=dict(range=[0, 1.06], tickformat=".0%", gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def build_shap_figure(impact_df: pd.DataFrame, title_txt: str = "Why Did the AI Flag This Score?") -> go.Figure:
    colors = ["#ef4444" if v > 0 else "#14b8a6" for v in impact_df["SHAP_Impact"]]
    max_abs = max(float(impact_df["Abs_Impact"].max()), 0.15)

    fig = go.Figure(go.Bar(
        x=impact_df["SHAP_Impact"],
        y=impact_df["Label"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.2f}" for v in impact_df["SHAP_Impact"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Risk Contribution: %{x:+.3f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title_txt, font=dict(size=14)),
        xaxis=dict(
            title="Risk Contribution (Red = Increases Risk | Teal = Protective)",
            range=[-max_abs * 1.28, max_abs * 1.28],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748b",
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis=dict(title="", tickfont=dict(size=11.5)),
        height=315,
        margin=dict(l=10, r=30, t=38, b=32),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_2d_risk_contour_live(
    _engine: InferenceEngine,
    base_payload: dict,
    safety_cutoff: float,
    rx_changes: dict | None = None,
) -> go.Figure:
    """Evaluates a 2D operating grid (Dialysate Temp vs. Blood Flow) for the active patient."""
    temps = np.linspace(35.0, 37.5, 11)
    qbs = np.linspace(200.0, 450.0, 11)

    grid_records = []
    for t_val in temps:
        for q_val in qbs:
            grid_records.append({
                **base_payload,
                "Dialysate_Temperature": float(t_val),
                "Blood_Flow": float(q_val),
            })

    preds = _engine.predict_batch(grid_records)
    z_probs = np.array([p.crash_probability for p in preds]).reshape(len(temps), len(qbs))

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=qbs,
        y=temps,
        z=z_probs,
        colorscale=[
            [0.0, "#10b981"],
            [safety_cutoff, "#fde047"],
            [1.0, "#dc2626"],
        ],
        zmin=0.0,
        zmax=1.0,
        contours=dict(
            coloring="heatmap",
            showlabels=True,
            labelfont=dict(size=10, color="#0f172a"),
        ),
        colorbar=dict(title="Crash Risk", tickformat=".0%", len=0.82),
        showlegend=False,
        hovertemplate="Blood Flow: %{x:.0f} mL/min<br>Dialysate Temp: %{y:.2f} °C<br>Risk: <b>%{z:.1%}</b><extra></extra>",
    ))

    fig.add_trace(go.Contour(
        x=qbs,
        y=temps,
        z=z_probs,
        contours=dict(start=safety_cutoff, end=safety_cutoff, size=0.01, coloring="none"),
        line=dict(color="#0f172a", width=2.5, dash="dash"),
        showscale=False,
        showlegend=True,
        name=f"Cutoff ({safety_cutoff:.0%})",
        hoverinfo="skip",
    ))

    cur_qb = float(base_payload["Blood_Flow"])
    cur_dt = float(base_payload["Dialysate_Temperature"])
    fig.add_trace(go.Scatter(
        x=[cur_qb],
        y=[cur_dt],
        mode="markers+text",
        marker=dict(size=14, color="#111827", symbol="star", line=dict(color="white", width=1.5)),
        text=["Current"],
        textposition="top center",
        textfont=dict(size=11, color="#111827"),
        name="Current",
    ))

    if rx_changes:
        new_qb = float(rx_changes.get("Blood_Flow", cur_qb))
        new_dt = float(rx_changes.get("Dialysate_Temperature", cur_dt))
        fig.add_trace(go.Scatter(
            x=[new_qb],
            y=[new_dt],
            mode="markers+text",
            marker=dict(size=13, color="#2563eb", symbol="diamond", line=dict(color="white", width=1.5)),
            text=["AI Rx"],
            textposition="bottom center",
            textfont=dict(size=11, color="#1d4ed8"),
            name="AI Rx",
        ))

    fig.update_layout(
        title=dict(text="2D Machine Operating Risk Map (Temp vs. Blood Flow)", font=dict(size=14)),
        xaxis=dict(title=dict(text="Blood Flow Rate — Qb (mL/min)", standoff=10)),
        yaxis=dict(title="Dialysate Temp (°C)"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        height=340,
        margin=dict(l=10, r=15, t=38, b=85),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_4hr_bp_trajectory_plotly(
    sbp_start: float,
    orig_prob: float,
    safety_cutoff: float = 0.47,
    rx_prob: float | None = None,
) -> go.Figure:
    """Projects a simulated 4-hour intradialytic Systolic BP trajectory aligned with KDOQI (-20 mmHg)."""
    hours = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    strain_profile = np.array([0.00, 0.18, 0.36, 0.58, 0.80, 0.96, 1.00, 0.92, 0.85])

    kdoqi_floor = sbp_start - 20.0

    def projected_max_drop(prob: float) -> float:
        if prob < safety_cutoff:
            return 4.0 + 15.0 * (prob / max(safety_cutoff, 1e-6))
        excess = (prob - safety_cutoff) / max(1.0 - safety_cutoff, 1e-6)
        return 20.5 + 34.5 * excess

    max_drop_base = projected_max_drop(orig_prob)
    sbp_base = np.maximum(35.0, sbp_start - max_drop_base * strain_profile)
    is_alert = orig_prob >= safety_cutoff

    fig = go.Figure()
    fig.add_hline(y=kdoqi_floor, line_dash="dash", line_color="#dc2626", line_width=1.8)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#dc2626", width=2, dash="dash"),
        name=f"KDOQI Floor (-20 mmHg: {kdoqi_floor:.0f})",
    ))

    fig.add_trace(go.Scatter(
        x=hours,
        y=sbp_base,
        mode="lines+markers",
        line=dict(color="#ef4444" if is_alert else "#10b981", width=2.8),
        marker=dict(size=6),
        name=f"Baseline ({orig_prob:.0%})",
        hovertemplate="Hour %{x:.1f}: <b>%{y:.0f} mmHg</b><extra></extra>",
    ))

    min_y_data = float(np.min(sbp_base))
    if rx_prob is not None and rx_prob < orig_prob:
        max_drop_rx = projected_max_drop(rx_prob)
        sbp_rx = np.maximum(38.0, sbp_start - max_drop_rx * strain_profile)
        min_y_data = min(min_y_data, float(np.min(sbp_rx)))
        fig.add_trace(go.Scatter(
            x=hours,
            y=sbp_rx,
            mode="lines+markers",
            line=dict(color="#10b981", width=2.8, dash="solid"),
            marker=dict(size=6),
            name=f"AI-Stabilized ({rx_prob:.0%})",
            hovertemplate="Hour %{x:.1f}: <b>%{y:.0f} mmHg</b><extra></extra>",
        ))

    y_min = max(30.0, min(min_y_data, kdoqi_floor) - 8.0)
    y_max = sbp_start + 10.0

    fig.update_layout(
        title=dict(text="Simulated 4-Hour Intradialytic Systolic BP Trajectory", font=dict(size=14)),
        xaxis=dict(title=dict(text="Dialysis Session Time (Hours)", standoff=10), tickvals=[0, 1, 2, 3, 4]),
        yaxis=dict(title="Projected Systolic BP (mmHg)", range=[y_min, y_max], gridcolor="rgba(148,163,184,0.18)"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        height=340,
        margin=dict(l=10, r=15, t=38, b=85),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_before_after_plotly(orig_p: float, sim_p: float, cutoff: float) -> go.Figure:
    labels = ["Simulated Risk", "Baseline Risk"]
    vals = [sim_p, orig_p]
    colors = [
        "#dc2626" if sim_p >= cutoff else "#10b981",
        "#dc2626" if orig_p >= cutoff else "#10b981",
    ]

    fig = go.Figure(go.Bar(
        x=vals,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(15,23,42,0.5)", width=1.1)),
        width=0.48,
        text=[f" {v:.1%}" for v in vals],
        textposition="outside",
        hovertemplate="%{y}: <b>%{x:.2%}</b><extra></extra>",
    ))
    fig.add_vline(x=cutoff, line_dash="dash", line_color="#475569", line_width=2)
    fig.add_annotation(
        x=cutoff, y=1.16, yref="paper", text=f"Cutoff ({cutoff:.2f})",
        showarrow=False, font=dict(size=11, color="#475569"),
    )
    fig.update_layout(
        title=dict(text="Live Risk Comparison", font=dict(size=14)),
        height=205,
        margin=dict(l=10, r=45, t=38, b=28),
        xaxis=dict(range=[0, 1.08], tickformat=".0%", gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(tickfont=dict(size=12)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


# ==============================================================================
# TAB 5 PLOTLY HELPERS (TRANSPARENT DARK/LIGHT THEME COMPATIBLE)
# ==============================================================================
def build_dca_plotly(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    safety_t: float,
    f1_t: float,
    ctx: dict,
) -> tuple[go.Figure, pd.DataFrame, tuple[float, float] | None]:
    """Builds a theme-adaptive Plotly DCA figure, Vickers net-benefit table, and useful threshold range."""
    n = float(len(y_true))
    prevalence = float(np.mean(y_true))
    thresholds = np.linspace(0.05, 0.75, 71)

    nb_model = []
    nb_all = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        tp = float(np.sum((y_prob >= pt) & (y_true == 1)))
        fp = float(np.sum((y_prob >= pt) & (y_true == 0)))
        nb_model.append((tp / n) - (fp / n) * odds)
        nb_all.append(prevalence - (1.0 - prevalence) * odds)

    nb_model_arr = np.array(nb_model)
    nb_all_arr = np.array(nb_all)

    superior_idx = np.where(nb_model_arr > np.maximum(0.0, nb_all_arr) + 1e-4)[0]
    useful_range = (
        (float(thresholds[superior_idx[0]]), float(thresholds[superior_idx[-1]]))
        if len(superior_idx) > 0
        else None
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=thresholds,
        y=nb_model_arr,
        mode="lines",
        line=dict(color="#3b82f6", width=3.0),
        name="LightGBM Clinical Pipeline",
        hovertemplate="Threshold: %{x:.2f}<br>Net Benefit: <b>%{y:.4f}</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=thresholds,
        y=nb_all_arr,
        mode="lines",
        line=dict(color="#ef4444", width=2.0, dash="dash"),
        name="Treat All (Intervene Every Session)",
        hovertemplate="Threshold: %{x:.2f}<br>Treat All NB: %{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8", line_width=1.6)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#94a3b8", width=1.6, dash="dot"),
        name="Treat None (NB = 0.00)",
    ))

    fig.add_vline(x=safety_t, line_dash="dashdot", line_color="#10b981", line_width=2.0)
    fig.add_vline(x=f1_t, line_dash="dashdot", line_color="#f59e0b", line_width=2.0)

    fig.add_annotation(
        x=safety_t, y=0.96, yref="paper", text=f"Safety ({safety_t:.2f})",
        showarrow=False, xanchor="right", font=dict(size=11, color="#10b981"),
    )
    fig.add_annotation(
        x=f1_t, y=0.88, yref="paper", text=f"Max-F1 ({f1_t:.2f})",
        showarrow=False, xanchor="left", font=dict(size=11, color="#f59e0b"),
    )

    fig.update_layout(
        title=dict(text="Decision Curve Analysis — Net Clinical Benefit", font=dict(size=14)),
        xaxis=dict(
            title="Decision Probability Threshold",
            range=[0.05, 0.75],
            gridcolor="rgba(148,163,184,0.18)",
        ),
        yaxis=dict(
            title="Net Clinical Benefit",
            range=[-0.02, max(0.22, float(np.max(nb_model_arr)) + 0.03)],
            gridcolor="rgba(148,163,184,0.18)",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        height=395,
        margin=dict(l=12, r=16, t=42, b=82),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    # Dynamic key cutoffs from unified OOF policy + safety & high-risk escalation thresholds
    oof_q = ctx["oof_q_thresholds"]
    cutoff_specs = [
        (f"Q1 OOF ({oof_q['Q1 (Youngest)']:.2f})", oof_q["Q1 (Youngest)"]),
        (f"Q4 OOF ({oof_q['Q4 (Eldest)']:.2f})", oof_q["Q4 (Eldest)"]),
        (f"Q3 OOF ({oof_q['Q3 (Upper-Mid)']:.2f})", oof_q["Q3 (Upper-Mid)"]),
        (f"Std Safety ({safety_t:.2f})", safety_t),
        (f"High-Risk ({f1_t:.2f})", f1_t),
    ]
    seen_pts = set()
    summary_rows = []
    for label, pt in sorted(cutoff_specs, key=lambda item: item[1]):
        pt_key = round(float(pt), 4)
        if pt_key in seen_pts:
            continue
        seen_pts.add(pt_key)
        odds = pt / (1.0 - pt)
        tp = float(np.sum((y_prob >= pt) & (y_true == 1)))
        fp = float(np.sum((y_prob >= pt) & (y_true == 0)))
        nb_m = (tp / n) - (fp / n) * odds
        nb_a = prevalence - (1.0 - prevalence) * odds
        # Standard Vickers & Elkin (2006) net reduction in unnecessary interventions per 100 vs. Treat All
        avoided_vs_all_per_100 = ((nb_m - nb_a) / max(odds, 1e-6)) * 100.0
        summary_rows.append({
            "Policy Cutoff": label,
            "Net Benefit": nb_m,
            "vs. Treat All": nb_m - nb_a,
            "Avoided / 100": avoided_vs_all_per_100,
        })

    return fig, pd.DataFrame(summary_rows), useful_range


def build_oof_fairness_bar_plotly(fairness_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Holdout Recall across Q1-Q4 for selected fairness policies."""
    plot_df = fairness_df.copy()
    plot_df["Age_Cohort"] = pd.Categorical(plot_df["Age_Cohort"], categories=AGE_QUARTILE_LABELS, ordered=True)
    plot_df = plot_df.sort_values(["Policy", "Age_Cohort"])

    policy_colors = {
        "1. Uniform (0.47)": "#64748b",
        "2. Leaky Test-Tuned Quartiles": "#f59e0b",
        "3. Leak-Free OOF Quartiles": "#10b981",
        "4. Smooth OOF Age Curve": "#3b82f6",
    }

    fig = go.Figure()
    for pol_name in sorted(plot_df["Policy"].unique().tolist()):
        sub = plot_df[plot_df["Policy"] == pol_name]
        color = policy_colors.get(pol_name, "#8b5cf6")
        fig.add_trace(go.Bar(
            name=pol_name,
            x=sub["Age_Cohort"].astype(str),
            y=sub["Holdout_Recall_Pct"],
            marker_color=color,
            text=[f"{v:.1f}%" for v in sub["Holdout_Recall_Pct"]],
            textposition="outside",
            textfont=dict(size=10),
            customdata=np.stack(
                [sub["Mean_Threshold"], sub["Alarm_Rate_Pct"], sub["Cohort_Recall_Disparity_Pct"]], axis=-1
            ),
            hovertemplate=(
                f"<b>{pol_name}</b><br>"
                "Cohort: %{x}<br>"
                "Recall: <b>%{y:.2f}%</b><br>"
                "Mean Cutoff: %{customdata[0]:.3f}<br>"
                "Alarm Rate: %{customdata[1]:.2f}%<br>"
                "Cohort Disparity: %{customdata[2]:.2f}%<extra></extra>"
            ),
        ))

    fig.add_hline(y=65.0, line_dash="dash", line_color="#ef4444", line_width=2.0)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="lines",
        line=dict(color="#ef4444", width=2.0, dash="dash"),
        name="65% Recall Floor",
    ))

    fig.update_layout(
        title=dict(text="Holdout Recall by Age Quartile Across Fairness Policies", font=dict(size=14)),
        barmode="group",
        xaxis=dict(title=""),
        yaxis=dict(title="Holdout Recall (%)", range=[0, 96], gridcolor="rgba(148,163,184,0.18)"),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        height=390,
        margin=dict(l=12, r=16, t=46, b=78),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_monotonicity_sweep_plotly(
    _model,
    _X_ref: pd.DataFrame,
    _monotone_model=None,
) -> tuple[go.Figure, bool]:
    """Renders a transparent 2x2 Partial Dependence physiological sweep using Plotly without title overlap."""
    candidate_specs = [
        ("Systolic_BP", "Systolic BP (lower = ↑ risk)"),
        ("Relative_Weight_Gain", "Relative Fluid Gain (higher = ↑ risk)"),
        ("Dialysate_Temperature", "Dialysate Temp (higher = ↑ risk)"),
        ("Shock_Index", "Shock Index: Pulse/SBP (higher = ↑ risk)"),
    ]
    sweep_specs = [s for s in candidate_specs if s[0] in _X_ref.columns][:4]

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(_X_ref), size=min(250, len(_X_ref)), replace=False)
    X_sub = _X_ref.iloc[sample_idx].copy()

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[title for _, title in sweep_specs],
        vertical_spacing=0.22,
        horizontal_spacing=0.10,
    )

    monotone_plotted = False
    for idx, (feat, _) in enumerate(sweep_specs):
        r = (idx // 2) + 1
        c = (idx % 2) + 1
        q_low, q_high = np.quantile(_X_ref[feat].dropna(), [0.02, 0.98])
        grid = np.linspace(float(q_low), float(q_high), 25)

        pdp_champ = []
        pdp_mono = []
        for g_val in grid:
            X_tmp = X_sub.copy()
            X_tmp[feat] = g_val
            pdp_champ.append(float(np.mean(_model.predict_proba(X_tmp)[:, 1])))
            if _monotone_model is not None:
                try:
                    pdp_mono.append(float(np.mean(_monotone_model.predict_proba(X_tmp)[:, 1])))
                except Exception:
                    _monotone_model = None

        fig.add_trace(
            go.Scatter(
                x=grid,
                y=pdp_champ,
                mode="lines",
                line=dict(color="#3b82f6", width=2.6),
                name="Champion LightGBM",
                showlegend=(idx == 0),
                hovertemplate=f"{feat}: %{{x:.2f}}<br>Mean Risk: <b>%{{y:.1%}}</b><extra></extra>",
            ),
            row=r,
            col=c,
        )
        if _monotone_model is not None and len(pdp_mono) == len(grid):
            monotone_plotted = True
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=pdp_mono,
                    mode="lines",
                    line=dict(color="#10b981", width=2.4, dash="dash"),
                    name="Monotone-Constrained LightGBM",
                    showlegend=(idx == 0),
                    hovertemplate=f"{feat}: %{{x:.2f}}<br>Monotone Risk: <b>%{{y:.1%}}</b><extra></extra>",
                ),
                row=r,
                col=c,
            )

        fig.update_yaxes(tickformat=".0%", gridcolor="rgba(148,163,184,0.18)", row=r, col=c)
        fig.update_xaxes(gridcolor="rgba(148,163,184,0.18)", row=r, col=c)

    fig.update_annotations(font_size=12)
    fig.update_layout(
        title=dict(
            text="Partial Dependence Physiological Response Curves (250-Session Holdout Sweep)",
            font=dict(size=14),
            y=0.98,
            yanchor="top",
        ),
        height=510,
        margin=dict(l=18, r=18, t=98, b=68),
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5, font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig, monotone_plotted


def render_clinical_utility_and_fairness_tab(u_bundle: dict, ctx: dict) -> None:
    """Renders Decision Curve Analysis, Ward Alert-Fatigue, Leak-Free OOF Fairness & Monotonicity."""
    st.subheader("Clinical Utility, Out-of-Fold (OOF) Fairness & Monotonicity Audit")
    st.caption(
        "Evaluates net clinical benefit across decision thresholds, nurse alert workload per 100 sessions, "
        "leak-free 5-fold OOF age thresholds, and physiological monotonicity on untouched holdout patients."
    )

    fatigue_df = u_bundle.get("fatigue_df")
    fairness_df = u_bundle.get("oof_fairness_df")
    meta = u_bundle.get("oof_meta", {}) or {}

    # --- Section 1: Decision Curve Analysis (Interactive Theme-Adaptive Plotly) ---
    st.markdown("### 1. Decision Curve Analysis (Net Clinical Benefit)")
    dca_col1, dca_col2 = st.columns([1.28, 1.22], gap="large")
    dca_fig, dca_summary_df, useful_range = build_dca_plotly(
        np.asarray(y_test), np.asarray(y_prob_test), base_clinical_thresh, max_f1_thresh, ctx
    )
    with dca_col1:
        st.plotly_chart(dca_fig, width="stretch", config=PLOTLY_CFG, key="tab5_dca_plotly")
    with dca_col2:
        st.markdown("#### Net Benefit at Key Operational Cutoffs")
        st.caption(
            "Positive **Net Benefit** above *Treat All* and *Treat None* confirms clinical value. "
            "**Avoided / 100** uses the Vickers & Elkin formula relative to *Treat All*."
        )
        st.dataframe(
            dca_summary_df,
            hide_index=True,
            width="stretch",
            height=218,
            column_config={
                "Policy Cutoff": st.column_config.TextColumn("Policy Cutoff"),
                "Net Benefit": st.column_config.NumberColumn(
                    "Net Benefit",
                    format="%.4f",
                    help="TP/N − (FP/N) × [p/(1−p)]",
                ),
                "vs. Treat All": st.column_config.NumberColumn(
                    "vs. Treat All",
                    format="%+.4f",
                    help="Model Net Benefit minus Treat-All Net Benefit",
                ),
                "Avoided / 100": st.column_config.NumberColumn(
                    "Avoided / 100",
                    format="%.1f",
                    help="Net unnecessary interventions avoided per 100 sessions vs. Treat All",
                ),
            },
        )
        if useful_range is not None:
            st.info(
                f"Across thresholds **{useful_range[0]:.2f} – {useful_range[1]:.2f}**, the LightGBM pipeline "
                f"delivers higher net clinical benefit than both **Treat All** and **Treat None**."
            )

    st.divider()

    # --- Section 2: Ward Alert-Fatigue (Per 100 Sessions) ---
    st.markdown("### 2. Ward Alert-Fatigue Workload (Per 100 Dialysis Sessions)")
    if fatigue_df is not None and not fatigue_df.empty:
        thr_vals = fatigue_df["Threshold"].astype(float)
        row_safe = fatigue_df.loc[np.isclose(thr_vals, base_clinical_thresh, atol=1e-3)]
        row_f1 = fatigue_df.loc[np.isclose(thr_vals, max_f1_thresh, atol=1e-3)]

        c1, c2, c3 = st.columns(3)
        if not row_safe.empty:
            r_s = row_safe.iloc[0]
            c1.metric(
                f"Alarms / 100 Sessions (@ {base_clinical_thresh:.2f})",
                f"{r_s['Alarms_Per_100']:.1f}",
                delta=f"{r_s['False_Alarms_Per_100']:.1f} false alarms | NNE {r_s['NNE_Alarms_Per_Crash']:.2f}",
                delta_color="off",
            )
        if not row_f1.empty:
            r_f = row_f1.iloc[0]
            c2.metric(
                f"Alarms / 100 Sessions (@ {max_f1_thresh:.2f})",
                f"{r_f['Alarms_Per_100']:.1f}",
                delta=f"{r_f['False_Alarms_Per_100']:.1f} false alarms | NNE {r_f['NNE_Alarms_Per_Crash']:.2f}",
                delta_color="off",
            )
        if not row_safe.empty and not row_f1.empty:
            saved_false = float(row_safe.iloc[0]["False_Alarms_Per_100"]) - float(row_f1.iloc[0]["False_Alarms_Per_100"])
            extra_missed = float(row_f1.iloc[0]["Missed_Crashes_Per_100"]) - float(row_safe.iloc[0]["Missed_Crashes_Per_100"])
            c3.metric(
                f"{base_clinical_thresh:.2f} → {max_f1_thresh:.2f} Trade-Off / 100",
                f"-{saved_false:.1f} false alarms",
                delta=f"+{extra_missed:.1f} missed crashes",
                delta_color="inverse",
            )

        st.dataframe(fatigue_df, width="stretch", hide_index=True)
    else:
        st.info("No alert-fatigue table found yet. Run `python src/clinical_utility_and_fairness_audit.py` first.")

    st.divider()

    # --- Section 3: Leak-Free OOF Fairness & Smooth Age Curve ---
    st.markdown("### 3. Out-of-Fold (OOF) Fairness Leakage Audit & Smooth Age Curve")
    if meta:
        q_bounds = meta.get("train_quartile_cutoffs_yrs") or []
        if len(q_bounds) == 3:
            q_bounds_str = (
                f"Q1: ≤{q_bounds[0]:.0f} | Q2: {q_bounds[0]+1:.0f}–{q_bounds[1]:.0f} | "
                f"Q3: {q_bounds[1]+1:.0f}–{q_bounds[2]:.0f} | Q4: >{q_bounds[2]:.0f} yrs"
            )
        else:
            q_bounds_str = str(q_bounds)

        def _fmt_thresh(d):
            if not isinstance(d, dict):
                return str(d)
            return " | ".join(f"{str(k).split()[0]}: {float(v):.2f}" for k, v in d.items())

        m1, m2, m3 = st.columns(3)
        m1.info(f"**Training Age Quartiles**\n\n{q_bounds_str}")
        m2.warning(f"**Leaky Test-Tuned Cutoffs**\n\n{_fmt_thresh(meta.get('leaky_thresholds'))}")
        m3.success(f"**Leak-Free 5-Fold OOF Cutoffs**\n\n{_fmt_thresh(meta.get('oof_thresholds'))}")

    if fairness_df is not None and not fairness_df.empty:
        policy_filter = st.multiselect(
            "Filter fairness policies to display:",
            options=fairness_df["Policy"].unique().tolist(),
            default=fairness_df["Policy"].unique().tolist(),
            key="oof_fairness_policy_filter",
        )
        filtered_df = fairness_df[fairness_df["Policy"].isin(policy_filter)] if policy_filter else fairness_df
        st.plotly_chart(
            build_oof_fairness_bar_plotly(filtered_df),
            width="stretch",
            config=PLOTLY_CFG,
            key="tab5_oof_bar_plotly",
        )
        st.dataframe(filtered_df, width="stretch", hide_index=True)
    else:
        st.info("No OOF fairness audit table found yet. Run `python src/clinical_utility_and_fairness_audit.py` first.")

    st.divider()

    # --- Section 4: Physiological Monotonicity Stress-Test (Bundle + Interactive Plotly) ---
    st.markdown("### 4. Physiological Monotonicity Stress-Test")
    mono_bundle_path = Path("models/monotonicity_benchmark_bundle.pkl")
    if mono_bundle_path.exists():
        mono_bundle = joblib.load(mono_bundle_path)
        summary_df = mono_bundle.get("summary_df")
        if summary_df is not None and not summary_df.empty:
            st.dataframe(summary_df, width="stretch", hide_index=True)
        with st.expander("Inspect Classifier-Space & Raw-Input Violation Details", expanded=False):
            for label, key in (
                ("Classifier-Space Violations (Champion vs. Monotone)", "classifier_space_df"),
                ("Raw-Input Violations — Champion LightGBM", "champ_raw_violations_df"),
                ("Raw-Input Violations — Monotone LightGBM", "mono_raw_violations_df"),
            ):
                df_item = mono_bundle.get(key)
                if df_item is not None and not df_item.empty:
                    st.markdown(f"**{label}**")
                    st.dataframe(df_item, width="stretch", hide_index=True)

    mono_bundle_data = joblib.load(mono_bundle_path) if mono_bundle_path.exists() else {}
    monotone_model, monotone_src = load_monotone_estimator()
    sweep_champ = mono_bundle_data.get("champion_model", champion_model)
    sweep_X = mono_bundle_data.get("X_test_eng_sample", X_test)
    mono_fig, monotone_plotted = build_monotonicity_sweep_plotly(sweep_champ, sweep_X, monotone_model)
    st.plotly_chart(mono_fig, width="stretch", config=PLOTLY_CFG, key="tab5_mono_plotly")
    if monotone_plotted:
        st.caption(f"Overlaying **Monotone-Constrained LightGBM** loaded from `{monotone_src}`.")
    else:
        mono_png = Path("reports/monotonicity_response_curves.png")
        if mono_png.exists():
            with st.expander("View Saved Champion vs. Monotone Comparison Curve", expanded=True):
                st.image(
                    str(mono_png),
                    caption="Saved physiological response sweep comparing Champion vs. Monotone-Constrained LightGBM",
                    width="stretch",
                )


def build_bedside_handoff_report(
    patient_data: dict,
    crash_prob: float,
    alert: bool,
    risk_tier: str,
    active_safety_t: float,
    policy_label: str,
    impact_df: pd.DataFrame,
    prescription_text: str | None = None,
    ood_warnings: list[str] | None = None,
) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    sex_label = "Male" if patient_data.get("Sex") == 1 else "Female"
    top_drivers = (
        impact_df[impact_df["SHAP_Impact"] > 0]
        .sort_values("SHAP_Impact", ascending=False)
        .head(3)
    )
    driver_lines = "\n".join(
        f"  - {row['Label']}: {row['SHAP_Impact']:+.3f} (increases risk)"
        for _, row in top_drivers.iterrows()
    ) or "  - No major positive risk drivers identified."

    lines = [
        "============================================================",
        "HEMODIALYSIS CDSS — BEDSIDE CLINICAL HANDOFF SUMMARY",
        f"Generated: {ts}",
        "============================================================",
        "",
        "1. IDH RISK ASSESSMENT",
        f"  - Predicted Crash Probability : {crash_prob:.2%}",
        f"  - Active Threshold Policy     : {policy_label}",
        f"  - Applied Safety Threshold    : {active_safety_t:.2%}",
        f"  - Risk Tier                   : {risk_tier}",
        f"  - Clinical Safety Alert       : {'TRIGGERED (HIGH PRIORITY)' if alert else 'None'}",
        "",
        "2. PATIENT INTAKE SNAPSHOT",
        f"  - Demographics : Age {patient_data.get('Age')} | Sex: {sex_label}",
        f"  - Vitals       : Systolic BP {patient_data.get('Systolic_BP')} mmHg | Diastolic BP {patient_data.get('Diastolic_BP')} mmHg | Pulse {patient_data.get('Pulse')} bpm",
        f"  - Fluid Status : Dry Weight {patient_data.get('Dry_Weight')} kg | Pre-Weight {patient_data.get('Pre_Weight')} kg | Gain {patient_data.get('Weight_Gain')} kg",
        f"  - Dialysis Rx  : Temp {patient_data.get('Dialysate_Temperature')} °C | Blood Flow {patient_data.get('Blood_Flow')} mL/min | Dialysate Flow {patient_data.get('Dialysate_Flow')} mL/min",
        "",
        "3. TOP RISK DRIVERS (LIVE TREESHAP)",
        driver_lines,
        "",
        "4. AI-SUGGESTED INTERVENTION / PRESCRIPTION",
        prescription_text if prescription_text else "  - Not generated yet (run Live AI Prescription if Alert Triggered).",
        "",
        "5. EXTREME-VITAL (OOD) CAUTIONS & DOCTOR INTERVENTION",
        *(
            ["  - STATUS: DOCTOR'S INTERVENTION REQUIRED (< 1st or > 99th training percentile):"]
            + [f"    * {w}" for w in ood_warnings]
            if ood_warnings
            else ["  - STATUS: NORMAL — All continuous vitals fall within the 1st–99th percentile training envelope."]
        ),
        "------------------------------------------------------------",
        "Note: Decision support only. Confirm all orders with attending nephrologist.",
    ]
    return "\n".join(lines)


def build_ward_triage_report(results_df: pd.DataFrame, policy_label: str) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    total = len(results_df)
    high_risk = results_df[results_df["Hypotension_Alert"] == True]
    ood_flagged = int((results_df["OOD_Flags"] > 0).sum()) if "OOD_Flags" in results_df.columns else 0

    lines = [
        "============================================================",
        "HEMODIALYSIS CDSS — WARD SHIFT TRIAGE HANDOFF REPORT",
        f"Generated: {ts}",
        f"Active Policy: {policy_label}",
        "============================================================",
        f"Total Patients Screened : {total}",
        f"Alerted Patients        : {len(high_risk)}",
        f"Stable / Low Risk       : {total - len(high_risk)}",
        f"OOD Flagged Patients    : {ood_flagged}",
        "",
        "PRIORITY ATTENTION LIST (SORTED BY CRASH PROBABILITY)",
        "------------------------------------------------------------",
    ]

    if high_risk.empty:
        lines.append("No hypotension alerts detected in this shift batch.")
    else:
        for idx, row in high_risk.iterrows():
            lines.append(
                f"  [Rank #{idx + 1}] Prob: {row['Crash_Probability']:.2%} (Cutoff {row['Applied_Cutoff']:.2%}) | "
                f"Tier: {row['Risk_Tier']} | Age: {row.get('Age', 'N/A')} | SBP: {row.get('Systolic_BP', 'N/A')} mmHg"
            )

    lines.append("------------------------------------------------------------")
    lines.append("Full sorted patient table available in accompanying CSV export.")
    return "\n".join(lines)


# ==============================================================================
# HELPER FUNCTIONS (TAB 3 SLIDER SYNC & TAB 1 CALLBACK)
# ==============================================================================
def get_lever_config(lever_name):
    col_vals = X_test[lever_name].dropna()
    unique_vals = sorted([float(v) for v in col_vals.unique()])
    grid = lever_grids[lever_name]
    safe_min, safe_max = float(np.min(grid)), float(np.max(grid))

    if len(unique_vals) <= 15:
        return {
            "is_discrete": True,
            "options": unique_vals,
            "safe_min": safe_min,
            "safe_max": safe_max,
        }
    return {
        "is_discrete": False,
        "min_val": float(col_vals.min()),
        "max_val": float(col_vals.max()),
        "safe_min": safe_min,
        "safe_max": safe_max,
    }


def snap_value_to_config(val, cfg):
    val = float(val)
    if cfg["is_discrete"]:
        return min(cfg["options"], key=lambda x: abs(x - val))
    return float(np.clip(val, cfg["min_val"], cfg["max_val"]))


def set_sliders_from_series(row_series):
    for lev in actionable_levers:
        cfg = get_lever_config(lev)
        st.session_state[f"slider_{lev}"] = snap_value_to_config(row_series[lev], cfg)


# ==============================================================================
# LIVE RAW-UNIT COUNTERFACTUAL ENGINE (TAB 1 & TAB 2)
# ==============================================================================
RAW_LEVER_CONFIG = {
    "Dialysate_Temperature": {"grid": [35.0, 35.5, 36.0, 36.5, 37.0, 37.5], "unit": "°C", "label": "Dialysate Temp", "key": "t1_dtemp"},
    "Blood_Flow": {"grid": [200.0, 250.0, 300.0, 350.0, 400.0, 450.0], "unit": "mL/min", "label": "Blood Flow (Qb)", "key": "t1_qb"},
    "Dialysate_Flow": {"grid": [300.0, 400.0, 500.0, 600.0, 700.0, 800.0], "unit": "mL/min", "label": "Dialysate Flow", "key": "t1_qd"},
    "Dialysate_Conductivity": {"grid": [13.5, 13.8, 14.0, 14.2, 14.5, 14.8, 15.0], "unit": "mS/cm", "label": "Conductivity", "key": "t1_cond"},
    "Transmembrane_Pressure": {"grid": [40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0, 220.0], "unit": "mmHg", "label": "TMP", "key": "t1_tmp"},
    "Dialysate_Bath": {"grid": [0.0, 1.0, 2.0, 3.0], "unit": "ID", "label": "Dialysate Bath", "key": "t1_bath"},
}


def apply_live_prescription_callback(changes: dict):
    """Safely updates Tab 1 widget state without wiping the active prescription tracker."""
    for lev, new_v in changes.items():
        widget_key = RAW_LEVER_CONFIG[lev]["key"]
        st.session_state[widget_key] = int(new_v) if lev == "Dialysate_Bath" else float(new_v)


def generate_live_prescription(
    _engine: InferenceEngine,
    base_payload: dict,
    orig_prob: float,
    target_thresh: float,
) -> dict:
    levers = list(RAW_LEVER_CONFIG.keys())

    def attach_baseline(res_dict: dict) -> dict:
        res_dict["orig_prob"] = float(orig_prob)
        res_dict["orig_values"] = {k: float(base_payload[k]) for k in res_dict.get("changes", {})}
        return res_dict

    def norm_dist(changes: dict) -> float:
        total = 0.0
        for k, new_v in changes.items():
            g = RAW_LEVER_CONFIG[k]["grid"]
            span = max(g) - min(g) if max(g) > min(g) else 1.0
            total += abs(new_v - float(base_payload[k])) / span
        return total

    def evaluate_pool(change_dicts: list):
        if not change_dicts:
            return None, []
        candidates = [{**base_payload, **ch} for ch in change_dicts]
        preds = _engine.predict_batch(candidates)
        probs = [p.crash_probability for p in preds]

        valid = [i for i, p in enumerate(probs) if p < target_thresh]
        if not valid:
            return None, list(zip(probs, change_dicts))

        best_i = min(valid, key=lambda i: norm_dist(change_dicts[i]) + 0.1 * probs[i])
        return {
            "rescued": True,
            "new_prob": probs[best_i],
            "risk_drop": orig_prob - probs[best_i],
            "changes": change_dicts[best_i],
        }, list(zip(probs, change_dicts))

    stage1_changes = []
    for lev in levers:
        orig_v = float(base_payload[lev])
        for val in RAW_LEVER_CONFIG[lev]["grid"]:
            if not np.isclose(val, orig_v, atol=1e-4):
                stage1_changes.append({lev: val})

    res1, scored1 = evaluate_pool(stage1_changes)
    if res1:
        return attach_baseline(res1)

    best_per_lever = {}
    for prob, ch in scored1:
        lev, val = next(iter(ch.items()))
        if prob < orig_prob and (lev not in best_per_lever or prob < best_per_lever[lev][0]):
            best_per_lever[lev] = (prob, val)

    top_levers = sorted(best_per_lever.items(), key=lambda x: x[1][0])

    stage2_changes = []
    for i in range(len(top_levers)):
        lev_a, (_, val_a) = top_levers[i]
        for j in range(i + 1, len(top_levers)):
            lev_b, (_, val_b) = top_levers[j]
            stage2_changes.append({lev_a: val_a, lev_b: val_b})

    res2, scored2 = evaluate_pool(stage2_changes)
    if res2:
        return attach_baseline(res2)

    stage3_changes = []
    top5 = top_levers[:5]
    for i in range(len(top5)):
        lev_a, (_, val_a) = top5[i]
        for j in range(i + 1, len(top5)):
            lev_b, (_, val_b) = top5[j]
            for k in range(j + 1, len(top5)):
                lev_c, (_, val_c) = top5[k]
                stage3_changes.append({lev_a: val_a, lev_b: val_b, lev_c: val_c})

    res3, scored3 = evaluate_pool(stage3_changes)
    if res3:
        return attach_baseline(res3)

    all_scored = scored1 + scored2 + scored3
    if all_scored:
        best_prob, best_ch = min(all_scored, key=lambda x: x[0])
        if best_prob < orig_prob:
            return attach_baseline({
                "rescued": False,
                "new_prob": best_prob,
                "risk_drop": orig_prob - best_prob,
                "changes": best_ch,
            })

    return attach_baseline({"rescued": False, "new_prob": orig_prob, "risk_drop": 0.0, "changes": {}})


# ==============================================================================
# GLOBAL SIDEBAR: UNIFIED 3-WAY SAFETY POLICY & WORKSPACE GUIDE
# ==============================================================================
st.sidebar.title("🩺 IDH CDSS")
st.sidebar.caption(f"Champion Backend: **{engine.model_name}**")

policy_mode = st.sidebar.radio(
    "⚖️ Safety Threshold Policy",
    options=POLICY_OPTIONS,
    index=1,  # Default: Leak-Free OOF Quartiles
    help=(
        "Unifies Tab 1, Tab 2, and Tab 4 with the leak-free 5-fold Out-of-Fold (OOF) age-stratified "
        "cutoffs audited in Tab 5."
    ),
)

q1_max, q2_max, q3_max = policy_ctx["q_cuts"]
oof_q = policy_ctx["oof_q_thresholds"]
smooth_m = policy_ctx["smooth_mean_map"]

st.sidebar.markdown("#### Active Clinical Alert Cutoffs")
if policy_mode == POLICY_OOF_QUARTILES:
    st.sidebar.markdown(
        f"""
- 🟠 **Q1 (≤{q1_max:.0f}y):** `{oof_q['Q1 (Youngest)']:.0%}`
- 🟠 **Q2 ({q1_max + 1:.0f}–{q2_max:.0f}y):** `{oof_q['Q2 (Lower-Mid)']:.0%}`
- 🟠 **Q3 ({q2_max + 1:.0f}–{q3_max:.0f}y):** `{oof_q['Q3 (Upper-Mid)']:.0%}`
- 🟠 **Q4 (>{q3_max:.0f}y):** `{oof_q['Q4 (Eldest)']:.0%}`
- 🔴 **High Risk (All):** `≥ {max_f1_thresh:.0%}`
"""
    )
elif policy_mode == POLICY_SMOOTH_OOF:
    st.sidebar.markdown(
        f"""
- 🟠 **Q1 (≤{q1_max:.0f}y):** `~{smooth_m['Q1 (Youngest)']:.1%}`
- 🟠 **Q2 ({q1_max + 1:.0f}–{q2_max:.0f}y):** `~{smooth_m['Q2 (Lower-Mid)']:.1%}`
- 🟠 **Q3 ({q2_max + 1:.0f}–{q3_max:.0f}y):** `~{smooth_m['Q3 (Upper-Mid)']:.1%}`
- 🟠 **Q4 (>{q3_max:.0f}y):** `~{smooth_m['Q4 (Eldest)']:.1%}`
- 🔴 **High Risk (All):** `≥ {max_f1_thresh:.0%}`
"""
    )
else:
    st.sidebar.markdown(
        f"""
- 🟢 **Low Risk:** `< {base_clinical_thresh:.0%}`
- 🟠 **Safety Alert:** `{base_clinical_thresh:.0%}–{max_f1_thresh:.0%}`
- 🔴 **High Risk:** `≥ {max_f1_thresh:.0%}`
"""
    )

_f1_at_max = float(f1_score(np.asarray(y_test), (y_prob_test >= max_f1_thresh).astype(int), zero_division=0))
_fp_note = ""
if policy_ctx["fatigue_df"] is not None and not policy_ctx["fatigue_df"].empty:
    _r_f1 = policy_ctx["fatigue_df"].loc[
        np.isclose(policy_ctx["fatigue_df"]["Threshold"].astype(float), max_f1_thresh, atol=1e-3)
    ]
    if not _r_f1.empty:
        _fp_note = f" and cuts false alarms to {float(_r_f1.iloc[0]['False_Alarms_Per_100']):.1f} per 100 sessions"

with st.sidebar.expander("ℹ️ Policy & Validation Specs"):
    st.caption(
        f"• Quartile boundaries (`{q1_max:.0f} / {q2_max:.0f} / {q3_max:.0f}` yrs) and OOF cutoffs "
        f"come strictly from 5-fold training CV (zero test leakage).\n"
        f"• High-risk cutoff (`{max_f1_thresh:.2f}`) achieves F1 `{_f1_at_max:.3f}`{_fp_note}.\n"
        f"• Non-blocking OOD checks monitor 1st–99th training percentiles."
    )

st.sidebar.divider()
st.sidebar.markdown(
    """
**CDSS Workspace**
- **Tab 1:** Live bedside monitor + Rx
- **Tab 2:** Batch ward triage + shift Rx
- **Tab 3:** Holdout 6-dial simulator
- **Tab 4:** Fairness & calibration lab
- **Tab 5:** Clinical utility, OOF & monotonicity
"""
)


# ==============================================================================
# COMPACT CLINICAL HERO BANNER & 5-TAB NAVIGATION
# ==============================================================================
st.markdown(
    """
    <div class="hero-header">
        <p class="hero-title">🩺 Intradialytic Hypotension (IDH) Clinical Decision Support System</p>
        <p class="hero-sub">Hour-0 Risk Prediction • Leak-Free OOF Age Policies • Non-Blocking OOD Guardrails • Constrained Prescriptive Rx</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_batch, tab_cf, tab_analytics, tab_utility = st.tabs([
    "🏥 Live Bedside Intake",
    "📋 Batch Ward Screening",
    "🤖 Holdout Counterfactual Simulator",
    "📊 Cohort Analytics, Calibration & Fairness",
    "🎯 Clinical Utility & OOF Fairness",
])

with tab_utility:
    render_clinical_utility_and_fairness_tab(utility_bundle, policy_ctx)


# ==============================================================================
# TAB 1: 2-COLUMN LIVE BEDSIDE MONITOR (RAW CLINICAL UNITS)
# ==============================================================================
with tab_live:
    PRESETS = {
        "stable": {
            "t1_sex": "Male", "t1_age": 69.0, "t1_dry_w": 73.0, "t1_pre_w": 74.4,
            "t1_sbp": 93.0, "t1_dbp": 40.0, "t1_pulse": 70.0, "t1_pt_temp": 35.9,
            "t1_qb": 450.0, "t1_qd": 798.0, "t1_dtemp": 35.5, "t1_cond": 14.8,
            "t1_ap": -185.0, "t1_vp": 170.0, "t1_tmp": 135.0, "t1_dialyzer": 5, "t1_bath": 1,
        },
        "moderate": {
            "t1_sex": "Female", "t1_age": 86.0, "t1_dry_w": 49.0, "t1_pre_w": 49.6,
            "t1_sbp": 104.0, "t1_dbp": 79.0, "t1_pulse": 79.0, "t1_pt_temp": 36.8,
            "t1_qb": 410.0, "t1_qd": 640.0, "t1_dtemp": 35.5, "t1_cond": 14.0,
            "t1_ap": -190.0, "t1_vp": 170.0, "t1_tmp": 50.0, "t1_dialyzer": 2, "t1_bath": 1,
        },
        "high_risk": {
            "t1_sex": "Female", "t1_age": 86.0, "t1_dry_w": 47.5, "t1_pre_w": 48.9,
            "t1_sbp": 197.0, "t1_dbp": 112.0, "t1_pulse": 77.0, "t1_pt_temp": 36.6,
            "t1_qb": 450.0, "t1_qd": 790.0, "t1_dtemp": 35.5, "t1_cond": 14.0,
            "t1_ap": -195.0, "t1_vp": 125.0, "t1_tmp": 180.0, "t1_dialyzer": 2, "t1_bath": 1,
        },
    }

    if "t1_sbp" not in st.session_state:
        for k, v in PRESETS["stable"].items():
            st.session_state[k] = v

    # Compact Quick-Load Patient Strip
    p_col1, p_col2, p_col3, p_col4 = st.columns([1.3, 1, 1, 1])
    p_col1.markdown("#### Quick-Load Case:")
    if p_col2.button("🟢 Stable Baseline", width="stretch"):
        for k, v in PRESETS["stable"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.session_state.pop("last_prescription_summary", None)
        st.rerun()
    if p_col3.button("🟠 Borderline / Elderly (86y)", width="stretch"):
        for k, v in PRESETS["moderate"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.session_state.pop("last_prescription_summary", None)
        st.rerun()
    if p_col4.button("🔴 High-Risk Crash", width="stretch"):
        for k, v in PRESETS["high_risk"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.session_state.pop("last_prescription_summary", None)
        st.rerun()

    # Side-by-Side 2-Column Bedside Monitor Layout
    left_inputs, right_monitor = st.columns([1.05, 1.30], gap="large")

    # --------------------------------------------------------------------------
    # LEFT COLUMN: PATIENT VITALS & MACHINE PRESCRIPTION
    # --------------------------------------------------------------------------
    with left_inputs:
        st.markdown("#### 🩺 1. Pre-Dialysis Patient Vitals")
        v1, v2, v3 = st.columns(3)
        age = v1.number_input("Age (yrs)", 18.0, 100.0, step=1.0, key="t1_age")
        sex_str = v2.selectbox("Sex", ["Female", "Male"], key="t1_sex")
        sex = 1 if sex_str == "Male" else 2
        patient_temp = v3.number_input(
            "Body Temp (°C)", 34.0, 41.0, step=0.1, format="%.1f", key="t1_pt_temp"
        )

        w1, w2, w3 = st.columns(3)
        dry_weight = w1.number_input(
            "Dry Weight (kg)", 25.0, 220.0, step=0.5, format="%.1f", key="t1_dry_w"
        )
        pre_weight = w2.number_input(
            "Pre-Weight (kg)", 25.0, 240.0, step=0.5, format="%.1f", key="t1_pre_w"
        )
        weight_gain = round(pre_weight - dry_weight, 2)
        rwg_pct = (weight_gain / dry_weight * 100.0) if dry_weight > 0 else 0.0
        w3.markdown(
            f'<div class="hemo-pill" style="margin-top:26px;"><strong>IDWG:</strong> {weight_gain:+.1f} kg ({rwg_pct:.1f}%)</div>',
            unsafe_allow_html=True,
        )

        bp1, bp2, bp3 = st.columns(3)
        systolic_bp = bp1.number_input(
            "Systolic BP (mmHg)", 60.0, 230.0, step=1.0, format="%.0f", key="t1_sbp"
        )
        diastolic_bp = bp2.number_input(
            "Diastolic BP (mmHg)", 30.0, 140.0, step=1.0, format="%.0f", key="t1_dbp"
        )
        pulse = bp3.number_input(
            "Pulse (bpm)", 40.0, 180.0, step=1.0, format="%.0f", key="t1_pulse"
        )

        pulse_pressure = systolic_bp - diastolic_bp
        map_val = diastolic_bp + (pulse_pressure / 3.0)
        hp1, hp2 = st.columns(2)
        hp1.markdown(
            f'<div class="hemo-pill"><strong>Pulse Pressure:</strong> {pulse_pressure:.0f} mmHg</div>',
            unsafe_allow_html=True,
        )
        hp2.markdown(
            f'<div class="hemo-pill"><strong>MAP:</strong> {map_val:.1f} mmHg</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### ⚙️ 2. Dialysis Machine Prescription")
        m_c1, m_c2 = st.columns(2)
        dialysate_temp = m_c1.number_input(
            "Dialysate Temp (°C)", 35.0, 38.0, step=0.5, format="%.1f", key="t1_dtemp"
        )
        blood_flow = m_c2.number_input(
            "Blood Flow — Qb (mL/min)", 100.0, 500.0, step=25.0, format="%.0f", key="t1_qb"
        )

        m_c3, m_c4 = st.columns(2)
        dialysate_flow = m_c3.number_input(
            "Dialysate Flow (mL/min)", 250.0, 800.0, step=50.0, format="%.0f", key="t1_qd"
        )
        dialysate_cond = m_c4.number_input(
            "Conductivity (mS/cm)", 13.0, 15.5, step=0.1, format="%.1f", key="t1_cond"
        )

        with st.expander("Circuit Pressures & Consumables (Clinic Defaults)", expanded=False):
            p1, p2, p3 = st.columns(3)
            tmp = p1.number_input("TMP (mmHg)", -50.0, 400.0, step=10.0, format="%.0f", key="t1_tmp")
            arterial_pressure = p2.number_input(
                "Arterial (mmHg)", -350.0, 50.0, step=10.0, format="%.0f", key="t1_ap"
            )
            venous_pressure = p3.number_input(
                "Venous (mmHg)", 0.0, 350.0, step=10.0, format="%.0f", key="t1_vp"
            )

            h1, h2 = st.columns(2)
            dialyzer = h1.number_input("Dialyzer Profile", 0, 20, step=1, key="t1_dialyzer")
            dialysate_bath = h2.number_input("Dialysate Bath Profile", 0, 20, step=1, key="t1_bath")

    payload = {
        "Sex": sex, "Age": age, "Dialyzer": float(dialyzer), "Dialysate_Bath": float(dialysate_bath),
        "Dry_Weight": dry_weight, "Pre_Weight": pre_weight, "Weight_Gain": weight_gain,
        "Dialysate_Temperature": dialysate_temp, "Blood_Flow": blood_flow,
        "Dialysate_Flow": dialysate_flow, "Dialysate_Conductivity": dialysate_cond,
        "Arterial_Pressure": arterial_pressure, "Venous_Pressure": venous_pressure,
        "Transmembrane_Pressure": tmp, "Systolic_BP": systolic_bp,
        "Diastolic_BP": diastolic_bp, "Pulse": pulse, "Patient_Temperature": patient_temp,
    }

    # --------------------------------------------------------------------------
    # RIGHT COLUMN: LIVE RISK MONITOR, OOD CAUTION, PRESCRIPTIVE RX & SUB-TABS
    # --------------------------------------------------------------------------
    with right_monitor:
        try:
            pred = engine.predict_single(payload)
            active_safety_t, cutoff_tag = get_effective_safety_cutoff(age, policy_mode, policy_ctx)

            # Reset prescription ONLY when patient vitals, circuit pressures, or policy cutoff change
            # (NOT when any of the 6 modifiable machine levers change)
            patient_vital_sig = (
                policy_mode,
                sex,
                round(float(age), 2),
                round(float(dry_weight), 2),
                round(float(pre_weight), 2),
                round(float(systolic_bp), 2),
                round(float(diastolic_bp), 2),
                round(float(pulse), 2),
                round(float(patient_temp), 2),
                round(float(arterial_pressure), 2),
                round(float(venous_pressure), 2),
                int(dialyzer),
                round(float(active_safety_t), 4),
            )
            if st.session_state.get("last_live_rx_sig") != patient_vital_sig:
                st.session_state.pop("last_live_rx", None)
                st.session_state.pop("last_prescription_summary", None)
                st.session_state["last_live_rx_sig"] = patient_vital_sig

            # Top Row: Consolidated Risk Banner + Immediate Handoff Download Button
            b_col, dl_col = st.columns([3.0, 1.15])
            with b_col:
                if pred.crash_probability >= max_f1_thresh:
                    effective_tier = "High Risk"
                    effective_alert = True
                    st.markdown(
                        f"""
                        <div class="alert-danger">
                            <strong>🚨 HIGH RISK — {pred.crash_probability:.2%}</strong> (Escalation Cutoff &ge; {max_f1_thresh:.0%})<br>
                            High likelihood of IDH crash. Review AI prescription below or alert attending nephrologist.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif pred.crash_probability >= active_safety_t:
                    effective_tier = "Moderate Risk (Safety Alert)"
                    effective_alert = True
                    policy_note = f" • <em>{cutoff_tag}</em>" if policy_mode != POLICY_UNIFORM else ""
                    st.markdown(
                        f"""
                        <div class="alert-warning">
                            <strong>⚠️ MODERATE RISK — {pred.crash_probability:.2%}</strong> (Safety Cutoff &ge; {active_safety_t:.1%}{policy_note})<br>
                            Early-warning zone: increase BP check frequency and consider preventive machine adjustments.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    effective_tier = "Low Risk"
                    effective_alert = False
                    st.markdown(
                        f"""
                        <div class="alert-safe">
                            <strong>✅ LOW RISK — {pred.crash_probability:.2%}</strong> (Below {active_safety_t:.1%} — {cutoff_tag})<br>
                            Hemodynamically stable pre-dialysis profile. Standard monitoring protocol applies.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Non-blocking Out-of-Distribution Doctor's Intervention Banner (< 1st or > 99th percentile)
            if pred.ood_warnings:
                warn_bullets = "\n".join(f"- {w}" for w in pred.ood_warnings)
                st.error(
                    "**🩺 Doctor's Intervention Required — Extreme Vitals Detected (< 1st or > 99th Percentile):** "
                    "One or more readings fall outside the 1st–99th percentile of historical training data, "
                    "where tree-based risk estimates can shift sharply. Consult the attending physician before initiating or modifying dialysis:\n\n"
                    f"{warn_bullets}"
                )

            # Compact Risk Gauge
            st.plotly_chart(
                build_risk_gauge_plotly(pred.crash_probability, active_safety_t, max_f1_thresh),
                width="stretch",
                config=PLOTLY_CFG,
                key="t1_risk_gauge",
            )

            # Persistent Live Prescriptive AI Checklist & Step-by-Step Lever Controls
            rx = st.session_state.get("last_live_rx")
            if effective_alert or rx is not None:
                if effective_alert:
                    btn_label = (
                        "🔄 Recalculate Prescription from Current Settings"
                        if rx is not None
                        else "✨ Suggest Safe Machine Prescription (AI Rx)"
                    )
                    if st.button(btn_label, type="primary", width="stretch"):
                        rx = generate_live_prescription(engine, payload, pred.crash_probability, active_safety_t)
                        st.session_state["last_live_rx"] = rx

                if rx is not None:
                    if not rx["changes"]:
                        st.session_state["last_prescription_summary"] = (
                            "  - No machine-only adjustment reduced risk. Direct clinical escalation recommended."
                        )
                        st.warning(
                            "No machine-only adjustment reduced risk for this profile. "
                            "Direct clinical escalation (UF hold, saline bolus, or physician review) is recommended."
                        )
                    else:
                        base_rx_prob = rx.get("orig_prob", pred.crash_probability)
                        orig_vals = rx.get("orig_values", {})
                        badge = (
                            f"TARGET: BELOW {active_safety_t:.1%}"
                            if rx["rescued"]
                            else "PARTIAL MITIGATION — ESCALATION ADVISED"
                        )

                        applied_count = sum(
                            1
                            for lev, target_v in rx["changes"].items()
                            if np.isclose(float(payload[lev]), float(target_v), atol=1e-3)
                        )
                        total_steps = len(rx["changes"])

                        plain_lines = [
                            f"  - Status: {badge} ({base_rx_prob:.2%} -> {rx['new_prob']:.2%}, -{rx['risk_drop']:.2%})"
                        ]
                        for lev, target_v in rx["changes"].items():
                            cfg = RAW_LEVER_CONFIG[lev]
                            start_v = float(orig_vals.get(lev, payload[lev]))
                            action = "Increase" if target_v > start_v else "Lower"
                            plain_lines.append(
                                f"  - {action} {cfg['label']}: {start_v:.1f} {cfg['unit']} -> {target_v:.1f} {cfg['unit']}"
                            )
                        st.session_state["last_prescription_summary"] = "\n".join(plain_lines)

                        st.markdown(
                            f"""
                            <div class="rx-box">
                                <strong>🤖 Recommended Bedside Adjustments ({badge}) — {applied_count}/{total_steps} Applied</strong><br>
                                <strong>Baseline &rarr; Full-Rx Target:</strong> {base_rx_prob:.2%} &rarr; {rx['new_prob']:.2%}
                                (<strong>-{rx['risk_drop']:.2%}</strong>) &nbsp;|&nbsp;
                                <strong>Live Current Risk:</strong> <code>{pred.crash_probability:.2%}</code>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        for lev, target_v in rx["changes"].items():
                            cfg = RAW_LEVER_CONFIG[lev]
                            start_v = float(orig_vals.get(lev, payload[lev]))
                            curr_v = float(payload[lev])
                            is_applied = np.isclose(curr_v, float(target_v), atol=1e-3)
                            action = "Increase" if target_v > start_v else "Lower"

                            step_c1, step_c2 = st.columns([3.2, 1.0])
                            with step_c1:
                                if is_applied:
                                    st.markdown(
                                        f"✅ **{action} {cfg['label']}:** `{start_v:.1f}` → **`{target_v:.1f} {cfg['unit']}`** *(Applied)*"
                                    )
                                else:
                                    st.markdown(
                                        f"⏳ **{action} {cfg['label']}:** `{start_v:.1f}` → **`{target_v:.1f} {cfg['unit']}`** *(Current: `{curr_v:.1f}`)*"
                                    )
                            with step_c2:
                                if not is_applied:
                                    st.button(
                                        "Apply",
                                        key=f"apply_step_{lev}",
                                        on_click=apply_live_prescription_callback,
                                        args=({lev: target_v},),
                                        width="stretch",
                                    )

                        act_c1, act_c2 = st.columns(2)
                        with act_c1:
                            st.button(
                                "✅ Apply All Recommended Settings",
                                on_click=apply_live_prescription_callback,
                                args=(rx["changes"],),
                                disabled=(applied_count == total_steps),
                                width="stretch",
                            )
                        with act_c2:
                            st.button(
                                "↩️ Revert All to Pre-Rx",
                                on_click=apply_live_prescription_callback,
                                args=(orig_vals,),
                                disabled=(
                                    applied_count == 0
                                    and all(
                                        np.isclose(float(payload[k]), float(v), atol=1e-3)
                                        for k, v in orig_vals.items()
                                    )
                                ),
                                width="stretch",
                            )

            # Compute SHAP + Handoff Report & Render Top-Accessible Download Button
            explainer = load_shap_explainer(engine)
            impact_df = explain_patient_live(engine, explainer, payload, top_n=8)

            handoff_note = build_bedside_handoff_report(
                patient_data=payload,
                crash_prob=pred.crash_probability,
                alert=effective_alert,
                risk_tier=effective_tier,
                active_safety_t=active_safety_t,
                policy_label=f"{policy_mode} ({cutoff_tag})",
                impact_df=impact_df,
                prescription_text=st.session_state.get("last_prescription_summary"),
                ood_warnings=pred.ood_warnings,
            )
            pdf_order_bytes = build_bedside_handoff_pdf(
                patient_data=payload,
                crash_prob=pred.crash_probability,
                alert=effective_alert,
                risk_tier=effective_tier,
                active_safety_t=active_safety_t,
                policy_label=f"{policy_mode} ({cutoff_tag})",
                impact_df=impact_df,
                prescription_text=st.session_state.get("last_prescription_summary"),
                ood_warnings=pred.ood_warnings,
            )
            with dl_col:
                st.download_button(
                    label="🖨️ Order Sheet (.pdf)",
                    data=pdf_order_bytes,
                    file_name=f"idh_order_sheet_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key="t1_dl_pdf",
                )
                st.download_button(
                    label="📄 Handoff (.txt)",
                    data=handoff_note,
                    file_name=f"bedside_handoff_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                    mime="text/plain",
                    width="stretch",
                    key="t1_dl_txt",
                )

            # Grouped 3-Tab Visual Explanation Hub
            v_tab1, v_tab2, v_tab3 = st.tabs([
                "📊 Key Risk Drivers (SHAP)",
                "📉 4-Hour BP Trajectory",
                "🗺️ 2D Machine Safe-Zone Map",
            ])

            with v_tab1:
                st.plotly_chart(
                    build_shap_figure(impact_df),
                    width="stretch",
                    config=PLOTLY_CFG,
                    key="t1_shap_chart",
                )

            with v_tab2:
                st.plotly_chart(
                    build_4hr_bp_trajectory_plotly(
                        sbp_start=systolic_bp,
                        orig_prob=pred.crash_probability,
                        safety_cutoff=active_safety_t,
                        rx_prob=rx["new_prob"] if (rx and rx["changes"]) else None,
                    ),
                    width="stretch",
                    config=PLOTLY_CFG,
                    key="t1_bp_traj",
                )

            with v_tab3:
                st.plotly_chart(
                    build_2d_risk_contour_live(
                        _engine=engine,
                        base_payload=payload,
                        safety_cutoff=active_safety_t,
                        rx_changes=rx["changes"] if (rx and rx["changes"]) else None,
                    ),
                    width="stretch",
                    config=PLOTLY_CFG,
                    key="t1_contour_map",
                )

            # Live Shift Session History Log (Tab 1)
            if "bedside_session_log" not in st.session_state:
                st.session_state["bedside_session_log"] = []

            log_c1, log_c2 = st.columns([2.2, 1.0])
            with log_c1:
                if st.button("➕ Log Current Patient to Shift History", width="stretch", key="btn_log_bedside"):
                    rx_status = (
                        f"Rx -> {rx['new_prob']:.1%}"
                        if (rx and rx.get("changes"))
                        else ("Alert Only" if effective_alert else "Stable")
                    )
                    st.session_state["bedside_session_log"].append({
                        "Logged_At": datetime.now().strftime("%H:%M:%S"),
                        "Age": int(age),
                        "Sex": sex_str,
                        "SBP_mmHg": int(systolic_bp),
                        "IDWG_kg": round(float(weight_gain), 2),
                        "Crash_Risk": f"{pred.crash_probability:.1%}",
                        "Cutoff": f"{active_safety_t:.1%}",
                        "Risk_Tier": effective_tier.split(" (")[0],
                        "OOD_Flags": len(pred.ood_warnings),
                        "Policy": policy_mode,
                        "AI_Rx_Status": rx_status,
                    })
                    st.toast("Patient assessment added to Live Shift Session Log.")
            with log_c2:
                if st.button(
                    "🗑️ Clear Log",
                    width="stretch",
                    key="btn_clear_bedside_log",
                    disabled=(len(st.session_state["bedside_session_log"]) == 0),
                ):
                    st.session_state["bedside_session_log"] = []
                    st.rerun()

            logged_rows = st.session_state["bedside_session_log"]
            if logged_rows:
                with st.expander(f"🗒️ Live Shift Session Log ({len(logged_rows)} assessed)", expanded=True):
                    log_df = pd.DataFrame(logged_rows)
                    st.dataframe(log_df, hide_index=True, width="stretch")
                    st.download_button(
                        label="⬇️ Export Session History (.csv)",
                        data=log_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"bedside_session_log_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv",
                        width="stretch",
                        key="btn_dl_session_log_csv",
                    )

        except ValidationError as exc:
            st.error("⚠️ Clinical Input Validation Failed (Pydantic Guardrail):")
            for err in exc.errors():
                loc = " → ".join(str(x) for x in err["loc"]) if err["loc"] else "Physiological Check"
                st.warning(f"**{loc}:** {err['msg']}")


# ==============================================================================
# TAB 2: BATCH WARD SCREENING + SHIFT-WIDE RX & PATIENT DRILL-DOWN
# ==============================================================================
with tab_batch:
    st.subheader("Batch Dialysis Ward Screening & Shift-Wide Prescriptive Triage")
    st.caption(
        f"Active Policy: **{policy_mode}**. Upload a morning-shift CSV containing the 18 raw clinical features—"
        "or load the built-in 6-patient ward shift demo."
    )

    sample_df = pd.DataFrame([
        {"Sex": 1, "Age": 55.0, "Dialyzer": 1.0, "Dialysate_Bath": 1.0, "Dry_Weight": 72.0, "Pre_Weight": 73.5, "Weight_Gain": 1.5, "Dialysate_Temperature": 36.5, "Blood_Flow": 320.0, "Dialysate_Flow": 500.0,
            "Dialysate_Conductivity": 14.0, "Arterial_Pressure": -130.0, "Venous_Pressure": 135.0, "Transmembrane_Pressure": 85.0, "Systolic_BP": 138.0, "Diastolic_BP": 82.0, "Pulse": 74.0, "Patient_Temperature": 36.6},
        {"Sex": 2, "Age": 74.0, "Dialyzer": 1.0, "Dialysate_Bath": 2.0, "Dry_Weight": 58.0, "Pre_Weight": 61.8, "Weight_Gain": 3.8, "Dialysate_Temperature": 37.0, "Blood_Flow": 300.0, "Dialysate_Flow": 500.0,
            "Dialysate_Conductivity": 13.8, "Arterial_Pressure": -160.0, "Venous_Pressure": 145.0, "Transmembrane_Pressure": 165.0, "Systolic_BP": 96.0, "Diastolic_BP": 58.0, "Pulse": 92.0, "Patient_Temperature": 36.8},
        {"Sex": 2, "Age": 86.0, "Dialyzer": 2.0, "Dialysate_Bath": 1.0, "Dry_Weight": 47.5, "Pre_Weight": 48.9, "Weight_Gain": 1.4, "Dialysate_Temperature": 35.5, "Blood_Flow": 450.0, "Dialysate_Flow": 790.0,
            "Dialysate_Conductivity": 14.0, "Arterial_Pressure": -195.0, "Venous_Pressure": 125.0, "Transmembrane_Pressure": 180.0, "Systolic_BP": 197.0, "Diastolic_BP": 112.0, "Pulse": 77.0, "Patient_Temperature": 36.6},
        {"Sex": 1, "Age": 69.0, "Dialyzer": 5.0, "Dialysate_Bath": 1.0, "Dry_Weight": 73.0, "Pre_Weight": 74.4, "Weight_Gain": 1.4, "Dialysate_Temperature": 35.5, "Blood_Flow": 450.0, "Dialysate_Flow": 798.0,
            "Dialysate_Conductivity": 14.8, "Arterial_Pressure": -185.0, "Venous_Pressure": 170.0, "Transmembrane_Pressure": 135.0, "Systolic_BP": 93.0, "Diastolic_BP": 40.0, "Pulse": 70.0, "Patient_Temperature": 35.9},
        {"Sex": 2, "Age": 82.0, "Dialyzer": 2.0, "Dialysate_Bath": 1.0, "Dry_Weight": 49.0, "Pre_Weight": 49.6, "Weight_Gain": 0.6, "Dialysate_Temperature": 35.5, "Blood_Flow": 410.0, "Dialysate_Flow": 640.0,
            "Dialysate_Conductivity": 14.0, "Arterial_Pressure": -190.0, "Venous_Pressure": 170.0, "Transmembrane_Pressure": 50.0, "Systolic_BP": 104.0, "Diastolic_BP": 79.0, "Pulse": 79.0, "Patient_Temperature": 36.8},
        {"Sex": 1, "Age": 62.0, "Dialyzer": 3.0, "Dialysate_Bath": 2.0, "Dry_Weight": 81.0, "Pre_Weight": 84.5, "Weight_Gain": 3.5, "Dialysate_Temperature": 36.5, "Blood_Flow": 380.0, "Dialysate_Flow": 600.0,
            "Dialysate_Conductivity": 13.9, "Arterial_Pressure": -175.0, "Venous_Pressure": 155.0, "Transmembrane_Pressure": 150.0, "Systolic_BP": 168.0, "Diastolic_BP": 94.0, "Pulse": 88.0, "Patient_Temperature": 36.7},
    ])

    b_act1, b_act2 = st.columns([1, 1])
    with b_act1:
        st.download_button(
            label="⬇️ Download Sample Ward CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_ward_sessions.csv",
            mime="text/csv",
            width="stretch",
        )
    with b_act2:
        if st.button("🚀 Load Built-In Demo Ward Shift (6 Patients)", type="primary", width="stretch"):
            st.session_state["use_demo_batch"] = True
            st.session_state.pop("ward_shift_rx_df", None)

    uploaded_file = st.file_uploader("Or Upload Custom Patient Sessions CSV", type=["csv"])
    if uploaded_file is not None:
        st.session_state["use_demo_batch"] = False

    active_batch_df = None
    if uploaded_file is not None:
        active_batch_df = pd.read_csv(uploaded_file)
    elif st.session_state.get("use_demo_batch"):
        active_batch_df = sample_df.copy()

    if active_batch_df is not None:
        try:
            missing_cols = [c for c in engine.expected_features if c not in active_batch_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
            else:
                records = active_batch_df[engine.expected_features].to_dict(orient="records")
                preds = engine.predict_batch(records)

                results_df = active_batch_df.copy()
                probs = [p.crash_probability for p in preds]
                cutoffs = [
                    get_effective_safety_cutoff(row["Age"], policy_mode, policy_ctx)[0]
                    for _, row in results_df.iterrows()
                ]
                alerts = [pr >= ct for pr, ct in zip(probs, cutoffs)]
                tiers = [
                    "High Risk" if pr >= max_f1_thresh else (
                        "Moderate Risk (Safety Alert)" if pr >= ct else "Low Risk")
                    for pr, ct in zip(probs, cutoffs)
                ]

                ood_lists = [list(getattr(p, "ood_warnings", []) or []) for p in preds]
                ood_counts = [len(w) for w in ood_lists]
                ood_texts = [" ; ".join(w) if w else "None" for w in ood_lists]

                results_df.insert(0, "OOD_Warnings", ood_texts)
                results_df.insert(0, "OOD_Flags", ood_counts)
                results_df.insert(0, "Risk_Tier", tiers)
                results_df.insert(0, "Hypotension_Alert", alerts)
                results_df.insert(0, "Applied_Cutoff", cutoffs)
                results_df.insert(0, "Crash_Probability", probs)
                results_df = results_df.sort_values("Crash_Probability", ascending=False).reset_index(drop=True)

                ood_patient_count = int((results_df["OOD_Flags"] > 0).sum())

                b1, b2, b3, b4, b5 = st.columns(5)
                b1.metric("Total Screened", len(results_df))
                b2.metric("High Risk", int((results_df["Risk_Tier"] == "High Risk").sum()))
                safety_tag = "Uniform" if policy_mode == POLICY_UNIFORM else "OOF Policy"
                b3.metric(f"Safety Alerts ({safety_tag})", int(results_df["Risk_Tier"].str.startswith("Moderate").sum()))
                b4.metric("Low Risk", int((results_df["Risk_Tier"] == "Low Risk").sum()))
                b5.metric("OOD Flagged", f"{ood_patient_count} / {len(results_df)}")

                st.dataframe(results_df, width="stretch", height=255)

                # Shift-Level Distribution-Shift (OOD) Audit
                vital_drift_counts: dict[str, dict] = {}
                for w_list in ood_lists:
                    seen_in_pt = set()
                    for w_msg in w_list:
                        v_name = w_msg.split(":")[0].split("(")[0].strip() or "Vital"
                        if v_name not in vital_drift_counts:
                            vital_drift_counts[v_name] = {"count": 0, "sample": w_msg}
                        if v_name not in seen_in_pt:
                            vital_drift_counts[v_name]["count"] += 1
                            seen_in_pt.add(v_name)

                ood_summary_df = pd.DataFrame([
                    {
                        "Drifting_Vital": v,
                        "Patients_Flagged": info["count"],
                        "Shift_Drift_Rate": f"{(info['count'] / max(len(results_df), 1)) * 100.0:.1f}%",
                        "Sample_Warning": info["sample"],
                    }
                    for v, info in sorted(vital_drift_counts.items(), key=lambda x: -x[1]["count"])
                ])

                if ood_patient_count > 0:
                    drift_pct = ood_patient_count / max(len(results_df), 1) * 100.0
                    st.warning(
                        f"**Shift Distribution-Shift (OOD) Caution:** `{ood_patient_count} / {len(results_df)}` "
                        f"screened patients (`{drift_pct:.1f}%`) have vitals outside the 1st–99th percentile training envelope."
                    )
                    with st.expander("🔍 View Shift-Level Drifting Vitals Breakdown", expanded=True):
                        st.dataframe(ood_summary_df, hide_index=True, width="stretch")
                else:
                    st.success(
                        f"**Shift Distribution-Shift (OOD) Check Passed:** `0 / {len(results_df)}` patients "
                        "flagged outside the 1st–99th percentile historical training envelope."
                    )

                alerted_rows = results_df[results_df["Hypotension_Alert"] == True]
                if not alerted_rows.empty:
                    if st.button(f"✨ Generate Shift-Wide AI Prescriptions ({len(alerted_rows)} Flagged Patients)"):
                        rx_rows = []
                        for idx, row in alerted_rows.iterrows():
                            row_payload = {k: row[k] for k in engine.expected_features}
                            rx_res = generate_live_prescription(
                                engine, row_payload, float(row["Crash_Probability"]), float(row["Applied_Cutoff"])
                            )
                            if rx_res["changes"]:
                                desc = " | ".join(
                                    f"{RAW_LEVER_CONFIG[k]['label']}: {row[k]:.1f} -> {v:.1f} {RAW_LEVER_CONFIG[k]['unit']}"
                                    for k, v in rx_res["changes"].items()
                                )
                            else:
                                desc = "Escalate to Nephrologist (UF Hold / Saline)"
                            rx_rows.append({
                                "Ward_Rank": f"#{idx + 1}",
                                "Age": int(row["Age"]),
                                "Applied_Cutoff": f"{float(row['Applied_Cutoff']):.2%}",
                                "Baseline_Risk": f"{row['Crash_Probability']:.1%}",
                                "Projected_Risk": f"{rx_res['new_prob']:.1%}",
                                "Status": "Rescued" if rx_res["rescued"] else "Escalate",
                                "Recommended_Bedside_Order": desc,
                            })
                        st.session_state["ward_shift_rx_df"] = pd.DataFrame(rx_rows)

                    if "ward_shift_rx_df" in st.session_state:
                        st.markdown("#### 📋 Automated Shift Intervention Orders")
                        st.dataframe(st.session_state["ward_shift_rx_df"], hide_index=True, width="stretch")

                with st.expander("🔍 Inspect Live TreeSHAP Risk Drivers for Any Ward Patient", expanded=False):
                    ward_labels = [
                        f"Rank #{i + 1} — Age {int(r['Age'])} | SBP {int(r['Systolic_BP'])} mmHg | Risk {r['Crash_Probability']:.1%} ({r['Risk_Tier']})"
                        for i, r in results_df.iterrows()
                    ]
                    chosen_ward_str = st.selectbox("Select Screened Patient", ward_labels, key="ward_drilldown_select")
                    w_idx = ward_labels.index(chosen_ward_str)
                    w_payload = {k: results_df.iloc[w_idx][k] for k in engine.expected_features}
                    w_explainer = load_shap_explainer(engine)
                    w_impact = explain_patient_live(engine, w_explainer, w_payload, top_n=8)
                    st.plotly_chart(
                        build_shap_figure(w_impact, title_txt=f"Ward Rank #{w_idx + 1} — Live TreeSHAP Attribution"),
                        width="stretch",
                        config=PLOTLY_CFG,
                        key="ward_drilldown_shap",
                    )

                ward_pdf_bytes = build_ward_triage_pdf(
                    results_df=results_df,
                    policy_label=policy_mode,
                    shift_rx_df=st.session_state.get("ward_shift_rx_df"),
                    ood_summary_df=ood_summary_df,
                )
                exp_col1, exp_col2, exp_col3 = st.columns(3)
                with exp_col1:
                    st.download_button(
                        label="🖨️ Shift Order Sheet (.pdf)",
                        data=ward_pdf_bytes,
                        file_name=f"ward_triage_order_sheet_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                        width="stretch",
                        key="btn_download_ward_pdf",
                    )
                with exp_col2:
                    triage_report = build_ward_triage_report(results_df, policy_mode)
                    st.download_button(
                        label="📋 Shift Triage Report (.txt)",
                        data=triage_report,
                        file_name=f"ward_triage_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain",
                        width="stretch",
                        key="btn_download_ward_txt",
                    )
                with exp_col3:
                    st.download_button(
                        label="⬇️ Export Triage Results CSV",
                        data=results_df.to_csv(index=False).encode("utf-8"),
                        file_name="ward_triage_predictions.csv",
                        mime="text/csv",
                        width="stretch",
                        key="btn_download_ward_csv",
                    )
        except ValidationError as exc:
            st.error("⚠️ One or more rows failed Pydantic clinical validation:")
            for err in exc.errors()[:5]:
                st.warning(f"• {err['msg']}")
        except Exception as exc:
            st.error(f"Batch screening failed: {exc}")


# ==============================================================================
# TAB 3: HOLDOUT AUDIT & AI COUNTERFACTUAL SIMULATOR
# ==============================================================================
with tab_cf:
    st.subheader("Holdout Cohort Audit & 6-Dial What-If Counterfactual Simulator")

    ctrl_col1, ctrl_col2 = st.columns([1.0, 1.45], gap="large")

    with ctrl_col1:
        threshold_mode = st.radio(
            "Operational Cutoff Mode",
            options=[
                f"Clinical Safety Mode ({base_clinical_thresh:.2f} | >=65% Recall)",
                f"Balanced Max-F1 Mode ({max_f1_thresh:.2f} | Max F1)",
            ],
            index=0,
            key="cf_threshold_mode",
        )
        active_threshold = base_clinical_thresh if "Clinical Safety" in threshold_mode else max_f1_thresh

    with ctrl_col2:
        selection_mode = st.radio(
            "Patient Selection Method",
            ["Clinical Case-Study Presets", "Search Any Holdout Session"],
            index=0,
            horizontal=True,
            key="cf_selection_mode",
        )

        if selection_mode == "Clinical Case-Study Presets":
            preset_map = {
                f"Rescued Crash — Session {archetypes['tp_rescued']['df_index']} ({archetypes['tp_rescued']['pred_prob']:.1%})": archetypes["tp_rescued"]["pos_idx"],
                f"High-Risk Caught Crash — Session {archetypes['tp_caught']['df_index']} ({archetypes['tp_caught']['pred_prob']:.1%})": archetypes["tp_caught"]["pos_idx"],
                f"False Alarm Audit — Session {archetypes['fp_alarm']['df_index']} ({archetypes['fp_alarm']['pred_prob']:.1%})": archetypes["fp_alarm"]["pos_idx"],
                f"Stable Baseline — Session {archetypes['tn_stable']['df_index']} ({archetypes['tn_stable']['pred_prob']:.1%})": archetypes["tn_stable"]["pos_idx"],
            }
            chosen_preset = st.selectbox("Clinical Archetype", list(preset_map.keys()))
            pos_idx = int(preset_map[chosen_preset])
        else:
            high_risk_only = st.checkbox(
                f"Filter to High-Risk Sessions Only (Prob >= {base_clinical_thresh:.2f})", value=True
            )
            candidate_positions = (
                np.where(y_prob_test >= base_clinical_thresh)[0] if high_risk_only else np.arange(len(X_test))
            )
            session_options = [
                f"Session {int(X_test.index[p])} (Row #{p} | Orig Risk: {y_prob_test[p]:.1%})"
                for p in candidate_positions
            ]
            chosen_str = st.selectbox("Holdout Session", session_options)
            pos_idx = int(candidate_positions[session_options.index(chosen_str)])

    orig_row = X_test.iloc[pos_idx]
    session_id = int(X_test.index[pos_idx])
    actual_outcome = int(y_test.iloc[pos_idx])
    orig_prob = float(y_prob_test[pos_idx])

    if st.session_state.get("active_pos_idx") != pos_idx:
        st.session_state["active_pos_idx"] = pos_idx
        set_sliders_from_series(orig_row)

    st.markdown(
        f"**Active Patient:** `Session ID {session_id}` (Holdout Row `#{pos_idx}`) &nbsp;|&nbsp; "
        f"**Actual Outcome:** `{'IDH Crash (1)' if actual_outcome == 1 else 'Stable Session (0)'}` &nbsp;|&nbsp; "
        f"**Active Cutoff:** `{active_threshold:.2f}`"
    )

    cf_match = cf_df[cf_df["Holdout_Row"] == pos_idx]
    has_cf = len(cf_match) > 0 and pos_idx in cf_rows_dict

    sim_row = orig_row.copy()
    for lev in actionable_levers:
        sim_row[lev] = float(st.session_state[f"slider_{lev}"])

    sim_df = pd.DataFrame([sim_row.values], columns=feature_names)
    sim_prob = float(champion_model.predict_proba(sim_df)[0, 1])
    delta_prob = sim_prob - orig_prob
    modified_dials = [
        lev for lev in actionable_levers
        if not np.isclose(float(sim_row[lev]), float(orig_row[lev]), atol=1e-4)
    ]

    if sim_prob >= active_threshold:
        if has_cf and not bool(cf_match.iloc[0]["Rescued_Below_Cutoff"]):
            st.markdown(
                f"""
                <div class="alert-warning">
                    <strong>⚠️ SEVERE HIGH-RISK ALERT ({sim_prob:.2%} &ge; {active_threshold:.2f}) — MEDICAL ESCALATION ADVISED</strong><br>
                    Baseline frailty keeps this session above the safety cutoff even after 3 machine dial adjustments.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="alert-danger">
                    <strong>🚨 HIGH-RISK IDH CRASH ALERT ({sim_prob:.2%} &ge; {active_threshold:.2f})</strong><br>
                    Click <strong>Apply AI Prescription</strong> below or adjust the bedside machine dials on the right.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div class="alert-safe">
                <strong>✅ HEMODYNAMICALLY STABLE ({sim_prob:.2%} &lt; {active_threshold:.2f})</strong><br>
                Current dialysis machine configuration sits safely below the active clinical alert threshold.
            </div>
            """,
            unsafe_allow_html=True,
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baseline Crash Risk", f"{orig_prob:.2%}")
    k2.metric("Simulated What-If Risk", f"{sim_prob:.2%}", delta=f"{delta_prob:+.2%}", delta_color="inverse")
    k3.metric("Active Safety Cutoff", f"{active_threshold:.2%}")
    k4.metric("Machine Dials Modified", f"{len(modified_dials)} / {len(actionable_levers)}")

    st.divider()

    col_left, col_right = st.columns([1.15, 1.15], gap="large")

    with col_left:
        st.markdown("#### 🤖 AI Counterfactual Prescription")
        if has_cf:
            r = cf_match.iloc[0]
            rescued_flag = bool(r["Rescued_Below_Cutoff"])
            status_badge = f"RESCUED BELOW {base_clinical_thresh:.2f}" if rescued_flag else "PARTIAL MITIGATION (ESCALATE)"
            recipe_items = "".join(
                f"<br>&nbsp;&nbsp;• <code>{part.strip()}</code>"
                for part in str(r["Clinical_Prescription"]).split("|")
            )

            st.markdown(
                f"""
                <div class="rx-box">
                    <strong>Recommended Bedside Adjustment ({status_badge})</strong><br>
                    • <strong>Projected Risk Shift:</strong> {r['Original_Prob']:.2%} &rarr; {r['Counterfactual_Prob']:.2%} (<strong>-{r['Risk_Reduction']:.2%}</strong>)<br>
                    • <strong>Dials Changed:</strong> {int(r['Levers_Changed'])} setting(s)<br>
                    • <strong>Exact Recipe:</strong>{recipe_items}
                </div>
                """,
                unsafe_allow_html=True,
            )

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("✨ Apply AI Prescription", type="primary", width="stretch"):
                    set_sliders_from_series(cf_rows_dict[pos_idx])
                    st.rerun()
            with btn_col2:
                if st.button("↩️ Reset Dials", width="stretch"):
                    set_sliders_from_series(orig_row)
                    st.rerun()
        else:
            st.info(
                f"This session already starts safely below the {base_clinical_thresh:.2f} Clinical Safety Threshold. "
                "You can still test manual 'What-If' changes on the right."
            )
            if st.button("↩️ Reset Dials", width="stretch"):
                set_sliders_from_series(orig_row)
                st.rerun()

        st.plotly_chart(
            build_before_after_plotly(orig_prob, sim_prob, active_threshold),
            width="stretch",
            config=PLOTLY_CFG,
            key="cf_before_after_chart",
        )

    with col_right:
        st.markdown("#### 🎛️ Actionable Dialysis Machine Levers")
        s_cols = st.columns(2)
        for idx, lev in enumerate(actionable_levers):
            cfg = get_lever_config(lev)
            disp_name = lever_display_names.get(lev, lev)
            orig_v = float(orig_row[lev])

            with s_cols[idx % 2]:
                label_txt = f"{disp_name} (Orig: {orig_v:.3f})"
                help_txt = f"Empirical 5th–95th percentile range: [{cfg['safe_min']:.3f}, {cfg['safe_max']:.3f}]"
                if cfg["is_discrete"]:
                    st.select_slider(
                        label=label_txt,
                        options=cfg["options"],
                        key=f"slider_{lev}",
                        format_func=lambda x: f"{x:.3f}",
                        help=help_txt,
                    )
                else:
                    st.slider(
                        label=label_txt,
                        min_value=cfg["min_val"],
                        max_value=cfg["max_val"],
                        step=0.001,
                        key=f"slider_{lev}",
                        format="%.3f",
                        help=help_txt,
                    )

        with st.expander("View Locked Immutable Patient Baselines (Normalized)"):
            key_vitals = [
                "Systolic_BP", "Diastolic_BP", "Pulse_Pressure", "Mean_Arterial_Pressure",
                "Relative_Weight_Gain", "Pre_Weight", "Dry_Weight", "Age", "Pulse", "Patient_Temperature",
            ]
            vital_rows = [
                {"Clinical Feature": f.replace("_", " "), "Normalized Value": f"{float(orig_row[f]):.3f}"}
                for f in key_vitals if f in orig_row.index
            ]
            st.dataframe(pd.DataFrame(vital_rows), hide_index=True, width="stretch")


# ==============================================================================
# TAB 4: COHORT VALIDATION, CALIBRATION, THRESHOLD LAB & FAIRNESS AUDIT
# ==============================================================================
with tab_analytics:
    st.subheader(
        f"System-Wide Validation, Calibration & Clinical Equity Audit ({len(X_test):,} Holdout Sessions)"
    )

    rescue_rate = float(cf_df["Rescued_Below_Cutoff"].mean() * 100.0)
    rescued_count = int(cf_df["Rescued_Below_Cutoff"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout Evaluation Cohort", f"{len(X_test):,} sessions")
    c2.metric(f"High-Risk Flagged (>= {base_clinical_thresh:.2f})", f"{len(cf_df)} sessions")
    c3.metric("Counterfactual Rescue Rate", f"{rescue_rate:.1f}%", f"{rescued_count}/{len(cf_df)} rescued")
    c4.metric("Brier Calibration Score", f"{brier_score:.4f}", "Beats 0.1623 baseline")

    st.divider()

    # 1. Interactive Clinical Threshold Trade-Off Simulator
    st.markdown("### 🎚️ Interactive Clinical Threshold Trade-Off Simulator")
    st.caption(
        f"Slide the operational alert threshold across all {len(X_test):,} unseen holdout sessions to inspect live "
        "clinical workload vs. crash detection sensitivity."
    )

    sim_t = st.slider(
        "Simulated Operational Alert Threshold",
        min_value=0.30,
        max_value=0.70,
        value=base_clinical_thresh,
        step=0.01,
        key="tab4_threshold_slider",
    )

    y_true_arr = np.asarray(y_test)
    y_pred_sim = (y_prob_test >= sim_t).astype(int)
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_true_arr, y_pred_sim, labels=[0, 1]).ravel()
    rec_s = recall_score(y_true_arr, y_pred_sim, zero_division=0) * 100.0
    prec_s = precision_score(y_true_arr, y_pred_sim, zero_division=0) * 100.0
    f1_s = f1_score(y_true_arr, y_pred_sim, zero_division=0)

    t1, t2, t3, t4, t5, t6 = st.columns(6)
    t1.metric("Crashes Caught (TP)", f"{int(tp_s)} / {int(tp_s + fn_s)}")
    t2.metric("Crashes Missed (FN)", f"{int(fn_s)}")
    t3.metric("False Alarms (FP)", f"{int(fp_s)}")
    t4.metric("Sensitivity (Recall)", f"{rec_s:.1f}%")
    t5.metric("Precision (PPV)", f"{prec_s:.1f}%")
    t6.metric("F1-Score", f"{f1_s:.3f}")

    st.divider()

    # 2. Subgroup Fairness Audit & Unified Leak-Free OOF Age Mitigation Impact
    st.markdown("### ⚖️ Subgroup Fairness & Leak-Free OOF Age Mitigation Audit")
    st.caption(
        f"Active sidebar policy: **{policy_mode}**. Age Cohort metrics pull directly from the leak-free "
        f"5-fold OOF training-quartile audit (`{q1_max:.0f} / {q2_max:.0f} / {q3_max:.0f}` yrs) when available."
    )

    oof_raw = policy_ctx["oof_fairness_df"]
    oof_uniform_df = get_policy_fairness_slice(oof_raw, "Uniform")
    active_kw = "Smooth OOF" if policy_mode == POLICY_SMOOTH_OOF else (
        "Leak-Free OOF" if policy_mode == POLICY_OOF_QUARTILES else "Uniform"
    )
    oof_active_df = get_policy_fairness_slice(oof_raw, active_kw)

    clean_disparity = disparity_df.copy().rename(columns={
        "Audit_Dimension": "Audit Dimension",
        "Subgroups_Evaluated": "Subgroups",
        "Recall_Baseline_Disparity_Pct": "Baseline Recall Gap",
        "PR_AUC_Disparity": "PR-AUC Gap",
        "CF_Rescue_Disparity_Pct": "CF Rescue Gap",
        "Clinical_Safety_Floor_Met": "Safety Floor Met",
    })
    clean_disparity["Active Recall Gap"] = clean_disparity["Baseline Recall Gap"]

    age_row_mask = clean_disparity["Audit Dimension"] == "Age Cohort"
    if oof_uniform_df is not None and oof_active_df is not None:
        clean_disparity.loc[age_row_mask, "Baseline Recall Gap"] = float(
            oof_uniform_df["Cohort_Recall_Disparity_Pct"].iloc[0]
        )
        clean_disparity.loc[age_row_mask, "Active Recall Gap"] = float(
            oof_active_df["Cohort_Recall_Disparity_Pct"].iloc[0]
        )
        clean_disparity.loc[age_row_mask, "Safety Floor Met"] = bool(
            oof_active_df["Meets_65_Floor"].all()
        )
    elif policy_mode != POLICY_UNIFORM:
        clean_disparity.loc[age_row_mask, "Active Recall Gap"] = age_disp_after
        clean_disparity.loc[age_row_mask, "Safety Floor Met"] = bool(
            (age_mit_df["Mitigated_Recall_Pct"] >= 65.0).all()
        )

    display_disp = clean_disparity[[
        "Audit Dimension", "Subgroups",
        "Baseline Recall Gap", "Active Recall Gap",
        "PR-AUC Gap", "CF Rescue Gap", "Safety Floor Met",
    ]]
    st.dataframe(
        display_disp.style.format({
            "Baseline Recall Gap": "{:.2f}%",
            "Active Recall Gap": "{:.2f}%",
            "PR-AUC Gap": "{:.4f}",
            "CF Rescue Gap": "{:.2f}%",
        }),
        hide_index=True,
        width="stretch",
        height=145,
    )

    selected_dim = st.radio(
        "Select Stratification Dimension to Inspect",
        options=["Patient Sex", "Age Cohort", "Fluid Overload Tier"],
        horizontal=True,
        key="fairness_dim_radio",
    )

    dim_df = audit_df[audit_df["Audit_Dimension"] == selected_dim].copy()
    dim_df["Subgroup"] = pd.Categorical(
        dim_df["Subgroup"], categories=SUBGROUP_ORDER[selected_dim], ordered=True
    )
    dim_df = dim_df.sort_values("Subgroup")

    f_col1, f_col2 = st.columns(2, gap="large")
    with f_col1:
        fig_f1 = go.Figure()
        if selected_dim == "Age Cohort" and oof_uniform_df is not None:
            fig_f1.add_trace(go.Bar(
                name=f"Uniform ({base_clinical_thresh:.2f}) Recall (%)",
                x=oof_uniform_df["Age_Cohort"].astype(str),
                y=oof_uniform_df["Holdout_Recall_Pct"],
                marker_color="#2563eb",
                text=[f"{v:.1f}%" for v in oof_uniform_df["Holdout_Recall_Pct"]],
                textposition="outside",
            ))
            if policy_mode != POLICY_UNIFORM and oof_active_df is not None:
                fig_f1.add_trace(go.Bar(
                    name=f"{policy_mode} Recall (%)",
                    x=oof_active_df["Age_Cohort"].astype(str),
                    y=oof_active_df["Holdout_Recall_Pct"],
                    marker_color="#10b981",
                    text=[f"{v:.1f}%" for v in oof_active_df["Holdout_Recall_Pct"]],
                    textposition="outside",
                ))
        else:
            fig_f1.add_trace(go.Bar(
                name="Uniform Recall (%)",
                x=dim_df["Subgroup"].astype(str),
                y=dim_df["Recall_Baseline_Pct"],
                marker_color="#2563eb",
                text=[f"{v:.1f}%" for v in dim_df["Recall_Baseline_Pct"]],
                textposition="outside",
            ))
            if selected_dim == "Age Cohort" and policy_mode != POLICY_UNIFORM:
                merged_age = dim_df.merge(
                    age_mit_df, left_on="Subgroup", right_on="Age_Cohort", how="left"
                )
                fig_f1.add_trace(go.Bar(
                    name="Age-Mitigated Recall (%)",
                    x=merged_age["Subgroup"].astype(str),
                    y=merged_age["Mitigated_Recall_Pct"],
                    marker_color="#10b981",
                    text=[f"{v:.1f}%" for v in merged_age["Mitigated_Recall_Pct"]],
                    textposition="outside",
                ))
            else:
                fig_f1.add_trace(go.Bar(
                    name="PR-AUC (x100)",
                    x=dim_df["Subgroup"].astype(str),
                    y=dim_df["PR_AUC"] * 100.0,
                    marker_color="#10b981",
                    text=[f"{v:.2f}" for v in dim_df["PR_AUC"]],
                    textposition="outside",
                ))

        fig_f1.add_hline(y=65.0, line_dash="dash", line_color="#dc2626")
        fig_f1.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color="#dc2626", width=2, dash="dash"),
            name="65% Recall Floor",
        ))
        fig_f1.update_layout(
            title=dict(text=f"Predictive Sensitivity by {selected_dim}", font=dict(size=14), y=0.96),
            barmode="group",
            yaxis=dict(range=[0, 105], title="Percentage / Scaled Score"),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            height=410,
            margin=dict(l=10, r=15, t=48, b=75),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_f1, width="stretch", config=PLOTLY_CFG, key="fairness_pred_chart")

    with f_col2:
        fig_f2 = go.Figure()
        fig_f2.add_trace(go.Bar(
            name="CF Rescue Rate (%)",
            x=dim_df["Subgroup"].astype(str),
            y=dim_df["CF_Rescue_Rate_Pct"],
            marker_color="#7c3aed",
            text=[
                f"{r['CF_Rescue_Rate_Pct']:.1f}% ({int(r['CF_Rescued_Count'])}/{int(r['High_Risk_Flagged'])})"
                for _, r in dim_df.iterrows()
            ],
            textposition="outside",
        ))
        fig_f2.add_hline(y=rescue_rate, line_dash="dash", line_color="#64748b")
        fig_f2.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color="#64748b", width=2, dash="dash"),
            name=f"Cohort Mean ({rescue_rate:.1f}%)",
        ))
        fig_f2.update_layout(
            title=dict(text=f"Prescriptive Machine Rescue Rate by {selected_dim}", font=dict(size=14), y=0.96),
            yaxis=dict(range=[0, 105], title="Rescued Below Cutoff (%)"),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            height=410,
            margin=dict(l=10, r=15, t=48, b=75),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_f2, width="stretch", config=PLOTLY_CFG, key="fairness_cf_chart")

    # Dynamic callout generated directly from loaded fairness dataframes (zero hardcoded percentages)
    if selected_dim == "Age Cohort":
        if oof_uniform_df is not None and oof_active_df is not None:
            u_map = oof_uniform_df.set_index("Age_Cohort")["Holdout_Recall_Pct"].to_dict()
            a_map = oof_active_df.set_index("Age_Cohort")["Holdout_Recall_Pct"].to_dict()
            disp_u = float(oof_uniform_df["Cohort_Recall_Disparity_Pct"].iloc[0])
            disp_a = float(oof_active_df["Cohort_Recall_Disparity_Pct"].iloc[0])
            if policy_mode == POLICY_UNIFORM:
                below_65 = [k for k, v in u_map.items() if float(v) < 65.0]
                st.warning(
                    f"**Uniform ({base_clinical_thresh:.2f}) Policy Active:** Cohort recall disparity is **{disp_u:.2f}%**. "
                    + (
                        f"Quartiles below the 65% safety floor: {', '.join(f'`{k}` ({u_map[k]:.2f}%)' for k in below_65)}."
                        if below_65
                        else "All quartiles currently clear the 65% safety floor."
                    )
                )
            else:
                q_summary = " | ".join(
                    f"`{lbl.split()[0]}`: {u_map[lbl]:.2f}% → **{a_map[lbl]:.2f}%**"
                    for lbl in AGE_QUARTILE_LABELS
                    if lbl in u_map and lbl in a_map
                )
                all_pass = bool(oof_active_df["Meets_65_Floor"].all())
                msg = (
                    f"**{policy_mode} Verified (Leak-Free 5-Fold OOF):** {q_summary}. "
                    f"Age recall disparity shifts from **{disp_u:.2f}%** to **{disp_a:.2f}%**"
                    + (" — all 4 quartiles clear the 65% clinical safety floor." if all_pass else ".")
                )
                if all_pass:
                    st.success(msg)
                else:
                    st.warning(msg)
        else:
            b_map = dim_df.set_index("Subgroup")["Recall_Baseline_Pct"].to_dict()
            m_map = age_mit_df.set_index("Age_Cohort")["Mitigated_Recall_Pct"].to_dict()
            q_summary = " | ".join(
                f"`{lbl.split()[0]}`: {b_map[lbl]:.2f}% → **{m_map[lbl]:.2f}%**"
                for lbl in AGE_QUARTILE_LABELS
                if lbl in b_map and lbl in m_map
            )
            st.success(
                f"**Age-Equity Mitigation Summary:** {q_summary}. "
                f"Age recall disparity shifts from **{age_disp_before:.2f}%** to **{age_disp_after:.2f}%**."
            )

    st.divider()

    # 3. Probability Calibration & 1,000-Iteration Bootstrap 95% Confidence Intervals
    st.markdown("### 📈 Probability Calibration & 1,000-Iteration Bootstrap 95% Confidence Intervals")
    cal_c1, cal_c2 = st.columns([1.05, 1.15], gap="large")

    with cal_c1:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="#64748b", dash="dash", width=1.8),
            name="Perfect Calibration",
        ))
        fig_cal.add_trace(go.Scatter(
            x=rel_df["Mean_Predicted_Prob"],
            y=rel_df["Observed_Crash_Rate"],
            mode="lines+markers",
            line=dict(color="#2563eb", width=2.6),
            marker=dict(size=8),
            name=f"Champion LightGBM (Brier={brier_score:.4f})",
        ))
        fig_cal.update_layout(
            title=dict(text=f"Reliability Curve ({len(X_test):,} Holdout Sessions)", font=dict(size=14)),
            xaxis=dict(title="Mean Predicted Crash Probability", range=[0, 1]),
            yaxis=dict(title="Observed Crash Frequency", range=[0, 1]),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            height=360,
            margin=dict(l=10, r=15, t=42, b=72),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cal, width="stretch", config=PLOTLY_CFG, key="cal_reliability_plotly")

    with cal_c2:
        st.markdown("#### Holdout Performance (95% Stratified Bootstrap CI)")
        clean_ci = ci_df.rename(columns={
            "Point_Estimate": "Estimate",
            "CI_Lower_95": "95% CI Low",
            "CI_Upper_95": "95% CI High",
            "Std_Error": "Std Err",
        })
        st.dataframe(
            clean_ci.style.format({
                "Estimate": "{:.4f}",
                "95% CI Low": "{:.4f}",
                "95% CI High": "{:.4f}",
                "Std Err": "{:.4f}",
            }),
            hide_index=True,
            width="stretch",
            height=218,
        )
        st.caption(
            f"**Calibration Summary:** Brier Score = `{brier_score:.4f}` (vs. `0.1623` uninformative baseline) | "
            f"10-Bin ECE = `{ece_score:.4f}` across 1,000 stratified bootstrap resamples."
        )

    st.divider()

    # 4. Global SHAP Drivers & Bedside Dialysis Lever Leaderboard
    st.markdown("### 🔍 Global Feature Drivers & Bedside Dialysis Lever Effectiveness")
    g_col1, g_col2 = st.columns([1.05, 1.15], gap="large")

    with g_col1:
        top12 = importance_df.head(12).sort_values(by="Mean_Abs_SHAP", ascending=True)
        max_shap = float(top12["Mean_Abs_SHAP"].max())
        fig_g = go.Figure(go.Bar(
            x=top12["Mean_Abs_SHAP"],
            y=top12["Feature"].str.replace("_", " "),
            orientation="h",
            marker_color="#e11d48",
            text=[f"{v:.3f}" for v in top12["Mean_Abs_SHAP"]],
            textposition="outside",
        ))
        fig_g.update_layout(
            title=dict(text="Top 12 Global Predictors (Mean |SHAP|)", font=dict(size=14)),
            xaxis=dict(title="Mean |SHAP Value| (Log-Odds Impact)", range=[0, max_shap * 1.22]),
            height=410,
            margin=dict(l=10, r=35, t=42, b=25),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_g, width="stretch", config=PLOTLY_CFG, key="cohort_global_shap")

    with g_col2:
        st.markdown("#### Bedside Dialysis Lever Leaderboard")
        clean_levers = lever_summary_df.drop(columns=["Lever_Feature"]).rename(columns={
            "Display_Name": "Dialysis Lever",
            "Times_Prescribed": "Count",
            "Usage_Rate_Pct": "Usage",
            "Avg_Risk_Reduction": "Risk Drop",
            "Mean_Setting_Shift": "Avg Shift",
        })
        st.dataframe(
            clean_levers.style.format({
                "Usage": "{:.1f}%",
                "Risk Drop": "-{:.1%}",
                "Avg Shift": "{:+.3f}",
            }),
            hide_index=True,
            width="stretch",
            height=252,
        )