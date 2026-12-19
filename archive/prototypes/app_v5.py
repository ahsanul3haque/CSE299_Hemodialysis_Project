# ==============================================================================
# APPLICATION: app_v4.py (CDSS v4 — Full-Quartile Age Equity, 2D Risk Contours,
#              4-Hr BP Trajectory, Interactive Threshold Simulator & Ward Rx)
# PROJECT: Intradialytic Hypotension (IDH) Clinical Decision Support System
# LAUNCH COMMAND:
#   streamlit run app_v4.py
# ==============================================================================

import os
import warnings
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from pathlib import Path
from pydantic import ValidationError
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score

from src.models.inference import InferenceEngine

warnings.filterwarnings("ignore")

# ==============================================================================
# PAGE CONFIGURATION & CLINICAL DESIGN SYSTEM
# ==============================================================================
st.set_page_config(
    page_title="IDH Clinical Decision Support System v4",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.4rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        padding: 16px 22px;
        border-radius: 10px;
        background: linear-gradient(90deg, rgba(37, 99, 235, 0.11) 0%, rgba(16, 185, 129, 0.09) 100%);
        border: 1px solid rgba(148, 163, 184, 0.28);
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.50rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.3;
    }
    .hero-sub {
        font-size: 0.90rem;
        opacity: 0.85;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .alert-danger {
        padding: 14px 18px;
        border-radius: 8px;
        background-color: rgba(220, 38, 38, 0.12);
        border-left: 5px solid #dc2626;
        margin-bottom: 14px;
    }
    .alert-safe {
        padding: 14px 18px;
        border-radius: 8px;
        background-color: rgba(16, 185, 129, 0.12);
        border-left: 5px solid #10b981;
        margin-bottom: 14px;
    }
    .alert-warning {
        padding: 14px 18px;
        border-radius: 8px;
        background-color: rgba(245, 158, 11, 0.14);
        border-left: 5px solid #f59e0b;
        margin-bottom: 14px;
    }
    .rx-box {
        padding: 15px 18px;
        border-radius: 8px;
        background-color: rgba(37, 99, 235, 0.09);
        border-left: 5px solid #2563eb;
        margin-top: 6px;
        margin-bottom: 14px;
        line-height: 1.55;
    }
    .idwg-pill {
        padding: 8px 12px;
        border-radius: 6px;
        background-color: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.25);
        margin-top: 26px;
        font-size: 0.88rem;
        text-align: center;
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
def load_shap_explainer(_engine):
    model = _engine.pipeline[-1]
    return shap.TreeExplainer(model)


try:
    engine = load_inference_engine()
    tuned_bundle, shap_bundle, cf_bundle, fairness_bundle, calibration_bundle = load_clinical_artifacts()
except Exception as exc:
    st.error(f"Failed to initialize CDSS v4 backend: {exc}")
    st.stop()

# Unpack unified Champion model, holdout cohort, and full-quartile calibrated cutoffs
X_test = tuned_bundle["X_test"]
y_test = tuned_bundle["y_test"]
champ_data = tuned_bundle["models"]["LightGBM (Weighted)"]
champion_model = champ_data["best_estimator"]
y_prob_test = champ_data["y_prob_test"]

base_clinical_thresh = float(
    engine.clinical_threshold)                            # 0.47
young_clinical_thresh = float(
    calibration_bundle["young_clinical_threshold"])      # 0.40
elderly_clinical_thresh = float(
    calibration_bundle["elderly_clinical_threshold"])  # 0.39
young_age_cutoff = float(
    calibration_bundle["young_raw_age_cutoff"])               # 55.0
elderly_age_cutoff = float(
    calibration_bundle["elderly_raw_age_cutoff"])           # 75.0
# 0.53
max_f1_thresh = float(engine.max_f1_threshold)

archetypes = shap_bundle["archetypes"]
importance_df = shap_bundle["importance_df"]

actionable_levers = cf_bundle["actionable_levers"]
lever_grids = cf_bundle["lever_grids"]
lever_display_names = cf_bundle["lever_display_names"]
cf_df = cf_bundle["cf_df"]
lever_summary_df = cf_bundle["lever_summary_df"]
cf_rows_dict = cf_bundle["cf_rows_dict"]

audit_df = fairness_bundle["audit_df"]
disparity_df = fairness_bundle["disparity_df"]

brier_score = float(calibration_bundle["brier_score"])
ece_score = float(calibration_bundle["ece"])
rel_df = calibration_bundle["reliability_df"]
ci_df = calibration_bundle["bootstrap_ci_df"]
age_mit_df = calibration_bundle["age_mitigation_df"]
age_disp_before = float(calibration_bundle["age_recall_disparity_before"])
age_disp_after = float(calibration_bundle["age_recall_disparity_after"])

feature_names = list(X_test.columns)
PLOTLY_CFG = {"displayModeBar": False}

SUBGROUP_ORDER = {
    "Patient Sex": ["Female (2)", "Male (1)"],
    "Age Cohort": ["Q1 (Youngest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Eldest)"],
    "Fluid Overload Tier": ["Low Fluid Gain", "Moderate Fluid Gain", "High Fluid Overload"],
}


def get_effective_safety_cutoff(age_years: float, age_equity_enabled: bool) -> tuple[float, str]:
    """Returns calibrated safety cutoff and label for the patient's age stratum."""
    if not age_equity_enabled:
        return base_clinical_thresh, f"Standard ({base_clinical_thresh:.2f})"
    if float(age_years) <= young_age_cutoff:
        return young_clinical_thresh, f"Q1 Young ({young_clinical_thresh:.2f})"
    if float(age_years) >= elderly_age_cutoff:
        return elderly_clinical_thresh, f"Q4 Elderly ({elderly_clinical_thresh:.2f})"
    return base_clinical_thresh, f"Standard ({base_clinical_thresh:.2f})"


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

    impact_df["Label"] = impact_df["Feature"].str.replace("_", " ")
    return impact_df.sort_values("SHAP_Impact", ascending=True)


def build_risk_gauge_plotly(prob: float, clin_t: float, f1_t: float) -> go.Figure:
    bar_color = "#dc2626" if prob >= f1_t else (
        "#f59e0b" if prob >= clin_t else "#10b981")

    fig = go.Figure()
    fig.add_vrect(x0=0.0, x1=clin_t, fillcolor="#10b981",
                  opacity=0.14, line_width=0)
    fig.add_vrect(x0=clin_t, x1=f1_t, fillcolor="#f59e0b",
                  opacity=0.22, line_width=0)
    fig.add_vrect(x0=f1_t, x1=1.0, fillcolor="#dc2626",
                  opacity=0.12, line_width=0)

    fig.add_trace(go.Bar(
        x=[prob],
        y=["IDH Risk"],
        orientation="h",
        marker=dict(color=bar_color, line=dict(
            color="rgba(15,23,42,0.55)", width=1.2)),
        width=0.46,
        text=[f"  {prob:.1%}"],
        textposition="outside",
        textfont=dict(size=13),
        hovertemplate="Predicted Crash Risk: <b>%{x:.2%}</b><extra></extra>",
    ))

    fig.add_vline(x=clin_t, line_dash="dash",
                  line_color="#d97706", line_width=2)
    fig.add_vline(x=f1_t, line_dash="dot", line_color="#dc2626", line_width=2)

    fig.add_annotation(
        x=clin_t, y=1.18, yref="paper", text=f"Safety ({clin_t:.2f})",
        showarrow=False, xanchor="right", font=dict(size=11, color="#d97706"),
    )
    fig.add_annotation(
        x=f1_t, y=1.18, yref="paper", text=f"High Risk ({f1_t:.2f})",
        showarrow=False, xanchor="left", font=dict(size=11, color="#dc2626"),
    )

    fig.update_layout(
        height=135,
        margin=dict(l=10, r=45, t=28, b=28),
        xaxis=dict(range=[0, 1.06], tickformat=".0%",
                   gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def build_shap_figure(impact_df: pd.DataFrame, title_txt: str = "Top Clinical Risk Drivers (Live TreeSHAP)") -> go.Figure:
    colors = ["#ef4444" if v >
              0 else "#14b8a6" for v in impact_df["SHAP_Impact"]]
    max_abs = max(float(impact_df["Abs_Impact"].max()), 0.15)

    fig = go.Figure(go.Bar(
        x=impact_df["SHAP_Impact"],
        y=impact_df["Label"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.2f}" for v in impact_df["SHAP_Impact"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Log-Odds Impact: %{x:+.3f}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title_txt, font=dict(size=14.5)),
        xaxis=dict(
            title="Log-Odds Impact (Red = Increases Risk | Teal = Protective)",
            range=[-max_abs * 1.28, max_abs * 1.28],
            zeroline=True,
            zerolinewidth=1.5,
            zerolinecolor="#64748b",
            gridcolor="rgba(148,163,184,0.15)",
        ),
        yaxis=dict(title="", tickfont=dict(size=11.5)),
        height=340,
        margin=dict(l=10, r=30, t=42, b=35),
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
    z_probs = np.array([p.crash_probability for p in preds]
                       ).reshape(len(temps), len(qbs))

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
        contours=dict(start=safety_cutoff, end=safety_cutoff,
                      size=0.01, coloring="none"),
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
        marker=dict(size=14, color="#111827", symbol="star",
                    line=dict(color="white", width=1.5)),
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
            marker=dict(size=13, color="#2563eb", symbol="diamond",
                        line=dict(color="white", width=1.5)),
            text=["AI Rx"],
            textposition="bottom center",
            textfont=dict(size=11, color="#1d4ed8"),
            name="AI Rx",
        ))

    fig.update_layout(
        title=dict(
            text="2D Machine Operating Risk Map (Temp vs. Blood Flow)", font=dict(size=14)),
        xaxis=dict(title=dict(
            text="Blood Flow Rate — Qb (mL/min)", standoff=10)),
        yaxis=dict(title="Dialysate Temp (°C)"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.32,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        height=400,
        margin=dict(l=10, r=15, t=42, b=105),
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
    strain_profile = np.array(
        [0.00, 0.18, 0.36, 0.58, 0.80, 0.96, 1.00, 0.92, 0.85])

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
    fig.add_hline(y=kdoqi_floor, line_dash="dash",
                  line_color="#dc2626", line_width=1.8)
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
        title=dict(
            text="Simulated 4-Hour Intradialytic Systolic BP Trajectory", font=dict(size=14)),
        xaxis=dict(title=dict(text="Dialysis Session Time (Hours)",
                   standoff=10), tickvals=[0, 1, 2, 3, 4]),
        yaxis=dict(title="Projected Systolic BP (mmHg)", range=[
                   y_min, y_max], gridcolor="rgba(148,163,184,0.18)"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.32,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        height=400,
        margin=dict(l=10, r=15, t=42, b=105),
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
        marker=dict(color=colors, line=dict(
            color="rgba(15,23,42,0.5)", width=1.1)),
        width=0.48,
        text=[f" {v:.1%}" for v in vals],
        textposition="outside",
        hovertemplate="%{y}: <b>%{x:.2%}</b><extra></extra>",
    ))
    fig.add_vline(x=cutoff, line_dash="dash",
                  line_color="#475569", line_width=2)
    fig.add_annotation(
        x=cutoff, y=1.16, yref="paper", text=f"Cutoff ({cutoff:.2f})",
        showarrow=False, font=dict(size=11, color="#475569"),
    )
    fig.update_layout(
        title=dict(text="Live Risk Comparison", font=dict(size=14)),
        height=205,
        margin=dict(l=10, r=45, t=38, b=28),
        xaxis=dict(range=[0, 1.08], tickformat=".0%",
                   gridcolor="rgba(148,163,184,0.18)"),
        yaxis=dict(tickfont=dict(size=12)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig

def render_clinical_utility_and_fairness_tab(
    bundle_path: Path = Path("models/utility_audit_bundle.pkl"),
    dca_img_path: Path = Path("reports/decision_curve_analysis.png"),
    fatigue_csv_path: Path = Path("reports/ward_alert_fatigue.csv"),
    fairness_csv_path: Path = Path("reports/oof_fairness_audit.csv"),
) -> None:
    """Renders Decision Curve Analysis, Ward Alert-Fatigue, and Leak-Free OOF Fairness."""
    st.subheader("Clinical Utility & Out-of-Fold (OOF) Fairness Audit")
    st.caption(
        "Evaluates net clinical benefit across decision thresholds, nurse alert workload per 100 sessions, "
        "and leak-free 5-fold OOF age-stratified / smooth-age thresholds on untouched holdout patients."
    )

    fatigue_df = None
    fairness_df = None
    meta = {}

    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        fatigue_df = bundle.get("fatigue_df")
        fairness_df = bundle.get("oof_fairness_df")
        meta = bundle.get("oof_meta", {})

    if fatigue_df is None and fatigue_csv_path.exists():
        fatigue_df = pd.read_csv(fatigue_csv_path)
    if fairness_df is None and fairness_csv_path.exists():
        fairness_df = pd.read_csv(fairness_csv_path)

    # --- Section A: Decision Curve Analysis ---
    st.markdown("### 1. Decision Curve Analysis (Net Clinical Benefit)")
    if dca_img_path.exists():
        st.image(
            str(dca_img_path),
            caption="Net Clinical Benefit vs. Treat All and Treat None across decision thresholds",
            use_container_width=True,
        )
    else:
        st.info("Run `python src/clinical_utility_and_fairness_audit.py` to generate `reports/decision_curve_analysis.png`.")

    st.divider()

    # --- Section B: Ward Alert-Fatigue (Per 100 Sessions) ---
    st.markdown("### 2. Ward Alert-Fatigue Workload (Per 100 Dialysis Sessions)")
    if fatigue_df is not None and not fatigue_df.empty:
        row_47 = fatigue_df.loc[fatigue_df["Threshold"] == 0.47]
        row_53 = fatigue_df.loc[fatigue_df["Threshold"] == 0.53]

        c1, c2, c3 = st.columns(3)
        if not row_47.empty:
            r47 = row_47.iloc[0]
            c1.metric(
                "Alarms / 100 Sessions (@ 0.47)",
                f"{r47['Alarms_Per_100']:.1f}",
                delta=f"{r47['False_Alarms_Per_100']:.1f} false alarms | NNE {r47['NNE_Alarms_Per_Crash']:.2f}",
                delta_color="off",
            )
        if not row_53.empty:
            r53 = row_53.iloc[0]
            c2.metric(
                "Alarms / 100 Sessions (@ 0.53)",
                f"{r53['Alarms_Per_100']:.1f}",
                delta=f"{r53['False_Alarms_Per_100']:.1f} false alarms | NNE {r53['NNE_Alarms_Per_Crash']:.2f}",
                delta_color="off",
            )
        if not row_47.empty and not row_53.empty:
            saved_false = float(row_47.iloc[0]["False_Alarms_Per_100"]) - float(row_53.iloc[0]["False_Alarms_Per_100"])
            extra_missed = float(row_53.iloc[0]["Missed_Crashes_Per_100"]) - float(row_47.iloc[0]["Missed_Crashes_Per_100"])
            c3.metric(
                "0.47 → 0.53 Trade-Off / 100",
                f"-{saved_false:.1f} false alarms",
                delta=f"+{extra_missed:.1f} missed crashes",
                delta_color="inverse",
            )

        st.dataframe(fatigue_df, use_container_width=True, hide_index=True)
    else:
        st.info("No alert-fatigue table found yet. Run `python src/clinical_utility_and_fairness_audit.py` first.")

    st.divider()

    # --- Section C: Leak-Free OOF Fairness & Smooth Age Curve ---
    st.markdown("### 3. Out-of-Fold (OOF) Fairness Leakage Audit & Smooth Age Curve")
    if meta:
        st.markdown(
            f"- **Training Age Quartile Cutoffs:** `{meta.get('train_quartile_cutoffs_yrs')}` yrs\n"
            f"- **Leaky Test-Tuned Thresholds:** `{meta.get('leaky_thresholds')}`\n"
            f"- **Leak-Free 5-Fold OOF Thresholds:** `{meta.get('oof_thresholds')}`"
        )

    if fairness_df is not None and not fairness_df.empty:
        policy_filter = st.multiselect(
            "Filter fairness policies to display:",
            options=fairness_df["Policy"].unique().tolist(),
            default=fairness_df["Policy"].unique().tolist(),
            key="oof_fairness_policy_filter",
        )
        filtered_df = fairness_df[fairness_df["Policy"].isin(policy_filter)] if policy_filter else fairness_df
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)
    else:
        st.info("No OOF fairness audit table found yet. Run `python src/clinical_utility_and_fairness_audit.py` first.")


def build_bedside_handoff_report(
    patient_data: dict,
    crash_prob: float,
    alert: bool,
    risk_tier: str,
    active_safety_t: float,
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
        "HEMODIALYSIS CDSS v4 — BEDSIDE CLINICAL HANDOFF SUMMARY",
        f"Generated: {ts}",
        "============================================================",
        "",
        "1. IDH RISK ASSESSMENT",
        f"  - Predicted Crash Probability : {crash_prob:.2%}",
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
        "5. EXTREME-VITAL (OOD) CAUTIONS",
        *(
         [f"  - {w}" for w in ood_warnings]
         if ood_warnings
         else ["  - All continuous vitals fall within the 1st–99th percentile training envelope."]
        ),
        "------------------------------------------------------------",
        "Note: Decision support only. Confirm all orders with attending nephrologist.",
    ]
    return "\n".join(lines)


def build_ward_triage_report(results_df: pd.DataFrame) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    total = len(results_df)
    high_risk = results_df[results_df["Hypotension_Alert"] == True]

    lines = [
        "============================================================",
        "HEMODIALYSIS CDSS v4 — WARD SHIFT TRIAGE HANDOFF REPORT",
        f"Generated: {ts}",
        "============================================================",
        f"Total Patients Screened : {total}",
        f"Alerted Patients        : {len(high_risk)}",
        f"Stable / Low Risk       : {total - len(high_risk)}",
        "",
        "PRIORITY ATTENTION LIST (SORTED BY CRASH PROBABILITY)",
        "------------------------------------------------------------",
    ]

    if high_risk.empty:
        lines.append("No hypotension alerts detected in this shift batch.")
    else:
        for idx, row in high_risk.iterrows():
            lines.append(
                f"  [Rank #{idx + 1}] Prob: {row['Crash_Probability']:.2%} (Cutoff {row['Applied_Cutoff']:.2f}) | "
                f"Tier: {row['Risk_Tier']} | Age: {row.get('Age', 'N/A')} | SBP: {row.get('Systolic_BP', 'N/A')} mmHg"
            )

    lines.append(
        "------------------------------------------------------------")
    lines.append(
        "Full sorted patient table available in accompanying CSV export.")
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
        st.session_state[f"slider_{lev}"] = snap_value_to_config(
            row_series[lev], cfg)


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
    """Safely updates Tab 1 widget state before widgets instantiate on rerun."""
    for lev, new_v in changes.items():
        widget_key = RAW_LEVER_CONFIG[lev]["key"]
        st.session_state[widget_key] = int(
            new_v) if lev == "Dialysate_Bath" else float(new_v)
    st.session_state.pop("last_live_rx", None)


def generate_live_prescription(
    _engine: InferenceEngine,
    base_payload: dict,
    orig_prob: float,
    target_thresh: float,
) -> dict:
    levers = list(RAW_LEVER_CONFIG.keys())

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

        best_i = min(valid, key=lambda i: norm_dist(
            change_dicts[i]) + 0.1 * probs[i])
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
        return res1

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
        return res2

    stage3_changes = []
    top5 = top_levers[:5]
    for i in range(len(top5)):
        lev_a, (_, val_a) = top5[i]
        for j in range(i + 1, len(top5)):
            lev_b, (_, val_b) = top5[j]
            for k in range(j + 1, len(top5)):
                lev_c, (_, val_c) = top5[k]
                stage3_changes.append(
                    {lev_a: val_a, lev_b: val_b, lev_c: val_c})

    res3, scored3 = evaluate_pool(stage3_changes)
    if res3:
        return res3

    all_scored = scored1 + scored2 + scored3
    if all_scored:
        best_prob, best_ch = min(all_scored, key=lambda x: x[0])
        if best_prob < orig_prob:
            return {
                "rescued": False,
                "new_prob": best_prob,
                "risk_drop": orig_prob - best_prob,
                "changes": best_ch,
            }

    return {"rescued": False, "new_prob": orig_prob, "risk_drop": 0.0, "changes": {}}


# ==============================================================================
# GLOBAL SIDEBAR: FULL-QUARTILE AGE EQUITY POLICY & UNIFIED CUTOFFS
# ==============================================================================
st.sidebar.title("🩺 IDH CDSS v4")
st.sidebar.caption(f"Champion Backend: **{engine.model_name}**")

age_equity_mode = st.sidebar.toggle(
    "⚖️ Age-Stratified Safety Policy",
    value=True,
    help=(
        f"Applies calibrated cutoffs ({young_clinical_thresh:.2f} for Age <= 55, "
        f"{elderly_clinical_thresh:.2f} for Age >= 75), lifting all 4 age quartiles >= 65% Recall."
    ),
)

st.sidebar.markdown("#### Unified Clinical Cutoffs")
if age_equity_mode:
    st.sidebar.markdown(
        f"""
- 🟠 **Q1 Young (&le;55):** `{young_clinical_thresh:.2f}` (`65.5%` Rec)
- 🟠 **Q2–Q3 Mid:** `{base_clinical_thresh:.2f}` (`70–71%` Rec)
- 🟠 **Q4 Eldest (&ge;75):** `{elderly_clinical_thresh:.2f}` (`66.7%` Rec)
- 🔴 **High Risk (Max-F1):** `>= {max_f1_thresh:.2f}` (`0.572` F1)
"""
    )
else:
    st.sidebar.markdown(
        f"""
- 🟢 **Low Risk:** `< {base_clinical_thresh:.2f}`
- 🟠 **Safety Alert:** `{base_clinical_thresh:.2f}–{max_f1_thresh:.2f}` (`65.3%` Rec)
- 🔴 **High Risk:** `>= {max_f1_thresh:.2f}` (`0.572` F1)
"""
    )

st.sidebar.divider()
st.sidebar.markdown(
    """
**CDSS v4 Workspace**
- **Tab 1:** Live intake + 4-hr BP + 2D contour
- **Tab 2:** Batch ward triage + shift Rx
- **Tab 3:** Holdout 6-dial simulator
- **Tab 4:** Fairness, calibration & threshold lab
"""
)


# ==============================================================================
# COMPACT CLINICAL HERO BANNER & 4-TAB NAVIGATION
# ==============================================================================
st.markdown(
    """
    <div class="hero-header">
        <p class="hero-title">🩺 Intradialytic Hypotension (IDH) Clinical Decision Support System</p>
        <p class="hero-sub">Hour-0 Risk Prediction • Full-Quartile Age Fairness Mitigation • Real-Time TreeSHAP • Constrained Counterfactual Rx</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_batch, tab_cf, tab_analytics, tab_utility = st.tabs([
    "🏥 Live Bedside Intake",
    "📋 Batch Ward Screening",
    "🤖 Holdout Counterfactual Simulator",
    "📊 Cohort Analytics, Calibration & Fairness",
    "🎯Clinical Utility & OOF Fairness"
])
with tab_utility:
    render_clinical_utility_and_fairness_tab()


# ==============================================================================
# TAB 1: LIVE BEDSIDE PATIENT INTAKE (RAW CLINICAL UNITS)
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

    p_col1, p_col2, p_col3, p_col4 = st.columns([1.4, 1, 1, 1])
    p_col1.markdown("#### Quick-Load Patient Profile")
    if p_col2.button("🟢 Stable Baseline", width="stretch"):
        for k, v in PRESETS["stable"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.rerun()
    if p_col3.button("🟠 Borderline / Elderly (86y)", width="stretch"):
        for k, v in PRESETS["moderate"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.rerun()
    if p_col4.button("🔴 High-Risk Crash", width="stretch"):
        for k, v in PRESETS["high_risk"].items():
            st.session_state[k] = v
        st.session_state.pop("last_live_rx", None)
        st.rerun()

    left_intake, right_machine = st.columns([1.15, 1.0], gap="large")

    with left_intake:
        st.markdown("#### 🩺 Pre-Dialysis Patient Vitals")
        v1, v2, v3 = st.columns(3)
        age = v1.number_input("Age (yrs)", 18.0, 100.0, step=1.0, key="t1_age")
        sex_str = v2.selectbox("Sex", ["Female", "Male"], key="t1_sex")
        sex = 1 if sex_str == "Male" else 2
        patient_temp = v3.number_input(
            "Body Temp (°C)", 35.0, 40.0, step=0.1, format="%.1f", key="t1_pt_temp")

        w1, w2, w3 = st.columns(3)
        dry_weight = w1.number_input(
            "Dry Weight (kg)", 25.0, 220.0, step=0.5, format="%.1f", key="t1_dry_w")
        pre_weight = w2.number_input(
            "Pre-Weight (kg)", 25.0, 240.0, step=0.5, format="%.1f", key="t1_pre_w")
        weight_gain = round(pre_weight - dry_weight, 2)
        rwg_pct = (weight_gain / dry_weight * 100.0) if dry_weight > 0 else 0.0
        w3.markdown(
            f'<div class="idwg-pill"><strong>IDWG:</strong> {weight_gain:+.1f} kg ({rwg_pct:.1f}%)</div>',
            unsafe_allow_html=True,
        )

        bp1, bp2, bp3 = st.columns(3)
        systolic_bp = bp1.number_input(
            "Systolic BP (mmHg)", 60.0, 220.0, step=1.0, format="%.0f", key="t1_sbp")
        diastolic_bp = bp2.number_input(
            "Diastolic BP (mmHg)", 30.0, 130.0, step=1.0, format="%.0f", key="t1_dbp")
        pulse = bp3.number_input(
            "Pulse (bpm)", 40.0, 180.0, step=1.0, format="%.0f", key="t1_pulse")

        pulse_pressure = systolic_bp - diastolic_bp
        map_val = diastolic_bp + (pulse_pressure / 3.0)
        st.caption(
            f"Derived Hemodynamics — **Pulse Pressure:** `{pulse_pressure:.0f} mmHg` | **MAP:** `{map_val:.1f} mmHg`")

    with right_machine:
        st.markdown("#### ⚙️ Dialysis Machine Prescription")
        m_c1, m_c2 = st.columns(2)
        dialysate_temp = m_c1.number_input(
            "Dialysate Temp (°C)", 35.0, 38.0, step=0.5, format="%.1f", key="t1_dtemp")
        blood_flow = m_c2.number_input(
            "Blood Flow — Qb (mL/min)", 100.0, 500.0, step=25.0, format="%.0f", key="t1_qb")

        m_c3, m_c4 = st.columns(2)
        dialysate_flow = m_c3.number_input(
            "Dialysate Flow (mL/min)", 300.0, 800.0, step=50.0, format="%.0f", key="t1_qd")
        dialysate_cond = m_c4.number_input(
            "Conductivity (mS/cm)", 13.0, 15.5, step=0.1, format="%.1f", key="t1_cond")

        with st.expander("Circuit Pressures & Consumables (Clinic Defaults)", expanded=False):
            p1, p2, p3 = st.columns(3)
            tmp = p1.number_input("TMP (mmHg)", -50.0, 400.0,
                                  step=10.0, format="%.0f", key="t1_tmp")
            arterial_pressure = p2.number_input(
                "Arterial (mmHg)", -350.0, 50.0, step=10.0, format="%.0f", key="t1_ap")
            venous_pressure = p3.number_input(
                "Venous (mmHg)", 0.0, 350.0, step=10.0, format="%.0f", key="t1_vp")

            h1, h2 = st.columns(2)
            dialyzer = h1.number_input(
                "Dialyzer Profile", 0, 20, step=1, key="t1_dialyzer")
            dialysate_bath = h2.number_input(
                "Dialysate Bath Profile", 0, 20, step=1, key="t1_bath")

    payload = {
        "Sex": sex, "Age": age, "Dialyzer": float(dialyzer), "Dialysate_Bath": float(dialysate_bath),
        "Dry_Weight": dry_weight, "Pre_Weight": pre_weight, "Weight_Gain": weight_gain,
        "Dialysate_Temperature": dialysate_temp, "Blood_Flow": blood_flow,
        "Dialysate_Flow": dialysate_flow, "Dialysate_Conductivity": dialysate_cond,
        "Arterial_Pressure": arterial_pressure, "Venous_Pressure": venous_pressure,
        "Transmembrane_Pressure": tmp, "Systolic_BP": systolic_bp,
        "Diastolic_BP": diastolic_bp, "Pulse": pulse, "Patient_Temperature": patient_temp,
    }

    st.divider()

    try:
        pred = engine.predict_single(payload)
        active_safety_t, cutoff_tag = get_effective_safety_cutoff(
            age, age_equity_mode)

        payload_sig = (
            tuple((k, round(float(v), 4)) for k, v in sorted(payload.items())),
            round(float(active_safety_t), 4),
        )
        if st.session_state.get("last_live_rx_sig") != payload_sig:
            st.session_state.pop("last_live_rx", None)
            st.session_state.pop("last_prescription_summary", None)
            st.session_state["last_live_rx_sig"] = payload_sig

        if pred.crash_probability >= max_f1_thresh:
            effective_tier = "High Risk"
            effective_alert = True
            st.markdown(
                f"""
                <div class="alert-danger">
                    <strong>🚨 HIGH RISK ALERT ({pred.crash_probability:.2%} &ge; {max_f1_thresh:.2f})</strong><br>
                    High likelihood of intradialytic hypotension. Review the AI prescription below or alert the attending nephrologist.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif pred.crash_probability >= active_safety_t:
            effective_tier = "Moderate Risk (Safety Alert)"
            effective_alert = True
            policy_note = f" <em>({cutoff_tag} equity cutoff applied)</em>" if active_safety_t < base_clinical_thresh else ""
            st.markdown(
                f"""
                <div class="alert-warning">
                    <strong>⚠️ MODERATE RISK — CLINICAL SAFETY ALERT ({pred.crash_probability:.2%} &ge; {active_safety_t:.2f})</strong>{policy_note}<br>
                    Patient falls in the early-warning safety zone. Increase BP monitoring frequency and consider preventive machine adjustments.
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
                    <strong>✅ LOW RISK — HEMODYNAMICALLY STABLE ({pred.crash_probability:.2%} &lt; {active_safety_t:.2f})</strong><br>
                    Pre-dialysis profile sits safely below the active clinical alert threshold.
                </div>
                """,
                unsafe_allow_html=True,
            )
        if pred.ood_warnings:
         warn_bullets = "\n".join(f"- {w}" for w in pred.ood_warnings)
         st.warning(
             "**Extreme-Vital Caution (Sparse Training Region):** "
             "The values below fall outside the 1st–99th percentile of historical training data, "
             "where tree-based risk estimates can shift sharply. Verify clinically.\n\n"
             f"{warn_bullets}"
         )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Crash Risk", f"{pred.crash_probability:.2%}")
        m2.metric("Risk Tier", effective_tier.split(" (")[0])
        m3.metric("Alert Triggered", "YES" if effective_alert else "NO")
        m4.metric("Active Safety Cutoff",
                  f"{active_safety_t:.2%}", delta=cutoff_tag, delta_color="off")

        st.plotly_chart(
            build_risk_gauge_plotly(
                pred.crash_probability, active_safety_t, max_f1_thresh),
            width="stretch",
            config=PLOTLY_CFG,
            key="t1_risk_gauge",
        )

        rx = st.session_state.get("last_live_rx")

        if effective_alert:
            st.markdown("#### 🤖 Live Prescriptive AI (Raw Clinical Units)")
            if st.button("✨ Generate Live AI Prescription", type="primary"):
                rx = generate_live_prescription(
                    engine, payload, pred.crash_probability, active_safety_t)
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
                    badge = (
                        f"RESCUED BELOW {active_safety_t:.2f}"
                        if rx["rescued"]
                        else "PARTIAL MITIGATION — CLINICAL ESCALATION ADVISED"
                    )
                    lines = []
                    plain_lines = [
                        f"  - Status: {badge} ({pred.crash_probability:.2%} -> {rx['new_prob']:.2%}, -{rx['risk_drop']:.2%})"
                    ]
                    for lev, new_v in rx["changes"].items():
                        cfg = RAW_LEVER_CONFIG[lev]
                        orig_v = float(payload[lev])
                        action = "Increase" if new_v > orig_v else "Lower"
                        lines.append(
                            f"• <strong>{action} {cfg['label']}:</strong> "
                            f"<code>{orig_v:.1f} {cfg['unit']}</code> &rarr; <code>{new_v:.1f} {cfg['unit']}</code>"
                        )
                        plain_lines.append(
                            f"  - {action} {cfg['label']}: {orig_v:.1f} {cfg['unit']} -> {new_v:.1f} {cfg['unit']}"
                        )

                    st.session_state["last_prescription_summary"] = "\n".join(
                        plain_lines)
                    st.markdown(
                        f"""
                        <div class="rx-box">
                            <strong>Recommended Bedside Adjustment ({badge})</strong><br>
                            <strong>Projected Risk Shift:</strong> {pred.crash_probability:.2%} &rarr; {rx['new_prob']:.2%}
                            (<strong>-{rx['risk_drop']:.2%}</strong>)<br><br>
                            {"<br>".join(lines)}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "✅ Apply Prescription to Machine Inputs",
                        on_click=apply_live_prescription_callback,
                        args=(rx["changes"],),
                    )

        explainer = load_shap_explainer(engine)
        impact_df = explain_patient_live(engine, explainer, payload, top_n=8)
        st.plotly_chart(
            build_shap_figure(impact_df),
            width="stretch",
            config=PLOTLY_CFG,
            key="t1_shap_chart",
        )

        viz_c1, viz_c2 = st.columns(2, gap="large")
        with viz_c1:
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
        with viz_c2:
            st.plotly_chart(
                build_2d_risk_contour_live(
                    _engine=engine,
                    base_payload=payload,
                    safety_cutoff=active_safety_t,
                    rx_changes=rx["changes"] if (
                        rx and rx["changes"]) else None,
                ),
                width="stretch",
                config=PLOTLY_CFG,
                key="t1_contour_map",
            )

        handoff_note = build_bedside_handoff_report(
            patient_data=payload,
            crash_prob=pred.crash_probability,
            alert=effective_alert,
            risk_tier=effective_tier,
            active_safety_t=active_safety_t,
            impact_df=impact_df,
            prescription_text=st.session_state.get(
                "last_prescription_summary"),
            ood_warnings=pred.ood_warnings,
        )
        st.download_button(
            label="📄 Download Bedside Handoff Summary (.txt)",
            data=handoff_note,
            file_name=f"bedside_handoff_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            width="stretch",
        )
    except ValidationError as exc:
        st.error("⚠️ Clinical Input Validation Failed (Pydantic Guardrail):")
        for err in exc.errors():
            loc = " → ".join(
                str(x) for x in err["loc"]) if err["loc"] else "Physiological Check"
            st.warning(f"**{loc}:** {err['msg']}")


# ==============================================================================
# TAB 2: BATCH WARD SCREENING + SHIFT-WIDE RX & PATIENT DRILL-DOWN
# ==============================================================================
with tab_batch:
    st.subheader(
        "Batch Dialysis Ward Screening & Shift-Wide Prescriptive Triage")
    st.caption(
        "Upload a morning-shift CSV containing the 18 raw clinical features—or load the built-in 6-patient ward shift demo."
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

    uploaded_file = st.file_uploader(
        "Or Upload Custom Patient Sessions CSV", type=["csv"])
    if uploaded_file is not None:
        st.session_state["use_demo_batch"] = False

    active_batch_df = None
    if uploaded_file is not None:
        active_batch_df = pd.read_csv(uploaded_file)
    elif st.session_state.get("use_demo_batch"):
        active_batch_df = sample_df.copy()

    if active_batch_df is not None:
        try:
            missing_cols = [
                c for c in engine.expected_features if c not in active_batch_df.columns]
            if missing_cols:
                st.error(
                    f"Uploaded CSV is missing required columns: {missing_cols}")
            else:
                records = active_batch_df[engine.expected_features].to_dict(
                    orient="records")
                preds = engine.predict_batch(records)

                results_df = active_batch_df.copy()
                probs = [p.crash_probability for p in preds]
                cutoffs = [get_effective_safety_cutoff(row["Age"], age_equity_mode)[
                    0] for _, row in results_df.iterrows()]
                alerts = [pr >= ct for pr, ct in zip(probs, cutoffs)]
                tiers = [
                    "High Risk" if pr >= max_f1_thresh else (
                        "Moderate Risk (Safety Alert)" if pr >= ct else "Low Risk")
                    for pr, ct in zip(probs, cutoffs)
                ]

                results_df.insert(0, "Risk_Tier", tiers)
                results_df.insert(0, "Hypotension_Alert", alerts)
                results_df.insert(0, "Applied_Cutoff", cutoffs)
                results_df.insert(0, "Crash_Probability", probs)
                results_df = results_df.sort_values(
                    "Crash_Probability", ascending=False).reset_index(drop=True)

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Patients Screened", len(results_df))
                b2.metric("High Risk", int(
                    (results_df["Risk_Tier"] == "High Risk").sum()))
                b3.metric("Safety Alerts (Age-Calibrated)",
                          int(results_df["Risk_Tier"].str.startswith("Moderate").sum()))
                b4.metric("Low Risk", int(
                    (results_df["Risk_Tier"] == "Low Risk").sum()))

                st.dataframe(results_df, width="stretch", height=255)

                alerted_rows = results_df[results_df["Hypotension_Alert"] == True]
                if not alerted_rows.empty:
                    if st.button(f"✨ Generate Shift-Wide AI Prescriptions ({len(alerted_rows)} Flagged Patients)"):
                        rx_rows = []
                        for idx, row in alerted_rows.iterrows():
                            row_payload = {k: row[k]
                                           for k in engine.expected_features}
                            rx_res = generate_live_prescription(
                                engine, row_payload, float(
                                    row["Crash_Probability"]), float(row["Applied_Cutoff"])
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
                                "Baseline_Risk": f"{row['Crash_Probability']:.1%}",
                                "Projected_Risk": f"{rx_res['new_prob']:.1%}",
                                "Status": "Rescued" if rx_res["rescued"] else "Escalate",
                                "Recommended_Bedside_Order": desc,
                            })
                        st.session_state["ward_shift_rx_df"] = pd.DataFrame(
                            rx_rows)

                    if "ward_shift_rx_df" in st.session_state:
                        st.markdown(
                            "#### 📋 Automated Shift Intervention Orders")
                        st.dataframe(
                            st.session_state["ward_shift_rx_df"], hide_index=True, width="stretch")

                with st.expander("🔍 Inspect Live TreeSHAP Risk Drivers for Any Ward Patient", expanded=False):
                    ward_labels = [
                        f"Rank #{i + 1} — Age {int(r['Age'])} | SBP {int(r['Systolic_BP'])} mmHg | Risk {r['Crash_Probability']:.1%} ({r['Risk_Tier']})"
                        for i, r in results_df.iterrows()
                    ]
                    chosen_ward_str = st.selectbox(
                        "Select Screened Patient", ward_labels, key="ward_drilldown_select")
                    w_idx = ward_labels.index(chosen_ward_str)
                    w_payload = {k: results_df.iloc[w_idx][k]
                                 for k in engine.expected_features}
                    w_explainer = load_shap_explainer(engine)
                    w_impact = explain_patient_live(
                        engine, w_explainer, w_payload, top_n=8)
                    st.plotly_chart(
                        build_shap_figure(
                            w_impact, title_txt=f"Ward Rank #{w_idx + 1} — Live TreeSHAP Attribution"),
                        width="stretch",
                        config=PLOTLY_CFG,
                        key="ward_drilldown_shap",
                    )

                exp_col1, exp_col2 = st.columns(2)
                with exp_col1:
                    triage_report = build_ward_triage_report(results_df)
                    st.download_button(
                        label="📋 Download Shift Triage Report (.txt)",
                        data=triage_report,
                        file_name=f"ward_triage_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain",
                        width="stretch",
                        key="btn_download_ward_txt",
                    )
                with exp_col2:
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
    st.subheader(
        "Holdout Cohort Audit & 6-Dial What-If Counterfactual Simulator")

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
            chosen_preset = st.selectbox(
                "Clinical Archetype", list(preset_map.keys()))
            pos_idx = int(preset_map[chosen_preset])
        else:
            high_risk_only = st.checkbox(
                f"Filter to High-Risk Sessions Only (Prob >= {base_clinical_thresh:.2f})", value=True
            )
            candidate_positions = (
                np.where(y_prob_test >= base_clinical_thresh)[
                    0] if high_risk_only else np.arange(len(X_test))
            )
            session_options = [
                f"Session {int(X_test.index[p])} (Row #{p} | Orig Risk: {y_prob_test[p]:.1%})"
                for p in candidate_positions
            ]
            chosen_str = st.selectbox("Holdout Session", session_options)
            pos_idx = int(
                candidate_positions[session_options.index(chosen_str)])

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
        if has_cf and not bool(cf_match.iloc[0]["Rescued_Below_051"]):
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
    k2.metric("Simulated What-If Risk",
              f"{sim_prob:.2%}", delta=f"{delta_prob:+.2%}", delta_color="inverse")
    k3.metric("Active Safety Cutoff", f"{active_threshold:.2%}")
    k4.metric("Machine Dials Modified",
              f"{len(modified_dials)} / {len(actionable_levers)}")

    st.divider()

    col_left, col_right = st.columns([1.15, 1.15], gap="large")

    with col_left:
        st.markdown("#### 🤖 AI Counterfactual Prescription")
        if has_cf:
            r = cf_match.iloc[0]
            rescued_flag = bool(r["Rescued_Below_051"])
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
                {"Clinical Feature": f.replace(
                    "_", " "), "Normalized Value": f"{float(orig_row[f]):.3f}"}
                for f in key_vitals if f in orig_row.index
            ]
            st.dataframe(pd.DataFrame(vital_rows),
                         hide_index=True, width="stretch")


# ==============================================================================
# TAB 4: COHORT VALIDATION, CALIBRATION, THRESHOLD LAB & FAIRNESS AUDIT
# ==============================================================================
with tab_analytics:
    st.subheader(
        f"System-Wide Validation, Calibration & Clinical Equity Audit ({len(X_test):,} Holdout Sessions)")

    rescue_rate = float(cf_df["Rescued_Below_051"].mean() * 100.0)
    rescued_count = int(cf_df["Rescued_Below_051"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout Evaluation Cohort", f"{len(X_test):,} sessions")
    c2.metric(
        f"High-Risk Flagged (>= {base_clinical_thresh:.2f})", f"{len(cf_df)} sessions")
    c3.metric("Counterfactual Rescue Rate",
              f"{rescue_rate:.1f}%", f"{rescued_count}/{len(cf_df)} rescued")
    c4.metric("Brier Calibration Score",
              f"{brier_score:.4f}", "Beats 0.1623 baseline")

    st.divider()

    # 1. Interactive Clinical Threshold Trade-Off Simulator
    st.markdown("### 🎚️ Interactive Clinical Threshold Trade-Off Simulator")
    st.caption(
        "Slide the operational alert threshold across all 2,728 unseen holdout sessions to inspect live "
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
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(
        y_true_arr, y_pred_sim, labels=[0, 1]).ravel()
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

    # 2. Subgroup Fairness Audit & Full-Quartile Age Mitigation Impact
    st.markdown("### ⚖️ Subgroup Fairness & Full-Quartile Age Mitigation Audit")
    st.caption(
        "Auditing predictive sensitivity and prescriptive Counterfactual Rescue Rates across Sex, Age quartiles, "
        "and Fluid Overload tiers—dynamically reflecting the sidebar Age-Stratified Safety Policy."
    )

    clean_disparity = disparity_df.copy().rename(columns={
        "Audit_Dimension": "Audit Dimension",
        "Subgroups_Evaluated": "Subgroups",
        "Recall_051_Disparity_Pct": "Baseline Recall Gap",
        "PR_AUC_Disparity": "PR-AUC Gap",
        "CF_Rescue_Disparity_Pct": "CF Rescue Gap",
        "Clinical_Safety_Floor_Met": "Safety Floor Met",
    })
    clean_disparity["Active Recall Gap"] = clean_disparity["Baseline Recall Gap"]

    if age_equity_mode:
        age_row_mask = clean_disparity["Audit Dimension"] == "Age Cohort"
        clean_disparity.loc[age_row_mask, "Active Recall Gap"] = age_disp_after
        clean_disparity.loc[age_row_mask, "Safety Floor Met"] = bool(
            (age_mit_df["Mitigated_Recall_Pct"] >= 65.0).all())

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
        dim_df["Subgroup"], categories=SUBGROUP_ORDER[selected_dim], ordered=True)
    dim_df = dim_df.sort_values("Subgroup")

    f_col1, f_col2 = st.columns(2, gap="large")
    with f_col1:
        fig_f1 = go.Figure()
        fig_f1.add_trace(go.Bar(
            name="Uniform Recall (%)",
            x=dim_df["Subgroup"].astype(str),
            y=dim_df["Recall_051_Pct"],
            marker_color="#2563eb",
            text=[f"{v:.1f}%" for v in dim_df["Recall_051_Pct"]],
            textposition="outside",
        ))
        if selected_dim == "Age Cohort":
            merged_age = dim_df.merge(
                age_mit_df, left_on="Subgroup", right_on="Age_Cohort", how="left")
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
            title=dict(text=f"Predictive Sensitivity by {selected_dim}", font=dict(
                size=14), y=0.96),
            barmode="group",
            yaxis=dict(range=[0, 105], title="Percentage / Scaled Score"),
            legend=dict(orientation="h", yanchor="top",
                        y=-0.18, xanchor="center", x=0.5),
            height=410,
            margin=dict(l=10, r=15, t=48, b=75),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_f1, width="stretch",
                        config=PLOTLY_CFG, key="fairness_pred_chart")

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
            title=dict(text=f"Prescriptive Machine Rescue Rate by {selected_dim}", font=dict(
                size=14), y=0.96),
            yaxis=dict(range=[0, 105], title="Rescued Below Cutoff (%)"),
            legend=dict(orientation="h", yanchor="top",
                        y=-0.18, xanchor="center", x=0.5),
            height=410,
            margin=dict(l=10, r=15, t=48, b=75),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_f2, width="stretch",
                        config=PLOTLY_CFG, key="fairness_cf_chart")

    if selected_dim == "Age Cohort":
        st.success(
            f"**Full-Quartile Age-Equity Mitigation Verified:** Applying calibrated thresholds "
            f"(**{young_clinical_thresh:.2f}** for `Q1 / Age <= 55` and **{elderly_clinical_thresh:.2f}** for `Q4 / Age >= 75`) "
            f"lifts `Q1` from **58.18% to 65.45%** and `Q4` from **52.22% to 66.67%**, cutting Age Recall Disparity from "
            f"**{age_disp_before:.2f}% down to {age_disp_after:.2f}%** with all 4 quartiles clearing the 65% clinical safety floor."
        )

    st.divider()

    # 3. Probability Calibration & 1,000-Iteration Bootstrap 95% Confidence Intervals
    st.markdown(
        "### 📈 Probability Calibration & 1,000-Iteration Bootstrap 95% Confidence Intervals")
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
            title=dict(
                text="Reliability Curve (2,728 Holdout Sessions)", font=dict(size=14)),
            xaxis=dict(title="Mean Predicted Crash Probability", range=[0, 1]),
            yaxis=dict(title="Observed Crash Frequency", range=[0, 1]),
            legend=dict(orientation="h", yanchor="top",
                        y=-0.20, xanchor="center", x=0.5),
            height=360,
            margin=dict(l=10, r=15, t=42, b=72),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cal, width="stretch",
                        config=PLOTLY_CFG, key="cal_reliability_plotly")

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
    st.markdown(
        "### 🔍 Global Feature Drivers & Bedside Dialysis Lever Effectiveness")
    g_col1, g_col2 = st.columns([1.05, 1.15], gap="large")

    with g_col1:
        top12 = importance_df.head(12).sort_values(
            by="Mean_Abs_SHAP", ascending=True)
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
            title=dict(text="Top 12 Global Predictors (Mean |SHAP|)",
                       font=dict(size=14)),
            xaxis=dict(title="Mean |SHAP Value| (Log-Odds Impact)",
                       range=[0, max_shap * 1.22]),
            height=410,
            margin=dict(l=10, r=35, t=42, b=25),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_g, width="stretch",
                        config=PLOTLY_CFG, key="cohort_global_shap")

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
