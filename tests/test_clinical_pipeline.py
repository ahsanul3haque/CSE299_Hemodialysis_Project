# ==============================================================================
# TEST SUITE: tests/test_clinical_pipeline.py
# OBJECTIVE: Automated verification of clinical input guardrails, counterfactual
#            immutability/plausibility constraints, SHAP additivity, fairness
#            coverage, probability calibration, and full-quartile age mitigation.
# RUN COMMAND:
#   pytest -v
# ==============================================================================

from src.models.inference import InferenceEngine, PatientSessionInput
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="module")
def valid_patient_payload():
    """Returns a physiologically valid pre-dialysis session dictionary."""
    return {
        "Sex": 1,
        "Age": 68.0,
        "Dialyzer": 1.0,
        "Dialysate_Bath": 2.0,
        "Dry_Weight": 70.0,
        "Pre_Weight": 72.5,
        "Weight_Gain": 2.5,
        "Dialysate_Temperature": 36.5,
        "Blood_Flow": 350.0,
        "Dialysate_Flow": 500.0,
        "Dialysate_Conductivity": 14.0,
        "Arterial_Pressure": -150.0,
        "Venous_Pressure": 140.0,
        "Transmembrane_Pressure": 120.0,
        "Systolic_BP": 118.0,
        "Diastolic_BP": 68.0,
        "Pulse": 82.0,
        "Patient_Temperature": 36.6,
    }


@pytest.fixture(scope="module")
def loaded_artifacts():
    """Loads all serialized production and analytical bundles once per test run."""
    engine = InferenceEngine(
        PROJECT_ROOT / "models/champion_inference_pipeline.joblib")
    tuned = joblib.load(PROJECT_ROOT / "models/tuned_models_bundle.pkl")
    shap_b = joblib.load(PROJECT_ROOT / "models/shap_bundle.pkl")
    cf_b = joblib.load(PROJECT_ROOT / "models/counterfactual_bundle.pkl")
    fair_b = joblib.load(PROJECT_ROOT / "models/fairness_bundle.pkl")
    cal_b = joblib.load(PROJECT_ROOT / "models/calibration_bundle.pkl")
    return engine, tuned, shap_b, cf_b, fair_b, cal_b


def test_pydantic_rejects_impossible_blood_pressure(valid_patient_payload):
    """Systolic BP must strictly exceed Diastolic BP; inverted values must raise ValidationError."""
    bad_payload = {**valid_patient_payload,
                   "Systolic_BP": 75.0, "Diastolic_BP": 85.0}
    with pytest.raises(ValidationError, match="Systolic_BP must be strictly greater than Diastolic_BP"):
        PatientSessionInput(**bad_payload)


def test_pydantic_rejects_out_of_bounds_vitals(valid_patient_payload):
    """Out-of-range dialysate temperature or pediatric/impossible age must be blocked."""
    bad_temp = {**valid_patient_payload, "Dialysate_Temperature": 42.5}
    with pytest.raises(ValidationError):
        PatientSessionInput(**bad_temp)

    bad_age = {**valid_patient_payload, "Age": 12.0}
    with pytest.raises(ValidationError):
        PatientSessionInput(**bad_age)


def test_inference_engine_single_and_batch_consistency(loaded_artifacts, valid_patient_payload):
    """Single-patient and batch inference must return identical probabilities and valid risk tiers."""
    engine, _, _, _, _, _ = loaded_artifacts
    single_res = engine.predict_single(valid_patient_payload)
    batch_res = engine.predict_batch(
        [valid_patient_payload, valid_patient_payload])

    assert 0.0 <= single_res.crash_probability <= 1.0
    assert single_res.risk_tier in {
        "Low Risk",
        "Moderate Risk (Clinical Safety Alert)",
        "High Risk",
    }
    assert len(batch_res) == 2
    assert np.isclose(single_res.crash_probability,
                      batch_res[0].crash_probability, atol=1e-6)


def test_inference_latency_sla(loaded_artifacts, valid_patient_payload):
    """Single bedside inference must execute well under the 50 ms real-time clinical SLA."""
    engine, _, _, _, _, _ = loaded_artifacts
    engine.predict_single(valid_patient_payload)

    start = time.perf_counter()
    for _ in range(20):
        engine.predict_single(valid_patient_payload)
    avg_ms = ((time.perf_counter() - start) / 20.0) * 1000.0

    assert avg_ms < 50.0, f"Single-patient latency too high: {avg_ms:.2f} ms"


def test_counterfactual_immutable_features_never_change(loaded_artifacts):
    """All immutable patient baselines must remain 100% unchanged across every prescription."""
    _, tuned, _, cf_b, _, _ = loaded_artifacts
    X_test = tuned["X_test"]
    levers = cf_b["actionable_levers"]
    immutable_cols = cf_b["immutable_features"]
    cf_rows_dict = cf_b["cf_rows_dict"]

    assert len(levers) == 6
    assert len(immutable_cols) == X_test.shape[1] - len(levers)
    assert len(cf_rows_dict) == len(cf_b["cf_df"]) and len(cf_rows_dict) > 0

    for pos_idx, cf_series in cf_rows_dict.items():
        orig_series = X_test.iloc[pos_idx]
        diffs = np.abs(
            orig_series[immutable_cols].values - cf_series[immutable_cols].values)
        assert np.max(
            diffs) < 1e-6, f"Immutable feature mutated in holdout row #{pos_idx}"


def test_counterfactual_levers_within_hospital_bounds(loaded_artifacts):
    """Every modified dialysis machine setting must lie strictly inside empirical operating bounds."""
    _, tuned, _, cf_b, _, _ = loaded_artifacts
    X_test = tuned["X_test"]
    levers = cf_b["actionable_levers"]
    lever_grids = cf_b["lever_grids"]
    cf_rows_dict = cf_b["cf_rows_dict"]

    bounds = {
        lev: (float(np.min(lever_grids[lev])), float(np.max(lever_grids[lev])))
        for lev in levers
    }

    for pos_idx, cf_series in cf_rows_dict.items():
        orig_series = X_test.iloc[pos_idx]
        for lev in levers:
            orig_val = float(orig_series[lev])
            new_val = float(cf_series[lev])
            if not np.isclose(orig_val, new_val, atol=1e-4):
                lo, hi = bounds[lev]
                assert (lo - 1e-4) <= new_val <= (hi + 1e-4), (
                    f"Modified lever '{lev}' value {new_val:.4f} outside safe hospital range "
                    f"[{lo:.4f}, {hi:.4f}] for row #{pos_idx}"
                )


def test_shap_mathematical_additivity(loaded_artifacts):
    """Base log-odds plus exact TreeSHAP values must match raw LightGBM margin output."""
    _, tuned, shap_b, _, _, _ = loaded_artifacts
    X_test = tuned["X_test"]
    model = tuned["models"]["LightGBM (Weighted)"]["best_estimator"]
    shap_exp = shap_b["shap_explanation"]
    base_val = float(shap_b["expected_value"])

    raw_margins = model.predict(X_test, raw_score=True)
    reconstructed = base_val + shap_exp.values.sum(axis=1)

    max_err = float(np.max(np.abs(raw_margins - reconstructed)))
    assert max_err < 1e-5, f"SHAP additivity error exceeded tolerance: {max_err}"


def test_fairness_audit_covers_all_holdout_sessions(loaded_artifacts):
    """Each audit dimension in fairness_bundle.pkl must account for all 2,728 holdout sessions."""
    _, tuned, _, _, fair_b, _ = loaded_artifacts
    total_holdout = len(tuned["X_test"])
    audit_df = fair_b["audit_df"]

    for dim, grp in audit_df.groupby("Audit_Dimension"):
        assert int(grp["Sessions"].sum()) == total_holdout, (
            f"Fairness dimension '{dim}' summed to {grp['Sessions'].sum()} != {total_holdout}"
        )


def test_calibration_brier_and_bootstrap_bounds(loaded_artifacts):
    """Brier score must beat naive prevalence baseline and 95% CIs must bracket point estimates."""
    _, _, _, _, _, cal_b = loaded_artifacts
    assert cal_b["brier_score"] < 0.1623
    assert cal_b["ece"] < 0.15

    ci_df = cal_b["bootstrap_ci_df"]
    for _, row in ci_df.iterrows():
        assert row["CI_Lower_95"] <= row["Point_Estimate"] <= row["CI_Upper_95"]


def test_age_stratified_mitigation_meets_safety_floor(loaded_artifacts):
    """Full-quartile age calibration must lift ALL 4 age quartiles (Q1-Q4) to >= 65% sensitivity."""
    _, _, _, _, _, cal_b = loaded_artifacts
    comp_df = cal_b["age_mitigation_df"]

    assert (comp_df["Mitigated_Recall_Pct"] >= 65.0).all(), (
        f"Not all age quartiles met 65% floor: {comp_df[['Age_Cohort', 'Mitigated_Recall_Pct']].to_dict('records')}"
    )
    assert cal_b["age_recall_disparity_after"] < cal_b["age_recall_disparity_before"]


def _typical_in_distribution_session() -> dict:
    return {
        "Sex": 1,
        "Age": 65.0,
        "Dialyzer": 5.0,
        "Dialysate_Bath": 1.0,
        "Dry_Weight": 70.0,
        "Pre_Weight": 72.0,
        "Weight_Gain": 2.0,
        "Dialysate_Temperature": 35.5,
        "Blood_Flow": 350.0,
        "Dialysate_Flow": 500.0,
        "Dialysate_Conductivity": 14.0,
        "Arterial_Pressure": -160.0,
        "Venous_Pressure": 150.0,
        "Transmembrane_Pressure": 100.0,
        "Systolic_BP": 135.0,
        "Diastolic_BP": 75.0,
        "Pulse": 72.0,
        "Patient_Temperature": 36.5,
    }


def test_ood_bounds_loaded_and_free_of_sensor_zeros():
    """InferenceEngine must load all 15 OOD intervals with physiological lower bounds."""
    from src.models.inference import InferenceEngine

    engine = InferenceEngine()
    assert len(
        engine.ood_bounds) == 15, f"Expected 15 OOD bounds, found {len(engine.ood_bounds)}"
    for feat, meta in engine.ood_bounds.items():
        assert meta["low"] < meta["high"], f"Invalid OOD interval for {feat}: {meta}"

    assert engine.ood_bounds["Dialysate_Flow"]["low"] >= 100.0
    assert engine.ood_bounds["Patient_Temperature"]["low"] >= 34.0


def test_ood_warnings_silent_for_in_distribution_patient():
    """A routine patient inside the 1st-99th training envelope must not trigger OOD warnings."""
    from src.models.inference import InferenceEngine

    engine = InferenceEngine()
    pred = engine.predict_single(_typical_in_distribution_session())

    assert 0.0 <= pred.crash_probability <= 1.0
    assert pred.is_ood is False
    assert pred.ood_warnings == []


def test_ood_warnings_flag_both_tails_without_blocking_inference():
    """Extreme but physiologically valid vitals must trigger non-blocking OOD cautions in single and batch calls."""
    from src.models.inference import InferenceEngine

    engine = InferenceEngine()
    normal = _typical_in_distribution_session()
    extreme = {
        **normal,
        "Systolic_BP": 180.0,
        "Diastolic_BP": 125.0,       # Above 99th pct (120.0 mmHg)
        "Patient_Temperature": 35.0,  # Below 1st pct (35.6 °C)
    }

    single_pred = engine.predict_single(extreme)
    assert 0.0 <= single_pred.crash_probability <= 1.0
    assert single_pred.is_ood is True
    assert any(
        "Diastolic BP" in w and "exceeds the 99th" in w for w in single_pred.ood_warnings)
    assert any(
        "Body Temp" in w and "below the 1st" in w for w in single_pred.ood_warnings)

    batch_preds = engine.predict_batch([normal, extreme])
    assert batch_preds[0].is_ood is False
    assert batch_preds[1].is_ood is True
    assert batch_preds[1].ood_warnings == single_pred.ood_warnings


def test_dca_positive_net_benefit_at_clinical_cutoffs():
    """LightGBM must beat Treat All and Treat None at both 0.47 and 0.53."""
    import joblib

    bundle = joblib.load("models/utility_audit_bundle.pkl")
    dca_df = bundle["dca_df"]

    for cutoff in (0.47, 0.53):
        row = dca_df.loc[dca_df["Threshold"] == cutoff].iloc[0]
        assert row["Net_Benefit_Model"] > row["Net_Benefit_Treat_None"], (
            f"Model net benefit at {cutoff} did not beat Treat None"
        )
        assert row["Net_Benefit_Model"] > row["Net_Benefit_Treat_All"], (
            f"Model net benefit at {cutoff} did not beat Treat All"
        )


def test_oof_and_smooth_age_policies_meet_safety_floor():
    """Leak-free OOF quartiles and Smooth OOF Age Curve must hit >= 65% recall across all 4 cohorts."""
    import joblib

    bundle = joblib.load("models/utility_audit_bundle.pkl")
    fairness_df = bundle["oof_fairness_df"]

    for policy in ("3. Leak-Free OOF Quartiles", "4. Smooth OOF Age Curve"):
        sub = fairness_df[fairness_df["Policy"] == policy]
        assert len(
            sub) == 4, f"Expected 4 age cohorts for {policy}, found {len(sub)}"
        assert (sub["Holdout_Recall_Pct"] >= 65.0).all(), (
            f"{policy} failed 65% floor: {sub[['Age_Cohort', 'Holdout_Recall_Pct']].to_dict('records')}"
        )


def test_monotonicity_benchmark_bundle_integrity():
    from pathlib import Path
    import joblib
    import pandas as pd

    bundle_path = Path("models/monotonicity_benchmark_bundle.pkl")
    assert bundle_path.exists(), "Missing models/monotonicity_benchmark_bundle.pkl"

    bundle = joblib.load(bundle_path)
    required_keys = [
        "summary_df",
        "classifier_space_df",
        "champ_raw_violations_df",
        "mono_raw_violations_df",
        "assigned_constraints",
    ]
    for key in required_keys:
        assert key in bundle, f"Missing key '{key}' in monotonicity bundle"

    summary_df = bundle["summary_df"]
    assert isinstance(summary_df, pd.DataFrame) and len(summary_df) >= 2
    expected_cols = {
        "Model",
        "Holdout_AUROC",
        "Brier_Score",
        "Recall_at_047_Pct",
        "Precision_at_047_Pct",
        "Classifier_Space_Violation_Pct",
        "EndToEnd_Interaction_Violation_Pct",
    }
    assert expected_cols.issubset(summary_df.columns)
    assert not summary_df[list(expected_cols)].isna().any().any()
    assert summary_df["Holdout_AUROC"].between(0.5, 1.0).all()
    assert summary_df["Classifier_Space_Violation_Pct"].between(
        0.0, 100.0).all()

    for df_key in ("classifier_space_df", "champ_raw_violations_df", "mono_raw_violations_df"):
        df_item = bundle[df_key]
        assert isinstance(df_item, pd.DataFrame) and not df_item.empty

    assert isinstance(bundle["assigned_constraints"], dict) and len(
        bundle["assigned_constraints"]) > 0


def test_bedside_pdf_order_sheet_generation():
    import pandas as pd
    from src.pdf_report import build_bedside_handoff_pdf

    sample_patient = {
        "Sex": 2,
        "Age": 86.0,
        "Dialyzer": 2.0,
        "Dialysate_Bath": 1.0,
        "Dry_Weight": 49.0,
        "Pre_Weight": 49.6,
        "Weight_Gain": 0.6,
        "Dialysate_Temperature": 35.5,
        "Blood_Flow": 410.0,
        "Dialysate_Flow": 640.0,
        "Dialysate_Conductivity": 14.0,
        "Arterial_Pressure": -190.0,
        "Venous_Pressure": 170.0,
        "Transmembrane_Pressure": 50.0,
        "Systolic_BP": 104.0,
        "Diastolic_BP": 79.0,
        "Pulse": 79.0,
        "Patient_Temperature": 36.8,
    }
    impact_df = pd.DataFrame([
        {"Feature": "Systolic_BP",
            "Label": "Systolic BP (Pre-Dialysis)", "SHAP_Impact": 0.245},
        {"Feature": "Age", "Label": "Patient Age — Elderly", "SHAP_Impact": 0.180},
        {"Feature": "Dialysate_Temperature",
            "Label": "Dialysate Temp (°C)", "SHAP_Impact": -0.112},
    ])

    alert_pdf = build_bedside_handoff_pdf(
        patient_data=sample_patient,
        crash_prob=0.44,
        alert=True,
        risk_tier="Moderate Risk (Safety Alert)",
        active_safety_t=0.37,
        policy_label="Leak-Free OOF Quartiles (OOF Q4 (0.37))",
        impact_df=impact_df,
        prescription_text="  - Lower Dialysate Temp: 35.5 °C → 35.0 °C",
        ood_warnings=["Age: 86.0 > 99th pct training bound (84.0)"],
    )
    assert isinstance(alert_pdf, bytes)
    assert alert_pdf.startswith(b"%PDF-")
    assert alert_pdf.rstrip().endswith(b"%%EOF")
    assert len(alert_pdf) > 1000

    stable_pdf = build_bedside_handoff_pdf(
        patient_data=sample_patient,
        crash_prob=0.15,
        alert=False,
        risk_tier="Low Risk",
        active_safety_t=0.47,
        policy_label="Uniform (0.47)",
        impact_df=impact_df,
        prescription_text=None,
        ood_warnings=None,
    )
    assert stable_pdf.startswith(
        b"%PDF-") and stable_pdf.rstrip().endswith(b"%%EOF")


def test_monotonicity_bundle_contains_live_monotone_estimator():
    from pathlib import Path
    import joblib
    import numpy as np

    bundle = joblib.load(Path("models/monotonicity_benchmark_bundle.pkl"))
    for key in ("champion_model", "monotone_model", "X_test_eng_sample"):
        assert key in bundle, f"Missing '{key}' in monotonicity_benchmark_bundle.pkl"

    X_eng = bundle["X_test_eng_sample"].iloc[:10]
    p_champ = bundle["champion_model"].predict_proba(X_eng)[:, 1]
    p_mono = bundle["monotone_model"].predict_proba(X_eng)[:, 1]

    assert len(p_champ) == len(X_eng) and len(p_mono) == len(X_eng)
    assert np.all((p_champ >= 0.0) & (p_champ <= 1.0))
    assert np.all((p_mono >= 0.0) & (p_mono <= 1.0))


def test_ward_triage_pdf_generation_with_ood_and_rx():
    import pandas as pd
    from src.pdf_report import build_ward_triage_pdf

    results_df = pd.DataFrame([
        {
            "Crash_Probability": 0.72, "Applied_Cutoff": 0.37, "Hypotension_Alert": True,
            "Risk_Tier": "High Risk", "OOD_Flags": 1, "OOD_Warnings": "Age: 86.0 > 84.0",
            "Sex": 2, "Age": 86.0, "Systolic_BP": 197.0, "Diastolic_BP": 112.0,
            "Weight_Gain": 1.4, "Blood_Flow": 450.0, "Dialysate_Temperature": 35.5,
            "Transmembrane_Pressure": 180.0,
        },
        {
            "Crash_Probability": 0.15, "Applied_Cutoff": 0.47, "Hypotension_Alert": False,
            "Risk_Tier": "Low Risk", "OOD_Flags": 0, "OOD_Warnings": "None",
            "Sex": 1, "Age": 69.0, "Systolic_BP": 93.0, "Diastolic_BP": 40.0,
            "Weight_Gain": 1.4, "Blood_Flow": 450.0, "Dialysate_Temperature": 35.5,
            "Transmembrane_Pressure": 135.0,
        },
    ])
    shift_rx_df = pd.DataFrame([
        {
            "Ward_Rank": "#1", "Age": 86, "Applied_Cutoff": "37.00%",
            "Baseline_Risk": "72.0%", "Projected_Risk": "42.5%", "Status": "Rescued",
            "Recommended_Bedside_Order": "Dialysate Temp: 35.5 -> 35.0 °C",
        }
    ])
    ood_summary_df = pd.DataFrame([
        {
            "Drifting_Vital": "Age", "Patients_Flagged": 1,
            "Shift_Drift_Rate": "50.0%", "Sample_Warning": "Age: 86.0 > 84.0",
        }
    ])

    ward_pdf = build_ward_triage_pdf(
        results_df=results_df,
        policy_label="Leak-Free OOF Quartiles",
        shift_rx_df=shift_rx_df,
        ood_summary_df=ood_summary_df,
    )
    assert isinstance(ward_pdf, bytes)
    assert ward_pdf.startswith(b"%PDF-")
    assert ward_pdf.rstrip().endswith(b"%%EOF")
    assert len(ward_pdf) > 1500
