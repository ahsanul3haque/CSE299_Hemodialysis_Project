# ==============================================================================
# MODULE: src/monotonicity_benchmark.py
# OBJECTIVE:
#   Stress-test the unconstrained LightGBM champion against a shadow
#   monotone-constrained LightGBM across BOTH:
#     1. Direct Classifier-Space Monotonicity (X_eng tree splits)
#     2. End-to-End Raw-Input Sweeps (X_raw -> FeatureEngineer -> Classifier)
#   alongside Holdout AUROC, Brier Score, and Recall at t = 0.47.
# RUN COMMAND:
#   python src/monotonicity_benchmark.py
# ==============================================================================

import importlib
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_cleaner_class():
    for mod_name in [
        "src.features.transformers",
        "src.preprocessing.transformers",
        "src.data.transformers",
        "src.models.transformers",
        "src.transformers",
        "transformers",
    ]:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "ClinicalDataCleaner"):
                return mod.ClinicalDataCleaner
        except ImportError:
            continue
    raise ImportError("Could not locate ClinicalDataCleaner in transformers.py.")


def _build_monotone_constraints(engineered_cols: list[str]) -> tuple[list[int], dict[str, int]]:
    """
    Assigns clinical domain monotonicity signs to BOTH base and derived
    hemodynamic features engineered inside the pipeline:
      +1 (higher value -> higher IDH crash risk):
         Weight_Gain, UF_Rate, Relative_Weight_Gain, Shock_Index, TMP
      -1 (higher value -> lower IDH crash risk):
         Systolic_BP, Diastolic_BP, MAP, Pulse_Pressure
       0 (unconstrained): non-hemodynamic / ambiguous interaction terms
    """
    positive_keywords = ("Weight_Gain", "UF_Rate", "Shock_Index", "TMP")
    negative_keywords = ("Systolic_BP", "Diastolic_BP", "MAP", "Pulse_Pressure")

    constraints = []
    assigned = {}
    for col in engineered_cols:
        if "_x_" in col or "_div_" in col or "_ratio" in col:
            constraints.append(0)
        elif any(k in col for k in positive_keywords):
            constraints.append(1)
            assigned[col] = 1
        elif any(k in col for k in negative_keywords):
            constraints.append(-1)
            assigned[col] = -1
        else:
            constraints.append(0)
    return constraints, assigned


def _evaluate_classifier_space_monotonicity(
    preproc_pipe: Pipeline,
    classifier: LGBMClassifier,
    X_sample: pd.DataFrame,
    X_train_eng: pd.DataFrame,
    assigned_map: dict[str, int],
    grid_points: int = 15,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """
    Tests direct classifier monotonicity in engineered feature space (X_eng),
    isolating tree-split behavior from upstream feature-engineering interactions.
    """
    X_sample_eng = preproc_pipe.transform(X_sample)
    rows = []

    for feat, expected_sign in assigned_map.items():
        lo, hi = np.quantile(X_train_eng[feat].dropna(), [0.05, 0.95])
        grid = np.linspace(lo, hi, grid_points)

        prob_matrix = np.zeros((len(X_sample_eng), grid_points), dtype=float)
        for j, val in enumerate(grid):
            X_cf = X_sample_eng.copy()
            X_cf[feat] = val
            prob_matrix[:, j] = classifier.predict_proba(X_cf)[:, 1]

        diffs = np.diff(prob_matrix, axis=1)
        if expected_sign == 1:
            violating = np.any(diffs < -tol, axis=1)
            max_rev = float(np.max(np.maximum(0.0, -diffs)))
        else:
            violating = np.any(diffs > tol, axis=1)
            max_rev = float(np.max(np.maximum(0.0, diffs)))

        rows.append(
            {
                "Engineered_Feature": feat,
                "Constraint_Sign": expected_sign,
                "Classifier_Violation_Pct": round(float(np.mean(violating) * 100.0), 2),
                "Max_Classifier_Reversal": round(max_rev, 5),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_monotonicity_violations(
    model_pipe: Pipeline,
    X_sample: pd.DataFrame,
    X_ref: pd.DataFrame,
    driver_specs: list[tuple[str, int]],
    grid_points: int = 15,
    tol: float = 1e-4,
) -> tuple[pd.DataFrame, dict]:
    """
    Sweeps each raw bedside driver from its 5th to 95th percentile across
    sampled patients while holding all other raw inputs fixed.
    """
    rows = []
    curves = {}

    for feat, expected_sign in driver_specs:
        if feat not in X_sample.columns:
            continue

        lo, hi = np.quantile(X_ref[feat].dropna(), [0.05, 0.95])
        grid = np.linspace(lo, hi, grid_points)

        prob_matrix = np.zeros((len(X_sample), grid_points), dtype=float)
        for j, val in enumerate(grid):
            X_cf = X_sample.copy()
            X_cf[feat] = val
            prob_matrix[:, j] = model_pipe.predict_proba(X_cf)[:, 1]

        diffs = np.diff(prob_matrix, axis=1)
        if expected_sign == 1:
            violating_patients = np.any(diffs < -tol, axis=1)
            max_reversal = float(np.max(np.maximum(0.0, -diffs)))
        else:
            violating_patients = np.any(diffs > tol, axis=1)
            max_reversal = float(np.max(np.maximum(0.0, diffs)))

        viol_pct = float(np.mean(violating_patients) * 100.0)
        rows.append(
            {
                "Feature": feat,
                "Expected_Direction": "+1 (Risk Increases)" if expected_sign == 1 else "-1 (Risk Decreases)",
                "Sweep_Range": f"{lo:.1f} -> {hi:.1f}",
                "Patient_Violation_Pct": round(viol_pct, 2),
                "Max_Reversal_Prob": round(max_reversal, 4),
            }
        )
        curves[feat] = {
            "grid": grid,
            "mean_prob": np.mean(prob_matrix, axis=0),
            "expected_sign": expected_sign,
        }

    return pd.DataFrame(rows), curves


def _save_response_curves(
    champ_curves: dict,
    mono_curves: dict,
    out_path: Path,
) -> None:
    feats = [f for f in champ_curves if f in mono_curves]
    n_plots = len(feats)
    fig, axes = plt.subplots(1, n_plots, figsize=(4.5 * n_plots, 4.2), sharey=True)
    if n_plots == 1:
        axes = [axes]

    for ax, feat in zip(axes, feats):
        c_data = champ_curves[feat]
        m_data = mono_curves[feat]
        ax.plot(c_data["grid"], c_data["mean_prob"], label="Unconstrained Champion", linewidth=2.2, color="#1f77b4")
        ax.plot(m_data["grid"], m_data["mean_prob"], label="Monotone LightGBM", linewidth=2.2, linestyle="--", color="#2ca02c")
        ax.axhline(0.47, color="#d62728", linestyle=":", alpha=0.75, label="Safety Cutoff (0.47)")
        ax.set_title(f"{feat}\n(Expected: {'↑' if c_data['expected_sign'] == 1 else '↓'})")
        ax.set_xlabel(feat)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Mean Predicted IDH Risk")
    axes[-1].legend(loc="best", fontsize=8.5)
    plt.suptitle("Partial Dependence Physiological Stress-Test: Unconstrained vs. Monotone LightGBM", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    ClinicalDataCleaner = _load_cleaner_class()
    artifact = joblib.load("models/champion_inference_pipeline.joblib")
    expected_features = list(artifact["expected_features"])
    base_pipeline = artifact["pipeline"]

    df_raw = pd.read_csv("data/dataset_10.csv", sep=";", index_col=False)
    df_clean = ClinicalDataCleaner().transform(df_raw)

    X = df_clean[expected_features].copy()
    y = df_clean["Hypotension"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 1. Fit Unconstrained Champion strictly on X_train
    champ_pipe = clone(base_pipeline).fit(X_train, y_train)
    y_prob_champ = champ_pipe.predict_proba(X_test)[:, 1]

    # 2. Fit preprocessing & Monotone-Constrained LightGBM shadow pipeline
    preproc_pipe = Pipeline([(name, clone(step)) for name, step in base_pipeline.steps[:-1]])
    X_train_eng = preproc_pipe.fit_transform(X_train, y_train)
    engineered_cols = list(X_train_eng.columns)

    constraints, assigned_map = _build_monotone_constraints(engineered_cols)

    champ_clf_params = base_pipeline.steps[-1][1].get_params()
    mono_clf_params = dict(champ_clf_params)
    mono_clf_params["monotone_constraints"] = constraints
    mono_clf_params["monotone_constraints_method"] = "advanced"

    mono_pipe = Pipeline(
        [(name, clone(step)) for name, step in base_pipeline.steps[:-1]]
        + [("classifier", LGBMClassifier(**mono_clf_params))]
    )
    mono_pipe.fit(X_train, y_train)
    y_prob_mono = mono_pipe.predict_proba(X_test)[:, 1]

    # 3. Sample 250 holdout patients for both stress tests
    sample_idx = np.random.RandomState(42).choice(len(X_test), size=min(250, len(X_test)), replace=False)
    X_sample = X_test.iloc[sample_idx].reset_index(drop=True)

    # A) Direct Classifier-Space Monotonicity (X_eng)
    champ_clf_viol = _evaluate_classifier_space_monotonicity(
        champ_pipe[:-1], champ_pipe.steps[-1][1], X_sample, X_train_eng, assigned_map
    )
    mono_clf_viol = _evaluate_classifier_space_monotonicity(
        mono_pipe[:-1], mono_pipe.steps[-1][1], X_sample, X_train_eng, assigned_map
    )

    # B) End-to-End Raw-Input Sweep (X_raw -> FeatureEngineer -> Classifier)
    driver_specs = [
        ("Weight_Gain", 1),
        ("Systolic_BP", -1),
        ("Diastolic_BP", -1),
    ]
    champ_raw_viol, champ_curves = _evaluate_monotonicity_violations(champ_pipe, X_sample, X_train, driver_specs)
    mono_raw_viol, mono_curves = _evaluate_monotonicity_violations(mono_pipe, X_sample, X_train, driver_specs)

    _save_response_curves(champ_curves, mono_curves, reports_dir / "monotonicity_response_curves.png")

    # 4. Head-to-Head Summary Table
    summary_rows = []
    for name, probs, clf_v_df, raw_v_df in [
        ("Unconstrained Champion (LightGBM)", y_prob_champ, champ_clf_viol, champ_raw_viol),
        ("Monotone-Constrained LightGBM", y_prob_mono, mono_clf_viol, mono_raw_viol),
    ]:
        preds_47 = (probs >= 0.47).astype(int)
        summary_rows.append(
            {
                "Model": name,
                "Holdout_AUROC": round(float(roc_auc_score(y_test, probs)), 4),
                "Brier_Score": round(float(brier_score_loss(y_test, probs)), 4),
                "Recall_at_047_Pct": round(float(recall_score(y_test, preds_47) * 100.0), 2),
                "Precision_at_047_Pct": round(float(precision_score(y_test, preds_47) * 100.0), 2),
                "Classifier_Space_Violation_Pct": round(float(clf_v_df["Classifier_Violation_Pct"].mean()), 2),
                "EndToEnd_Interaction_Violation_Pct": round(float(raw_v_df["Patient_Violation_Pct"].mean()), 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "monotonicity_benchmark.csv", index=False)

    print("\n=== MONOTONICITY BENCHMARK: HEAD-TO-HEAD HOLDOUT COMPARISON ===")
    print(summary_df.to_string(index=False))

    print("\n=== DIRECT CLASSIFIER-SPACE VIOLATIONS (X_eng) ===")
    merged_clf = champ_clf_viol.merge(
        mono_clf_viol,
        on=["Engineered_Feature", "Constraint_Sign"],
        suffixes=("_Champion", "_Monotone"),
    )
    print(merged_clf.to_string(index=False))

    bundle_path = Path("models/monotonicity_benchmark_bundle.pkl")
    joblib.dump(
        {
            "summary_df": summary_df,
            "classifier_space_df": merged_clf,
            "champ_raw_violations_df": champ_raw_viol,
            "mono_raw_violations_df": mono_raw_viol,
            "assigned_constraints": assigned_map,
            "champion_model": champ_pipe.steps[-1][1],
            "monotone_model": mono_pipe.steps[-1][1],
            "X_test_eng_sample": preproc_pipe.transform(X_sample),
            "champ_curves": champ_curves,
            "mono_curves": mono_curves,
        },
        bundle_path,
        compress=3,
    )
    print(f"\n[SUCCESS] Saved:\n  -> {bundle_path}\n  -> {reports_dir / 'monotonicity_benchmark.csv'}\n  -> {reports_dir / 'monotonicity_response_curves.png'}")


if __name__ == "__main__":
    main()