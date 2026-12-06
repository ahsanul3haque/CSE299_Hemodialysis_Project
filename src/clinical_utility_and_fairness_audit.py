# ==============================================================================
# OBJECTIVE:
#   1. Decision Curve Analysis (DCA) & Ward Alert-Fatigue Audit (per 100 sessions)
#      on the exact holdout predictions in models/tuned_models_bundle.pkl.
#   2. Out-of-Fold (OOF) Fairness Leakage Audit & Smooth Age-Threshold Comparison
#      using 5-fold CV strictly on training data, evaluated on untouched holdout.
# ==============================================================================

import importlib
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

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


# ------------------------------------------------------------------------------
# PART 1: DECISION CURVE ANALYSIS (DCA) & WARD ALERT-FATIGUE AUDIT
# ------------------------------------------------------------------------------
def compute_dca_and_alert_fatigue(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    key_thresholds: list[float] = [0.39, 0.47, 0.53, 0.60],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(y_true)
    prevalence = float(np.mean(y_true))

    # 1. Decision Curve across thresholds 0.05 -> 0.80
    thresholds = np.round(np.arange(0.05, 0.81, 0.01), 2)
    dca_rows = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        weight = t / (1.0 - t)

        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prevalence - (1.0 - prevalence) * weight
        nb_none = 0.0

        dca_rows.append(
            {
                "Threshold": float(t),
                "Net_Benefit_Model": round(nb_model, 5),
                "Net_Benefit_Treat_All": round(nb_all, 5),
                "Net_Benefit_Treat_None": nb_none,
            }
        )
    dca_df = pd.DataFrame(dca_rows)

    # 2. Ward Alert-Fatigue Table (normalized per 100 dialysis sessions)
    fatigue_rows = []
    for t in key_thresholds:
        preds = (y_prob >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))

        alarms_per_100 = (tp + fp) / n * 100.0
        caught_per_100 = tp / n * 100.0
        false_alarms_per_100 = fp / n * 100.0
        missed_per_100 = fn / n * 100.0
        sensitivity = tp / (tp + fn) * 100.0 if (tp + fn) else 0.0
        ppv = tp / (tp + fp) * 100.0 if (tp + fp) else 0.0
        nne = (tp + fp) / tp if tp > 0 else float("inf")

        fatigue_rows.append(
            {
                "Threshold": t,
                "Alarms_Per_100": round(alarms_per_100, 1),
                "Crashes_Caught_Per_100": round(caught_per_100, 1),
                "False_Alarms_Per_100": round(false_alarms_per_100, 1),
                "Missed_Crashes_Per_100": round(missed_per_100, 1),
                "Sensitivity_Pct": round(sensitivity, 2),
                "PPV_Pct": round(ppv, 2),
                "NNE_Alarms_Per_Crash": round(nne, 2),
            }
        )
    fatigue_df = pd.DataFrame(fatigue_rows)
    return dca_df, fatigue_df


def save_dca_plot(dca_df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(
        dca_df["Threshold"],
        dca_df["Net_Benefit_Model"],
        label="LightGBM Clinical Pipeline",
        linewidth=2.4,
        color="#1f77b4",
    )
    plt.plot(
        dca_df["Threshold"],
        dca_df["Net_Benefit_Treat_All"],
        label="Treat All (Intervene on Every Session)",
        linestyle="--",
        linewidth=1.6,
        color="#d62728",
    )
    plt.axhline(0.0, label="Treat None", linestyle=":", linewidth=1.6, color="#555555")

    plt.axvline(0.47, color="#2ca02c", linestyle="-.", alpha=0.8, label="Clinical Safety Cutoff (0.47)")
    plt.axvline(0.53, color="#ff7f0e", linestyle="-.", alpha=0.8, label="High-Risk Cutoff (0.53)")

    plt.ylim(-0.05, max(dca_df["Net_Benefit_Model"].max(), 0.25) + 0.04)
    plt.xlim(0.05, 0.80)
    plt.xlabel("Decision Probability Threshold")
    plt.ylabel("Net Clinical Benefit")
    plt.title("Decision Curve Analysis — Intradialytic Hypotension Prediction")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


# ------------------------------------------------------------------------------
# PART 2: OUT-OF-FOLD FAIRNESS LEAKAGE AUDIT & SMOOTH AGE THRESHOLDS
# ------------------------------------------------------------------------------
def _tune_quartile_thresholds(
    ages: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    edges: np.ndarray,
    base_t: float = 0.47,
    target_recall: float = 0.65,
) -> dict[str, float]:
    labels = ["Q1 (Youngest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Eldest)"]
    bins = pd.cut(ages, bins=edges, labels=labels, include_lowest=True)
    thresholds = {}

    for grp in labels:
        mask = np.asarray(bins == grp)
        yt, yp = y_true[mask], y_prob[mask]
        chosen_t = base_t
        if recall_score(yt, (yp >= base_t).astype(int), zero_division=0) < target_recall:
            for cand in np.round(np.arange(base_t, 0.19, -0.01), 2):
                if recall_score(yt, (yp >= cand).astype(int), zero_division=0) >= target_recall:
                    chosen_t = float(cand)
                    break
        thresholds[grp] = chosen_t
    return thresholds


def _evaluate_policy(
    policy_name: str,
    ages: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    edges: np.ndarray,
    per_sample_t: np.ndarray,
) -> list[dict]:
    labels = ["Q1 (Youngest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Eldest)"]
    bins = pd.cut(ages, bins=edges, labels=labels, include_lowest=True)
    preds = (y_prob >= per_sample_t).astype(int)

    rows = []
    recalls = []
    for grp in labels:
        mask = np.asarray(bins == grp)
        rec = recall_score(y_true[mask], preds[mask], zero_division=0) * 100.0
        recalls.append(rec)
        rows.append(
            {
                "Policy": policy_name,
                "Age_Cohort": grp,
                "Sessions": int(mask.sum()),
                "Mean_Threshold": round(float(np.mean(per_sample_t[mask])), 3),
                "Holdout_Recall_Pct": round(rec, 2),
                "Alarm_Rate_Pct": round(float(np.mean(preds[mask]) * 100.0), 2),
                "Meets_65_Floor": bool(rec >= 65.0),
            }
        )

    disparity = round(max(recalls) - min(recalls), 2)
    for r in rows:
        r["Cohort_Recall_Disparity_Pct"] = disparity
    return rows


def run_oof_fairness_audit(
    csv_path: Path = Path("data/dataset_10.csv"),
    pipeline_path: Path = Path("models/champion_inference_pipeline.joblib"),
    base_t: float = 0.47,
    target_recall: float = 0.65,
) -> tuple[pd.DataFrame, dict]:
    ClinicalDataCleaner = _load_cleaner_class()
    artifact = joblib.load(pipeline_path)
    expected_features = list(artifact["expected_features"])
    base_pipeline = artifact["pipeline"]

    df_raw = pd.read_csv(csv_path, sep=";", index_col=False)
    df_clean = ClinicalDataCleaner().transform(df_raw)

    X = df_clean[expected_features].copy()
    y = df_clean["Hypotension"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # Leak-free 5-fold OOF predictions strictly on X_train
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_prob_oof = cross_val_predict(
        clone(base_pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    # Fit on X_train only, evaluate on untouched X_test
    fitted_pipe = clone(base_pipeline).fit(X_train, y_train)
    y_prob_test = fitted_pipe.predict_proba(X_test)[:, 1]

    train_ages = X_train["Age"].to_numpy(dtype=float)
    test_ages = X_test["Age"].to_numpy(dtype=float)

    # Learn quartile edges strictly on X_train
    q_edges = np.quantile(train_ages, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_edges[0] = -np.inf
    q_edges[-1] = np.inf

    # 1) Uniform baseline (0.47)
    t_uniform = np.full(len(test_ages), base_t)

    # 2) Leaky test-tuned quartiles (reproduces tuning & evaluating on X_test)
    leaky_map = _tune_quartile_thresholds(test_ages, y_test, y_prob_test, q_edges, base_t, target_recall)
    labels = ["Q1 (Youngest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Eldest)"]
    test_bins = pd.cut(test_ages, bins=q_edges, labels=labels, include_lowest=True)
    t_leaky = np.array([leaky_map[str(b)] for b in test_bins], dtype=float)

    # 3) Leak-free OOF-tuned quartiles (learned on X_train OOF -> applied to X_test)
    oof_map = _tune_quartile_thresholds(train_ages, y_train, y_prob_oof, q_edges, base_t, target_recall)
    t_oof = np.array([oof_map[str(b)] for b in test_bins], dtype=float)

    # 4) Smooth age-threshold curve (piecewise linear across quartile medians; no birthday cliffs)
    train_bins = pd.cut(train_ages, bins=q_edges, labels=labels, include_lowest=True)
    knot_ages = [float(np.median(train_ages[train_bins == lbl])) for lbl in labels]
    knot_ts = [oof_map[lbl] for lbl in labels]
    t_smooth = np.interp(test_ages, knot_ages, knot_ts)

    all_rows = []
    all_rows.extend(_evaluate_policy("1. Uniform (0.47)", test_ages, y_test, y_prob_test, q_edges, t_uniform))
    all_rows.extend(_evaluate_policy("2. Leaky Test-Tuned Quartiles", test_ages, y_test, y_prob_test, q_edges, t_leaky))
    all_rows.extend(_evaluate_policy("3. Leak-Free OOF Quartiles", test_ages, y_test, y_prob_test, q_edges, t_oof))
    all_rows.extend(_evaluate_policy("4. Smooth OOF Age Curve", test_ages, y_test, y_prob_test, q_edges, t_smooth))

    summary_meta = {
        "train_quartile_cutoffs_yrs": [round(float(x), 1) for x in np.quantile(train_ages, [0.25, 0.50, 0.75])],
        "leaky_thresholds": leaky_map,
        "oof_thresholds": oof_map,
        "smooth_knot_ages": [round(a, 1) for a in knot_ages],
        "smooth_knot_thresholds": knot_ts,
    }
    return pd.DataFrame(all_rows), summary_meta


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # --- PART 1: DCA & Alert Fatigue ---
    tuned_bundle = joblib.load("models/tuned_models_bundle.pkl")
    y_true_holdout = np.asarray(tuned_bundle["y_test"])
    y_prob_holdout = np.asarray(tuned_bundle["models"]["LightGBM (Weighted)"]["y_prob_test"])

    dca_df, fatigue_df = compute_dca_and_alert_fatigue(y_true_holdout, y_prob_holdout)
    fatigue_df.to_csv(reports_dir / "ward_alert_fatigue.csv", index=False)
    save_dca_plot(dca_df, reports_dir / "decision_curve_analysis.png")

    print("\n=== PART 1: WARD ALERT-FATIGUE AUDIT (PER 100 DIALYSIS SESSIONS) ===")
    print(fatigue_df.to_string(index=False))

    # --- PART 2: OOF Fairness Leakage Audit & Smooth Age Thresholds ---
    fairness_df, meta = run_oof_fairness_audit()
    fairness_df.to_csv(reports_dir / "oof_fairness_audit.csv", index=False)

    print("\n=== PART 2: OUT-OF-FOLD FAIRNESS LEAKAGE & SMOOTH-AGE AUDIT ===")
    print(f"Training Age Quartile Cutoffs (yrs): {meta['train_quartile_cutoffs_yrs']}")
    print(f"Leaky Test-Tuned Thresholds:         {meta['leaky_thresholds']}")
    print(f"Leak-Free OOF-Tuned Thresholds:      {meta['oof_thresholds']}")
    print(f"Smooth Curve Knots (age -> t):       {dict(zip(meta['smooth_knot_ages'], meta['smooth_knot_thresholds']))}\n")
    print(fairness_df.to_string(index=False))

    bundle_path = Path("models/utility_audit_bundle.pkl")
    joblib.dump(
        {
            "dca_df": dca_df,
            "fatigue_df": fatigue_df,
            "oof_fairness_df": fairness_df,
            "oof_meta": meta,
        },
        bundle_path,
        compress=3,
    )
    print(f"\n[SUCCESS] Saved:\n  -> {bundle_path}\n  -> {reports_dir / 'decision_curve_analysis.png'}\n  -> {reports_dir / 'ward_alert_fatigue.csv'}\n  -> {reports_dir / 'oof_fairness_audit.csv'}")


if __name__ == "__main__":
    main()