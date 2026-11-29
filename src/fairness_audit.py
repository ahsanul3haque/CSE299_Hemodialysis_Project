# ==============================================================================
# MODULE: src/fairness_audit.py
# OBJECTIVE: Subgroup Fairness & Clinical Equity Audit across Predictive Risk
#            (0.51 Clinical Safety & 0.57 Max-F1) and Prescriptive Counterfactuals
# ==============================================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)


def load_audit_bundles(
    tuned_path="models/tuned_models_bundle.pkl",
    cf_path="models/counterfactual_bundle.pkl",
):
    """Loads the Champion LightGBM bundle and Counterfactual prescription bundle."""
    if not os.path.exists(tuned_path) or not os.path.exists(cf_path):
        raise FileNotFoundError(
            "Missing required model bundles. Ensure 'models/tuned_models_bundle.pkl' "
            "and 'models/counterfactual_bundle.pkl' exist."
        )

    tuned_bundle = joblib.load(tuned_path)
    cf_bundle = joblib.load(cf_path)

    X_test = tuned_bundle["X_test"].copy()
    y_test = tuned_bundle["y_test"].copy()
    champ_data = tuned_bundle["models"]["LightGBM (Weighted)"]

    y_prob = np.asarray(champ_data["y_prob_test"])
    opt_f1_thresh = float(champ_data["opt_f1_threshold"])       # 0.57
    clinical_thresh = float(champ_data["clinical_threshold"])   # 0.51
    cf_df = cf_bundle["cf_df"].copy()

    return X_test, y_test, y_prob, opt_f1_thresh, clinical_thresh, cf_df


def build_clinical_subgroups(X_test):
    """
    Constructs clinically meaningful demographic and physiological strata:
      1. Patient Sex (observed binary/categorical encoding)
      2. Age Quartiles (Q1 Youngest -> Q4 Eldest)
      3. Interdialytic Fluid Overload Tertiles (Low, Moderate, High Relative Weight Gain)
    """
    strata = pd.DataFrame(index=X_test.index)

    # 1. Sex mapping
    sex_labels = {
        0: "Unspecified (0)",
        1: "Male (1)",
        2: "Female (2)",
    }
    strata["Patient Sex"] = X_test["Sex"].map(
        lambda v: sex_labels.get(int(v), f"Group ({int(v)})")
    )

    # 2. Age quartiles
    age_bins = pd.qcut(X_test["Age"], q=4, duplicates="drop")
    age_names = ["Q1 (Youngest)", "Q2 (Lower-Mid)",
                 "Q3 (Upper-Mid)", "Q4 (Eldest)"]
    strata["Age Cohort"] = age_bins.cat.rename_categories(
        age_names[: len(age_bins.cat.categories)]
    ).astype(str)

    # 3. Interdialytic Fluid Overload tertiles (Relative_Weight_Gain)
    rwg_bins = pd.qcut(X_test["Relative_Weight_Gain"], q=3, duplicates="drop")
    rwg_names = ["Low Fluid Gain",
                 "Moderate Fluid Gain", "High Fluid Overload"]
    strata["Fluid Overload Tier"] = rwg_bins.cat.rename_categories(
        rwg_names[: len(rwg_bins.cat.categories)]
    ).astype(str)

    return strata


def compute_subgroup_metrics(X_test, y_test, y_prob, opt_f1_thresh, clinical_thresh, cf_df):
    """
    Evaluates classification discrimination, threshold-specific sensitivity/false-alarm
    parity, and counterfactual rescue equity across every subgroup.
    """
    strata = build_clinical_subgroups(X_test)
    y_true_arr = np.asarray(y_test)

    # Map counterfactual rescue outcomes back to positional holdout indices (0..2727)
    cf_lookup = cf_df.set_index("Holdout_Row")[
        ["Rescued_Below_051", "Risk_Reduction", "Levers_Changed"]
    ].to_dict(orient="index")

    records = []
    for dimension in ["Patient Sex", "Age Cohort", "Fluid Overload Tier"]:
        for group_name in strata[dimension].unique():
            mask = (strata[dimension] == group_name).values
            pos_indices = np.where(mask)[0]

            yt = y_true_arr[mask]
            yp = y_prob[mask]

            pred_051 = (yp >= clinical_thresh).astype(int)
            pred_057 = (yp >= opt_f1_thresh).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                yt, pred_051, labels=[0, 1]).ravel()
            fpr_051 = fp / (fp + tn) if (fp + tn) > 0 else 0.0

            # Prescriptive equity across high-risk sessions in this subgroup
            flagged_rows = [p for p in pos_indices if p in cf_lookup]
            rescued_rows = [
                p for p in flagged_rows if bool(cf_lookup[p]["Rescued_Below_051"])
            ]
            avg_drop = (
                float(np.mean([cf_lookup[p]["Risk_Reduction"]
                      for p in flagged_rows]))
                if flagged_rows
                else 0.0
            )

            records.append({
                "Audit_Dimension": dimension,
                "Subgroup": group_name,
                "Sessions": int(len(yt)),
                "Actual_Crashes": int(yt.sum()),
                "Crash_Prevalence_Pct": float(yt.mean() * 100.0),
                "Recall_051_Pct": float(recall_score(yt, pred_051, zero_division=0) * 100.0),
                "Precision_051_Pct": float(precision_score(yt, pred_051, zero_division=0) * 100.0),
                "F1_051": float(f1_score(yt, pred_051, zero_division=0)),
                "False_Alarm_Rate_051_Pct": float(fpr_051 * 100.0),
                "Recall_057_Pct": float(recall_score(yt, pred_057, zero_division=0) * 100.0),
                "F1_057": float(f1_score(yt, pred_057, zero_division=0)),
                "ROC_AUC": float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan,
                "PR_AUC": float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan,
                "High_Risk_Flagged": int(len(flagged_rows)),
                "CF_Rescued_Count": int(len(rescued_rows)),
                "CF_Rescue_Rate_Pct": (
                    (len(rescued_rows) / len(flagged_rows)) *
                    100.0 if flagged_rows else 0.0
                ),
                "Avg_CF_Risk_Drop_Pct": avg_drop * 100.0,
            })

    audit_df = pd.DataFrame(records)

    # Compute disparity summary per audit dimension
    disparity_rows = []
    for dim, grp in audit_df.groupby("Audit_Dimension", sort=False):
        # Exclude tiny subgroups (< 30 sessions) from disparity bounds if any exist
        valid_grp = grp[grp["Sessions"] >= 30]
        rec_gap = valid_grp["Recall_051_Pct"].max(
        ) - valid_grp["Recall_051_Pct"].min()
        prauc_gap = valid_grp["PR_AUC"].max() - valid_grp["PR_AUC"].min()
        rescue_gap = valid_grp["CF_Rescue_Rate_Pct"].max(
        ) - valid_grp["CF_Rescue_Rate_Pct"].min()

        disparity_rows.append({
            "Audit_Dimension": dim,
            "Subgroups_Evaluated": int(len(valid_grp)),
            "Recall_051_Disparity_Pct": round(float(rec_gap), 2),
            "PR_AUC_Disparity": round(float(prauc_gap), 4),
            "CF_Rescue_Disparity_Pct": round(float(rescue_gap), 2),
            "Clinical_Safety_Floor_Met": bool((valid_grp["Recall_051_Pct"] >= 55.0).all()),
        })

    disparity_df = pd.DataFrame(disparity_rows)
    return audit_df, disparity_df


def generate_fairness_plots(audit_df):
    """Exports publication-grade subgroup fairness & rescue equity charts."""
    os.makedirs("visualizations", exist_ok=True)
    dimensions = ["Patient Sex", "Age Cohort", "Fluid Overload Tier"]

    # Plot 1: Predictive Recall (0.51) & PR-AUC Parity across Subgroups
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, dim in zip(axes, dimensions):
        sub = audit_df[(audit_df["Audit_Dimension"] == dim)
                       & (audit_df["Sessions"] >= 30)]
        x = np.arange(len(sub))
        w = 0.36

        b1 = ax.bar(
            x - w / 2,
            sub["Recall_051_Pct"],
            width=w,
            color="#2563eb",
            edgecolor="black",
            label="Recall @ 0.51 (%)",
        )
        b2 = ax.bar(
            x + w / 2,
            sub["PR_AUC"] * 100.0,
            width=w,
            color="#10b981",
            edgecolor="black",
            label="PR-AUC (x100)",
        )
        ax.axhline(65.0, color="#dc2626", linestyle="--",
                   linewidth=1.4, label="65% Recall Target")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2,
                    f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h +
                    1.2, f"{h:.1f}", ha="center", fontsize=8.5)

        ax.set_title(dim, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Subgroup"], rotation=15,
                           ha="right", fontsize=9.5)
        ax.set_ylim(0, 95)
        ax.grid(axis="y", alpha=0.25)
        if ax == axes[0]:
            ax.set_ylabel("Percentage / Scaled Score")
            ax.legend(loc="upper right", fontsize=8)

    plt.suptitle(
        "Subgroup Predictive Fairness Audit — Sensitivity & PR-AUC Across Patient Strata",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig("visualizations/fairness_subgroup_recall_prauc.png",
                dpi=300, bbox_inches="tight")
    plt.close("all")

    # Plot 2: Counterfactual Rescue Equity across Subgroups
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    for ax, dim in zip(axes, dimensions):
        sub = audit_df[(audit_df["Audit_Dimension"] == dim)
                       & (audit_df["Sessions"] >= 30)]
        bars = ax.bar(
            sub["Subgroup"],
            sub["CF_Rescue_Rate_Pct"],
            color="#7c3aed",
            edgecolor="black",
            width=0.52,
        )
        ax.axhline(51.91, color="#111827", linestyle="--",
                   linewidth=1.4, label="Cohort Mean (51.9%)")

        for bar, (_, row) in zip(bars, sub.iterrows()):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.1f}%\n({int(row['CF_Rescued_Count'])}/{int(row['High_Risk_Flagged'])})",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_title(dim, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)
        ax.set_ylim(0, 88)
        ax.grid(axis="y", alpha=0.25)
        if ax == axes[0]:
            ax.set_ylabel("Counterfactual Rescue Rate (%)")
            ax.legend(loc="upper right", fontsize=8.5)

    plt.suptitle(
        "Prescriptive Equity Audit — Counterfactual Machine Rescue Rate (< 0.51) by Subgroup",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig("visualizations/fairness_counterfactual_rescue.png",
                dpi=300, bbox_inches="tight")
    plt.close("all")


def run_fairness_audit():
    print("=====================================================================")
    print("SUBGROUP FAIRNESS & CLINICAL EQUITY AUDIT PIPELINE")
    print("=====================================================================\n")

    X_test, y_test, y_prob, opt_f1_thresh, clinical_thresh, cf_df = load_audit_bundles()
    audit_df, disparity_df = compute_subgroup_metrics(
        X_test, y_test, y_prob, opt_f1_thresh, clinical_thresh, cf_df
    )

    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    audit_df.to_csv("data/fairness_audit_summary.csv", index=False)
    generate_fairness_plots(audit_df)

    fairness_bundle = {
        "audit_df": audit_df,
        "disparity_df": disparity_df,
        "clinical_threshold": clinical_thresh,
        "opt_f1_threshold": opt_f1_thresh,
    }
    joblib.dump(fairness_bundle, "models/fairness_bundle.pkl", compress=3)

    print("SUBGROUP PERFORMANCE & RESCUE EQUITY TABLE:")
    print(
        audit_df[
            [
                "Audit_Dimension",
                "Subgroup",
                "Sessions",
                "Crash_Prevalence_Pct",
                "Recall_051_Pct",
                "PR_AUC",
                "CF_Rescue_Rate_Pct",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print("\nPARITY DISPARITY SUMMARY:")
    print(disparity_df.to_string(index=False))

    print("\n[SUCCESS] Exported:")
    print("  -> data/fairness_audit_summary.csv")
    print("  -> models/fairness_bundle.pkl")
    print("  -> visualizations/fairness_subgroup_recall_prauc.png")
    print("  -> visualizations/fairness_counterfactual_rescue.png")


if __name__ == "__main__":
    run_fairness_audit()
