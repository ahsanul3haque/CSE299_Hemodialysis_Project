# Week 7 Technical Report: Subgroup Fairness Audit, Automated Clinical Safety Guardrails, and CDSS v3

## 1. Executive Summary
Following the integration of Track A's end-to-end `InferenceEngine` and 26-feature preprocessing pipeline (`models/champion_inference_pipeline.joblib`), Week 7 focused on **clinical equity auditing**, **automated safety verification**, and **unified Clinical Decision Support System (CDSS v3)** deployment across all **2,728 unseen holdout hemodialysis sessions**.

1. **Unified Champion Calibration:** Synchronized the production `InferenceEngine` and holdout evaluation bundles around **Tuned Class-Weighted LightGBM** (`ROC-AUC = 0.8169`, `PR-AUC = 0.5871`) with unified operational thresholds: **Clinical Safety Cutoff (`t = 0.47`, `69.06%` Recall)** and **Balanced Max-F1 Cutoff (`t = 0.53`, `0.5607` F1)**.
2. **Subgroup Fairness & Prescriptive Equity Audit (`src/fairness_audit.py`):** Audited predictive sensitivity, PR-AUC, false alarm rates, and counterfactual machine rescue rates across **Patient Sex**, **Age Quartiles**, and **Interdialytic Fluid Overload Tiers**.
3. **Automated Clinical Guardrail Suite (`tests/test_clinical_pipeline.py`):** Implemented and passed **8 automated `pytest` verification tests** enforcing physiological input constraints, zero mutation of all 20 immutable patient features across all `730` counterfactual prescriptions, hospital operating bounds, exact TreeSHAP additivity, and `< 50 ms` inference latency.
4. **Version-Preserved CDSS v3 (`app_v3.py` / `app.py`):** Preserved prior milestones (`app_v1.py` and `app_v2.py`), resolved Tab 1/Tab 2 runtime defects, and added **Tab 4: Cohort Analytics & Fairness Audit**.

---

## 2. Subgroup Predictive & Prescriptive Equity Results

Across the `2,728` holdout sessions, `730` sessions were flagged at or above the `0.47` Clinical Safety Cutoff, and **`392 / 730` (`53.70%`)** were rescued safely below `0.47` using an average of **`1.51` dialysis machine adjustments per patient**.

### 2.1 Detailed Subgroup Performance Table (`t = 0.47` Safety Cutoff)

| Audit Dimension | Subgroup | Sessions | Crash Rate | Recall @ 0.47 | PR-AUC | High-Risk Flagged | CF Rescued | CF Rescue Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Patient Sex** | `Female (2)` | 714 | 22.97% | **63.41%** | **0.66** | 194 | 101 | **52.06%** |
| **Patient Sex** | `Male (1)` | 2,014 | 19.46% | **66.07%** | **0.56** | 536 | 291 | **54.29%** |
| **Age Cohort** | `Q1 (Youngest)` | 686 | 16.03% | **58.18%** | **0.54** | 124 | 82 | **66.13%** |
| **Age Cohort** | `Q2 (Lower-Mid)` | 785 | 25.61% | **71.14%** | **0.71** | 241 | 104 | **43.15%** |
| **Age Cohort** | `Q3 (Upper-Mid)` | 739 | 20.97% | **70.32%** | **0.53** | 200 | 107 | **53.50%** |
| **Age Cohort** | `Q4 (Eldest)` | 518 | 17.37% | **52.22%** | **0.51** | 165 | 105 | **63.48%** |
| **Fluid Overload Tier** | `Low Fluid Gain` | 910 | 15.71% | **56.64%** | **0.56** | 156 | 91 | **58.33%** |
| **Fluid Overload Tier** | `Moderate Fluid Gain` | 909 | 23.65% | **66.51%** | **0.63** | 258 | 128 | **49.61%** |
| **Fluid Overload Tier** | `High Fluid Overload` | 909 | 21.78% | **70.20%** | **0.60** | 316 | 173 | **54.75%** |

### 2.2 Parity Disparity Summary

| Audit Dimension | Subgroups Evaluated | Recall Disparity | PR-AUC Disparity | CF Rescue Disparity | Safety Floor Met |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Patient Sex** | 2 | **2.66%** | **0.0955** | **2.23%** | `True` |
| **Age Cohort** | 4 | **18.92%** | **0.2043** | **22.98%** | `False` |
| **Fluid Overload Tier** | 3 | **13.56%** | **0.0725** | **8.72%** | `True` |

### 2.3 Key Clinical Equity Insights
* **Strong Sex Equity (`2.66%` Recall Gap):** Female and Male patients achieve nearly identical early-warning sensitivity (`63.41%` vs. `66.07%`) and counterfactual rescue rates (`52.06%` vs. `54.29%`), with Female sessions achieving higher overall PR-AUC (`0.66` vs. `0.56`).
* **High Fluid-Overload Protection (`70.20%` Recall):** Patients entering dialysis with the highest interdialytic weight gain (`High Fluid Overload`) receive the highest sensitivity (`70.20%`) and `54.75%` machine rescue rate.
* **Elderly Cohort Sensitivity Gap (`Q4` at `52.22%` Recall):** While `63.48%` of flagged eldest patients (`Q4`) are successfully rescued by machine adjustments, baseline detection sensitivity drops to `52.22%` because elderly patients often crash from lower pre-dialysis blood pressures with blunted autonomic heart-rate compensation. In clinical deployment, this motivates **age-stratified alert thresholds** (lowering the safety cutoff slightly for `Q4` elderly patients).

---

## 3. Automated Clinical Safety Verification (`pytest`)
All 8 automated tests in `tests/test_clinical_pipeline.py` pass:
1. **Physiological BP Guardrail:** Blocks impossible vitals where `Systolic_BP <= Diastolic_BP`.
2. **Clinical Bounds Guardrail:** Rejects out-of-range dialysate temperatures and invalid ages.
3. **Single vs. Batch Consistency:** Verifies identical risk probabilities and risk tiers across single and vectorized batch inference.
4. **Real-Time Latency SLA:** Confirms single-patient bedside inference executes well below `50 ms`.
5. **Counterfactual Zero-Mutation Guarantee:** Verifies all `20` immutable patient baselines remain unchanged (`< 1e-6` tolerance) across all `730` prescriptions.
6. **Empirical Hospital Bounds:** Verifies every modified machine setting across all `6` actionable levers stays strictly within observed 5th–95th percentile operating limits.
7. **Exact TreeSHAP Additivity:** Confirms base log-odds plus feature attributions reconstruct raw LightGBM margin outputs within `< 1e-5`.
8. **Fairness Cohort Completeness:** Verifies every audit dimension accounts for all `2,728` holdout sessions.