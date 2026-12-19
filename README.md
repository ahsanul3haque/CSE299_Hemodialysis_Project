# Proactive Risk Assessment and Counterfactual Recommendation for Hemodialysis Patients

[![Clinical Pipeline CI](https://github.com/ahsanul3haque/CSE299_Hemodialysis_Project/actions/workflows/ci.yml/badge.svg)](https://github.com/ahsanul3haque/CSE299_Hemodialysis_Project/actions/workflows/ci.yml)

**Course:** CSE299 — Junior Design Project (Section 11)  
**Faculty Initial:** MUO  
**Team Members:** Ahsanul Haque (ID: `2411830642`) | Syed Amin Hossain (ID: `2414265042`)

---

## Overview

Intradialytic Hypotension (IDH) is a frequent, high-risk complication during hemodialysis where rapid drops in blood pressure can cause cramping, nausea, organ ischemia, and loss of consciousness. Standard clinical workflows react after alarms sound; this **Clinical Decision Support System (CDSS)** forecasts Hour-0 IDH risk before symptoms develop, explains individual predictions with live TreeSHAP, enforces physiological and out-of-distribution (OOD) safety guardrails, and prescribes minimal, constrained dialysis-machine adjustments to move high-risk sessions back below the safety threshold.

---

## End-to-End Architecture

```text
Hour-0 Raw Patient Vitals & Machine Settings (18 features)
   │
   ├─► Pydantic Schema & Physiological Bounds Validation + 1st–99th pct OOD Caution Checks
   ├─► Feature Engineering Pipeline (Pulse Pressure, MAP, RWG, Shock Index, Interactions)
   ├─► Tuned Weighted LightGBM Champion (models/champion_inference_pipeline.joblib)
   │      ├─► Leak-Free 5-Fold OOF Age-Stratified Cutoffs (Q1: 0.31 | Q2: 0.47 | Q3: 0.39 | Q4: 0.37)
   │      └─► High-Risk Escalation Cutoff (≥ 0.53)
   ├─► Live TreeSHAP Local & Cohort Explainability
   ├─► 1→2→3 Lever Constrained Counterfactual Prescription Engine (6 machine dials)
   ├─► Audits: Calibration & Bootstrap CIs • DCA • Alert-Fatigue • Monotonicity Benchmark
   └─► Production Streamlit CDSS (app.py) + Printable Bedside & Ward PDF Order Sheets
```

---

## Key Validation Results (2,728 Unseen Holdout Sessions)

| Metric | Point Estimate | 95% Stratified Bootstrap CI (1,000 iters) | Notes |
| :--- | :---: | :---: | :--- |
| **ROC-AUC** | `0.8118` | `[0.7896, 0.8314]` | Std Err `0.0107` |
| **PR-AUC** | `0.5984` | `[0.5602, 0.6359]` | Std Err `0.0188` |
| **Recall @ Safety (`0.47`)** | `0.6529` | `[0.6133, 0.6942]` | Clears 65% clinical floor |
| **Precision @ Safety (`0.47`)** | `0.4973` | `[0.4691, 0.5282]` | Std Err `0.0147` |
| **F1 @ Max-F1 (`0.53`)** | `0.5719` | `[0.5406, 0.6046]` | `9.8` false alarms / 100 sessions |
| **Brier Score** | `0.1417` | — | Beats `0.1623` prevalence baseline |
| **10-Bin ECE** | `0.1333` | — | Reflects safety-first class weighting |
| **Counterfactual Rescue Rate** | `53.7%` | — | Across flagged holdout sessions |
| **Monotone Shadow Model** | `0.8083` AUROC | — | Cuts classifier-space violations `97.94% → 0.00%` |

### Leak-Free 5-Fold OOF Age-Stratified Equity Audit

Training quartile boundaries (`59 / 70 / 79` yrs) and thresholds were tuned strictly inside 5-fold training CV with no holdout leakage:

| Age Quartile | Uniform (`0.47`) Recall | Leak-Free OOF Cutoff | OOF Holdout Recall |
| :--- | :---: | :---: | :---: |
| **Q1 (≤59 yrs)** | `55.08%` | `0.31` | **`70.34%`** |
| **Q2 (60–70 yrs)** | `73.58%` | `0.47` | **`73.58%`** |
| **Q3 (71–79 yrs)** | `70.32%` | `0.39` | **`74.84%`** |
| **Q4 (>79 yrs)** | `52.22%` | `0.37` | **`68.89%`** |

*Age-cohort recall disparity drops from **`21.35%` to `5.95%`**, with all four quartiles exceeding the `65%` clinical safety floor.*

---

## Dashboard Capabilities (`app.py`)

* **Tab 1 — Live Bedside Intake:** 2-column bedside monitor in raw clinical units, non-blocking OOD extreme-vital warnings, unified 3-way threshold policy selector (Uniform / Leak-Free OOF Quartiles / Smooth OOF Age Curve), step-by-step AI prescription checklist, Live TreeSHAP, simulated 4-hour KDOQI BP trajectory, 2D risk contour map (Temp vs. Blood Flow), printable **PDF Order Sheet** + `.txt` handoff exports, and a live **Shift Session Log** with CSV export.
* **Tab 2 — Batch Ward Screening:** Morning-shift CSV upload or built-in 6-patient ward demo, vectorized risk sorting, shift-level **OOD Distribution-Shift Audit**, shift-wide AI intervention orders, per-patient SHAP drill-down, and printable **Shift Order Sheet (.pdf)** + `.txt` / `.csv` triage exports.
* **Tab 3 — Holdout Counterfactual Simulator:** Archetype presets and holdout session search with 6 interactive dialysis-machine levers and live baseline-vs-simulated risk comparison.
* **Tab 4 — Cohort Analytics, Calibration & Fairness:** Interactive threshold trade-off simulator (`0.30–0.70`), subgroup equity audit dynamically synced with the sidebar policy, 10-bin reliability curve, bootstrap CI table, global SHAP drivers, and lever leaderboard.
* **Tab 5 — Clinical Utility, OOF Fairness & Monotonicity:** Interactive Decision Curve Analysis (DCA), ward alert-fatigue workload per 100 sessions, leak-free vs. leaky OOF fairness comparison, and live interactive **Champion vs. Monotone-Constrained LightGBM** partial dependence overlays.

---

## Quickstart

### 1. Local Setup (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. Automated Clinical Guardrail Tests (`pytest`)
```bash
pytest -v
```
Runs **19 automated checks** verifying Pydantic bounds, inference consistency and latency, counterfactual immutability and operating limits, SHAP additivity, calibration and bootstrap bounds, age-equity mitigation, OOD tail warnings, DCA net benefit, leak-free OOF policies, monotonicity benchmark integrity, live monotone estimator inference, and both bedside & ward PDF order-sheet generators.

---

## Repository Layout

```text
├── app.py                        # Final unified 5-tab Streamlit CDSS
├── src/
│   ├── models/inference.py       # InferenceEngine + Pydantic + OOD checks
│   ├── pdf_report.py             # Bedside & Ward Shift PDF order-sheet generators
│   ├── build_ood_bounds.py       # 1st–99th percentile training envelope builder
│   ├── calibration_audit.py      # Brier, ECE, bootstrap CIs & age mitigation
│   ├── clinical_utility_and_fairness_audit.py  # DCA, alert-fatigue & OOF fairness
│   ├── monotonicity_benchmark.py # Champion vs. monotone LightGBM stress test
│   └── ...                       # Ingestion, FE, tuning, SHAP & counterfactuals
├── models/                       # Serialized pipeline & audit bundles (.joblib/.pkl/.json)
├── reports/                      # Saved DCA & monotonicity comparison figures/tables
├── tests/test_clinical_pipeline.py  # 19 automated clinical guardrail tests
├── archive/prototypes/           # Historical UI iterations (app_v1.py – app_v7.py)
├── docs/                         # Technical reports, data dictionary & weekly updates
├── .streamlit/config.toml        # Clinical blue UI theme
├── .github/workflows/ci.yml      # GitHub Actions CI (main, Ahsanul, Amin)
└── requirements.txt              # Python dependencies
```

---

## Dataset & References

* **Dataset:** Gomez-Pulido, Juan A. (2021), *"Dialysis database: sessions with valid data of clinical parameters"*, Mendeley Data, V1 — 98,015 sessions across 758 patients (`D_Hipotension`: SBP drop ≥ 20 mmHg, MAP decrease ≥ 10 mmHg with symptoms, or nadir SBP < 90 mmHg requiring intervention). [https://data.mendeley.com/datasets/7kmtsmsgfw/1](https://data.mendeley.com/datasets/7kmtsmsgfw/1)
* **Clinical Methodology:** Mendoza-Pitti, L., et al. (2022). *"Machine-Learning Model to Predict the Intradialytic Hypotension Based on Clinical-Analytical Data."*

> **Disclaimer:** This system is an academic clinical decision-support prototype intended solely for research and educational demonstration. All clinical decisions require review and confirmation by a qualified attending nephrologist.
