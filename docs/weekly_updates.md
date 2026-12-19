# CSE299 Weekly Updates

## Week 1
**Date:** October 5, 2026

**Status:** Complete

**Update Summary:**
For Week 1, our primary goal was establishing a medically defensible foundation and our software architecture. We successfully sourced a 2021 peer-reviewed clinical dataset from Mendeley Data containing over 97,000 real hemodialysis sessions. Rather than using synthetic data or guessing, we documented the exact clinical blood-pressure thresholds the medical researchers used to define intradialytic hypotension, ensuring our ground truth is medically sound.

On the engineering side, we initialized our GitHub repository, configured our data privacy settings, and wrote a Python ingestion pipeline using Pandas. Running this script validated the schema and gave us three critical insights for next week: our target variable has a moderate 67-to-33 class imbalance, the clinical features are labeled in Spanish, and the temperature column is 100% empty. We are now perfectly positioned to build our data cleaning and preprocessing pipeline for Week 2.

---

## Week 2
**Date:** October 12, 2026

**Status:** Complete

**Update Summary:**
For Week 2, our primary objective was performing complete Exploratory Data Analysis (EDA) on `dataset_10.csv` (13,637 total sessions), refining our automated data ingestion pipeline, and conducting a strict data leakage audit ahead of Week 3 model training.

On the data engineering side, we updated `src/ingest_data.py` to handle target binarization properly by converting Spanish string labels (`NO` / `SI`) to binary integers (`0` for Stable, `1` for IDH Crash) with string sanitization. We expanded the pipeline feature-dropping logic to eliminate post-session leakable attributes (hours 1–5 vats/volumes, post-treatment weight) as well as constant, zero-variance features (`Technique`, `Bicarbonate_Conductivity`), resolving division-by-zero `NaN` correlation artifacts.

On the analysis side, we developed `exploratory_data_analysis.ipynb` across four structured cells:
1. **Environment Setup & Data Loading:** Confirmed 13,637 session rows with zero missing values and `MinMaxScaler` normalization within `[0.0, 1.0]`.
2. **Bivariate EDA & Class Imbalance:** Analyzed the target class imbalance (~79.6% Stable vs. ~20.4% IDH Crash) and observed higher pre-dialysis Systolic BP in crash sessions.
3. **Multivariate EDA & Pairplots:** Verified Winsorization outlier capping and identified significant multidimensional spatial overlap between classes, justifying non-linear ML models (e.g., Random Forest, XGBoost).
4. **Correlation Heatmap & Leakage Audit:** Audited all feature correlations, confirming a 100% leak-proof pipeline with a maximum target correlation of `+0.27` (pre-dialysis Systolic BP).

Finally, all findings were documented in `docs/eda_report.md`, establishing a clean foundation for baseline model building in Week 3.

---

## Week 3
**Date:** October 26, 2026

**Status:** Complete

**Update Summary:**
For Week 3, our primary objective was maximizing experimental work volume and transitioning from exploratory analysis to modular machine learning modeling. Building upon our clean preprocessing pipeline from Week 2, we established a two-layer architecture separating heavy cross-validation model training from notebook visual diagnostics.

On the feature engineering side, we developed `src/feature_engineering.py` to inject clinical domain knowledge into the pipeline. Prior to `MinMaxScaler` normalization, we mathematically engineered 5 hemodynamic and fluid strain interaction features: Pulse Pressure ($PP$), Mean Arterial Pressure ($MAP$), Shock Index ($SI$), Relative Weight Gain ($RWG$), and Ultrafiltration Strain Proxy ($UFR$). Feature importance analysis later confirmed that 4 of these engineered variables rank among the top 9 most decisive predictors for Random Forest.

To address the ~80/20 class imbalance (79.61% stable sessions vs. 20.39% IDH crash sessions), we built `src/train_baseline.py`—an automated benchmarking engine executing a **$6 \times 3$ model matrix (18 distinct configurations)** across **5-Fold Stratified Cross-Validation (90 total model fits)**. We evaluated 6 algorithms (Dummy, Logistic Regression, Gaussian Naive Bayes, Decision Tree, Random Forest, and XGBoost) across 3 imbalance strategies (Unadjusted, Class-Weighted cost-sensitive penalization, and strictly in-fold SMOTE). **Random Forest (SMOTE)** achieved the #1 overall F1-Score (`0.4957`) and ROC-AUC (`0.7915`), **XGBoost (Class-Weighted)** ranked #2 (`0.4938` F1-Score, `50.67%` Recall), and **Random Forest (Class-Weighted)** ranked #3 (`0.4915` F1-Score, `0.5320` PR-AUC).

On the analytical side, we constructed `notebooks/baseline_modeling.ipynb` across four visual execution cells:
1. **Benchmark Leaderboard:** Ranks all 18 configurations by F1-Score to prioritize crash detection over misleading majority-class accuracy.
2. **Strategy Impact Bar Charts:** Grouped bar charts proving that unadjusted models fail with low sensitivity (16%–34% Recall), whereas Class-Weighting and SMOTE elevate crash recall into the 44%–66% range.
3. **Overlay ROC & Precision-Recall Curves:** Evaluated models on an 80/20 stratified holdout split (2,728 sessions), demonstrating that Random Forest (Weighted), Random Forest (SMOTE), and XGBoost (Weighted) achieve ROC-AUCs of 0.811, 0.805, and 0.793, alongside PR-AUCs of 0.576, 0.548, and 0.537—nearly triple the 0.204 baseline prevalence.
4. **Confusion Matrices & Feature Importances:** Compared exact patient classification counts across our top 3 ensemble models (`265` crashes caught by Weighted RF, `276` by SMOTE RF, and `302` by Weighted XGBoost) and verified that engineered hemodynamic ratios directly drive ensemble split decisions.

All methodology, equations, and full 18-experiment tables were documented in `docs/baseline_report.md`, setting up our top tree ensembles for hyperparameter tuning and SHAP explainability in Week 4.

---

## Week 4
**Date:** November 2, 2026

**Status:** Complete

**Update Summary:**
In Week 4, our primary objective was transitioning our pipeline from untuned baseline benchmarking to systematically optimized, clinically calibrated production models and selecting our single Champion Architecture for downstream Explainable AI (XAI) and Counterfactual deployment.

First, fulfilling our CSE299 project proposal roadmap, we expanded our gradient boosting framework by integrating **LightGBM (`LGBMClassifier`)** alongside our top Week 3 contenders: **Random Forest (Class-Weighted)**, **Random Forest (SMOTE)**, and **XGBoost (Class-Weighted)**. This allowed us to benchmark leaf-wise histogram decision tree splitting against depth-wise gradient boosting and bootstrap aggregation.

Second, we engineered `src/tune_models.py` to execute **5-Fold Stratified `RandomizedSearchCV` (`15 candidate iterations × 5 folds = 75 fits per model`, totaling 300 cross-validation fits)** optimizing specifically for F1-Score on the 80% training split (10,909 sessions). To guarantee zero validation data leakage during hyperparameter tuning, `Random Forest (SMOTE)` was wrapped inside an `imblearn.pipeline.Pipeline` so synthetic minority oversampling occurred strictly inside the 4 training folds of every split. Hyperparameter optimization produced major structural improvements across all architectures:
- **Random Forest Regularization:** Capping previously unconstrained tree depth (`max_depth=16` for Weighted, `15` for SMOTE) and enforcing minimum leaf populations (`min_samples_leaf=4` and `2`) eliminated majority-class overfitting, surging default-threshold holdout Recall from `48.74%` to `60.61%` (+11.87%) and pushing ROC-AUC to a project-high `0.8158`.
- **Gradient Boosting Shrinkage & Subsampling:** Reducing `learning_rate` from default `0.30` down to `0.03` and restricting feature subsampling (`colsample_bytree=0.8`) prevented `Systolic_BP` from monopolizing early splits, elevating **XGBoost PR-AUC from `0.5369` to `0.5981` (+6.12%)** and propelling **Tuned LightGBM (Weighted)** to the highest overall **PR-AUC (`0.6008`)** and **F1-Score (`0.5717`)** in the study.

Third, recognizing that the default `0.50` probability cutoff is suboptimal for asymmetric medical risk, we performed continuous probability threshold sweeps (`t = 0.20` to `0.80`, step `0.01`) to calibrate two distinct clinical operating modes for each tuned model:
1. **Max-F1 Operating Point:** Maximizes balanced Precision and Recall (where Tuned LightGBM at `t = 0.57` caught `327/556` crashes with only `261` false alarms—achieving our project's highest F1-Score and cutting 110 false alarms compared to untuned baseline).
2. **Clinical Safety Operating Point ($\ge 65\%$ Recall):** Prioritizes patient safety by minimizing missed hypotensive collapses, intentionally accepting a ~1:1 false-to-true alarm ratio (`46.6%–49.5%` Precision) to rescue high-risk patients.

Fourth, we constructed a 4-cell visual diagnostic notebook (`notebooks/hyperparameter_tuning.ipynb`) featuring a 16-stage progression leaderboard, grouped stage bar charts, continuous Precision-Recall-F1 threshold sweep curves, and holdout confusion matrices (evaluated on 2,728 unseen test sessions: 2,172 Stable, 556 IDH Crash).

Finally, based on its #1 ranking in both PR-AUC and F1-Score alongside its dual-threshold flexibility, we selected **Tuned Class-Weighted LightGBM** as our primary Champion Model, serializing all tuned estimators, probability arrays, and threshold metadata into `models/tuned_models_bundle.pkl` and documenting all findings in `docs/tuning_report.md`.

---

## Week 5
**Date:** November 16, 2026

**Status:** Complete

**Update Summary:**
In Week 5, we transitioned from predictive model optimization to Explainable AI (XAI) by opening up our Champion **Tuned Class-Weighted LightGBM** model using **SHAP (SHapley Additive exPlanations)** across all `2,728` unseen holdout hemodialysis sessions.

First, we engineered `src/explainability.py` to initialize `shap.TreeExplainer` on the serialized Champion LightGBM estimator from `models/tuned_models_bundle.pkl`. We computed exact Shapley values in log-odds margin space with `check_additivity=True`, mathematically verifying that base log-odds plus feature attributions reconstruct exact model probabilities across every holdout session.

Second, we generated global feature attribution rankings (`data/shap_feature_importance.csv`, `visualizations/shap_global_bar.png`, and `visualizations/shap_global_beeswarm.png`). Ranking predictors by $\text{mean}(|\phi_j|)$ confirmed strong clinical alignment: `Systolic_BP` ranked #1, followed immediately by our Phase 1 engineered hemodynamic features **`Relative_Weight_Gain`** and **`Pulse_Pressure`**, alongside `Age`, `Dry_Weight`, `Transmembrane_Pressure`, and `Mean_Arterial_Pressure`.

Third, we conducted local patient-level diagnostics by generating individualized SHAP Waterfall plots (`visualizations/shap_waterfall_*.png`) for four clinical archetypes (High-Confidence Caught Crash `TP`, Clinical Safety Rescued Crash `TP`, False Alarm `FP`, and Hemodynamically Stable `TN`), demonstrating real patients saved specifically because our calibrated Clinical Safety Threshold sits below the Max-F1 cutoff.

Fourth, we generated a 2x2 SHAP Dependence & Interaction grid (`visualizations/shap_dependence_interactions.png`) uncovering sharp non-linear risk thresholds and defined the actionable vs. immutable feature constraints for Week 6. Finally, we serialized the full `shap.Explanation` object and archetype metadata into `models/shap_bundle.pkl`, built `notebooks/shap_explainability.ipynb`, and documented all findings in `docs/shap_report.md`.

---

## Week 6
**Date:** November 23, 2026

**Status:** Complete

**Update Summary:**
In Week 6, we extended our Explainable AI pipeline into **Prescriptive AI** by engineering a **Constrained Counterfactual "What-If" Intervention Engine** (`src/counterfactuals.py` and `notebooks/counterfactual_analysis.ipynb`) built on our Champion **Tuned Class-Weighted LightGBM** model.

To ensure medical realism, we partitioned clinical variables into **immutable patient baselines** (such as `Age`, `Dry_Weight`, `Pre_Weight`, and baseline blood pressures) and **6 actionable bedside dialysis levers** (`Dialysate_Temperature`, `Transmembrane_Pressure`, `Dialysate_Bath`, `Dialysate_Flow`, `Blood_Flow`, and `Dialysate_Conductivity`), bounding candidate adjustments strictly within empirical 5th–95th percentile hospital operating limits. Using a hierarchical sparsity search (testing 1-lever changes before escalating to 2- and 3-lever combinations), we evaluated every high-risk holdout session (`734` sessions in the 23-feature model, `730` sessions in the 26-feature interaction model).

Across the flagged sessions, the optimizer rescued **over 51.9%–53.7% of predicted crashes** safely below the clinical safety threshold using an average of just **`1.41–1.51` machine dial adjustments per patient**. All prescriptive tables and model artifacts were exported to `data/counterfactual_prescriptions.csv`, `data/counterfactual_lever_summary.csv`, `models/counterfactual_bundle.pkl`, and `docs/counterfactual_report.md`.

In addition, we built and launched **Interactive Clinical Decision Support Prototype v1** (`app_v1.py`) using Streamlit, enabling clinicians to toggle between the Clinical Safety and Max-F1 cutoffs, inspect locked patient baselines, auto-apply AI counterfactual prescriptions with one click, and manually simulate real-time crash risk changes across all 6 actionable dialysis machine dials.

---

## Week 7
**Date:** November 30, 2026

**Status:** Complete

**Update Summary:**
In Week 7, we unified Track A's end-to-end production `InferenceEngine` (`models/champion_inference_pipeline.joblib`, 26-feature schema with SHAP interaction terms) with Track B's explainability, prescriptive counterfactual, and clinical equity pipelines.

1. **Unified Champion Calibration:** Synchronized the production `InferenceEngine` and holdout evaluation bundles around **Tuned Class-Weighted LightGBM** (`ROC-AUC = 0.8169`, `PR-AUC = 0.5871`) with consistent operational cutoffs across every tab: **Clinical Safety Cutoff (`0.47`, `69.06%` Recall)** and **Balanced Max-F1 Cutoff (`0.53`, `0.5607` F1)**.
2. **Subgroup Fairness & Clinical Equity Audit (`src/fairness_audit.py`):** Evaluated predictive sensitivity, PR-AUC, false alarm rates, and counterfactual machine rescue rates across **Patient Sex** (`2.66%` Recall disparity; `63.41%` Female vs. `66.07%` Male sensitivity), **Fluid Overload Tiers** (`70.20%` Recall for high fluid overload patients), and **Age Quartiles** (uncovering a `52.22%` sensitivity floor in the eldest `Q4` quartile due to lower baseline blood pressures, motivating age-stratified threshold calibration). Exported `data/fairness_audit_summary.csv`, `models/fairness_bundle.pkl`, `visualizations/fairness_*.png`, and `docs/fairness_report.md`.
3. **Automated Clinical Safety Guardrails (`tests/test_clinical_pipeline.py`):** Built and passed **8 automated `pytest` tests** verifying Pydantic vital-sign validation (`Systolic_BP > Diastolic_BP`), single-vs-batch inference parity, `< 50 ms` bedside inference latency SLA, zero mutation of all `20` immutable patient baselines across all `730` counterfactual prescriptions, 5th–95th percentile operating bounds on all `6` dials, exact TreeSHAP additivity, and complete subgroup audit coverage.
4. **CDSS v3 Deployment (`app_v3.py` / `app.py`):** Preserved prior UI milestones (`app_v1.py` and `app_v2.py`), resolved Tab 1/Tab 2 runtime defects (`NameError` in gauge rendering and duplicate CSV export IDs), added one-click prescription application and built-in ward shift demo screening, and integrated **Tab 4: Cohort Analytics & Fairness Audit**.

## Week 8
**Date:** November 30, 2026

**Status:** Complete

**Update Summary:**
1. **Probability Calibration & Statistical Confidence (`src/calibration_audit.py`):**
   - Evaluated probability reliability across all **2,728 unseen holdout sessions**, achieving a **Brier Score of `0.1417`** (beating the `0.1623` naive prevalence baseline) and **10-bin ECE of `0.1333`**.
   - Computed **1,000-iteration stratified bootstrap 95% confidence intervals** for Champion `LightGBM (Weighted)`:
     - **ROC-AUC:** `0.8118` (`95% CI: [0.7896, 0.8314]`)
     - **PR-AUC:** `0.5984` (`95% CI: [0.5602, 0.6359]`)
     - **Recall @ Safety (`0.47`):** `0.6529` (`95% CI: [0.6133, 0.6942]`)
     - **Precision @ Safety (`0.47`):** `0.4973` (`95% CI: [0.4691, 0.5282]`)
     - **F1 @ Max-F1 (`0.53`):** `0.5719` (`95% CI: [0.5406, 0.6046]`)
   - Exported `models/calibration_bundle.pkl`, `data/calibration_bootstrap_ci.csv`, and `data/age_mitigation_comparison.csv`.

2. **Full-Quartile Age-Stratified Fairness Mitigation:**
   - Resolved the demographic sensitivity gaps uncovered in Week 7 by calibrating group-specific clinical safety cutoffs for the two under-detected age strata while keeping already-compliant middle quartiles (`Q2`, `Q3`) at `0.47`:
     - **`Q1 (Youngest, Age ≤ 55)`:** Cutoff `0.40` lifts Recall from **`58.18%` → `65.45%` (`+7.27%`)** at `14.76%` FPR.
     - **`Q4 (Eldest, Age ≥ 75)`:** Cutoff `0.39` lifts Recall from **`52.22%` → `66.67%` (`+14.44%`)** at `26.40%` FPR.
   - Reduced **Age Cohort Recall Disparity from `18.92%` down to `5.69%`**, bringing all 4 age quartiles above the `65%` clinical safety floor.
   - Documented clinical rationale for retaining uniform cutoffs on `Fluid Overload Tier` (physiological acuity factor rather than a protected demographic trait; preserves `70.20%` sensitivity on High Fluid Overload while preventing nurse alarm fatigue in Low Fluid Gain sessions).

3. **Visual Diagnostic Notebook (`notebooks/fairness_audit.ipynb`):**
   - Built a 4-cell diagnostic notebook matching the project's compute/visualization separation pattern, rendering ordered subgroup parity plots, counterfactual rescue equity charts, the 10-bin reliability diagram, and before-vs.-after age mitigation comparisons (`visualizations/fairness_subgroup_recall_prauc.png`, `visualizations/fairness_counterfactual_rescue.png`, `visualizations/calibration_and_age_mitigation.png`).

4. **CDSS v4 Production Dashboard (`app_v4.py` synced to `app.py`):**
   - **Sidebar Policy Control:** Added live **Age-Stratified Safety Policy** toggle (`Q1: 0.40`, `Q2–Q3: 0.47`, `Q4: 0.39`).
   - **Tab 1 (Live Bedside Intake):** Added an interactive **2D Machine Operating Risk Contour Map** (Dialysate Temp vs. Blood Flow Rate across 121 live grid evaluations), a **Simulated 4-Hour Intradialytic Systolic BP Trajectory** comparing baseline vs. AI-stabilized curves, and `on_click` callback state management for applying live AI prescriptions cleanly.
   - **Tab 2 (Batch Ward Screening):** Added one-click **Shift-Wide AI Prescriptions** for all flagged patients plus an expandable per-patient **Live TreeSHAP Drill-Down**.
   - **Tab 4 (Cohort Analytics, Calibration & Fairness):** Added an **Interactive Clinical Threshold Trade-Off Simulator** (`0.30–0.70`), live **Reliability Curve & Bootstrap 95% CI table**, and a dynamic parity table synchronized with the sidebar equity toggle.

5. **Expanded Guardrails & GitHub Actions CI (`.github/workflows/ci.yml`):**
   - Expanded `tests/test_clinical_pipeline.py` from 8 to **10 automated `pytest` guardrails** (adding Brier/ECE + bootstrap CI bracket verification and full-quartile `>= 65%` age mitigation checks). All **10/10 tests pass** (`3.01s`).
   - Added `.github/workflows/ci.yml` to automatically run `pytest -v` on every push and pull request to `main` and `Ahsanul`.

## Week 9 Update (Dec 12 – Dec 20, 2026) — Clinical Guardrails, Utility/Monotonicity Audits, Ward & Bedside PDFs, 19/19 CI Tests & Live Deployment Readiness

### Final Objectives Completed
1. **End-to-End Clinical Safety, Utility & Fairness Consolidation (`app.py`):**
   - Unified all 5 clinical workspace tabs into the authoritative root **`app.py`**, integrating non-blocking 1st–99th percentile OOD extreme-vital guardrails (`build_ood_bounds.py`), Decision Curve Analysis & ward alert-fatigue metrics (`clinical_utility_and_fairness_audit.py`), leak-free 5-fold OOF age-stratified threshold policies (`Q1: 0.31 | Q2: 0.47 | Q3: 0.39 | Q4: 0.37`, cutting age disparity from `21.35%` to `5.95%`), and the 2-column bedside monitor.
   - Resolved UI bugs across Tabs 4 and 5 (eliminating Streamlit Magic's `DeltaGenerator` dump on bare ternaries, replacing raw Python dicts with structured summary cards, and applying a clinical blue palette via `.streamlit/config.toml`).

2. **Bedside & Ward PDF Order Sheets + Live Shift Session Log (`src/pdf_report.py`, `app.py`):**
   - Built printable A4 portrait **Bedside Clinical Order Sheets** (`build_bedside_handoff_pdf`) with color-coded risk banners, vitals/machine snapshot, OOD status, TreeSHAP drivers, AI Rx, and nephrologist sign-off block.
   - Added a Tab 1 **Live Shift Session Log** allowing clinicians to record assessed sessions during a shift and export the session table as CSV.
   - Upgraded Tab 2 with an automated **Shift-Level OOD Distribution-Shift Audit** (tracking drifting vitals across an entire uploaded shift) and a landscape A4 **Ward Shift Triage & Intervention Order Sheet PDF** (`build_ward_triage_pdf`).

3. **Live Champion vs. Monotone-Constrained LightGBM Benchmark Overlay (`src/monotonicity_benchmark.py`):**
   - Persisted the fitted unconstrained champion, monotone-constrained shadow estimator, and engineered holdout sample inside `models/monotonicity_benchmark_bundle.pkl` (`727 KB`), demonstrating a `97.94% → 0.00%` drop in classifier-space monotonicity violations at nearly unchanged Holdout AUROC (`0.8118 → 0.8083`).
   - Wired Tab 5 Section 4 to render live interactive Champion vs. Monotone Plotly partial dependence overlays directly from the bundle.

4. **Expanded Automated Guardrails (`19/19` `pytest` Checks) & Repository Hygiene:**
   - Expanded `tests/test_clinical_pipeline.py` to **19 automated safety tests** covering OOD bounds, DCA net benefit, leak-free OOF policies, monotonicity bundle & live estimator integrity, and both bedside & ward PDF order-sheet generation.
   - Cleaned `.gitignore` merge markers, archived legacy prototypes (`app_v1.py`–`app_v7.py`) into `archive/prototypes/`, moved `new_table.md` into `docs/`, removed the duplicate root `best_pipeline_lightgbm.pkl`, added `fpdf2>=2.7.9` to `requirements.txt`, and finalized the root `README.md`.
