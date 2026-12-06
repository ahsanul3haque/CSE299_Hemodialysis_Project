# ==============================================================================
# MODULE: src/build_ood_bounds.py
# OBJECTIVE: Export 1st-99th percentile OOD bounds from the fitted OutlierCapper
#            inside champion_inference_pipeline.joblib (no test-set leakage,
#            no hardcoded Spanish column names). Falls back to ClinicalDataCleaner
#            on data/dataset_10.csv if needed.
# RUN COMMAND:
#   python src/build_ood_bounds.py
# ==============================================================================

import importlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.models.inference import PatientSessionInput

# Display labels & units for the 15 continuous raw bedside inputs
DISPLAY_META = {
    "Age": ("Age", "yrs"),
    "Dry_Weight": ("Dry Weight", "kg"),
    "Pre_Weight": ("Pre-Weight", "kg"),
    "Weight_Gain": ("Weight Gain", "kg"),
    "Dialysate_Temperature": ("Dialysate Temp", "°C"),
    "Blood_Flow": ("Blood Flow (Qb)", "mL/min"),
    "Dialysate_Flow": ("Dialysate Flow", "mL/min"),
    "Dialysate_Conductivity": ("Conductivity", "mS/cm"),
    "Arterial_Pressure": ("Arterial Pressure", "mmHg"),
    "Venous_Pressure": ("Venous Pressure", "mmHg"),
    "Transmembrane_Pressure": ("TMP", "mmHg"),
    "Systolic_BP": ("Systolic BP", "mmHg"),
    "Diastolic_BP": ("Diastolic BP", "mmHg"),
    "Pulse": ("Pulse", "bpm"),
    "Patient_Temperature": ("Body Temp", "°C"),
}


def _load_cleaner_class():
    """Imports ClinicalDataCleaner from wherever transformers.py lives in src/."""
    candidate_modules = [
        "src.features.transformers",
        "src.preprocessing.transformers",
        "src.data.transformers",
        "src.models.transformers",
        "src.transformers",
        "transformers",
    ]
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "ClinicalDataCleaner"):
                return mod.ClinicalDataCleaner
        except ImportError:
            continue
    raise ImportError("Could not locate ClinicalDataCleaner in transformers.py.")


def _extract_from_pipeline(pipeline_path: Path) -> dict | None:
    """Reads raw-unit 1st-99th bounds directly from the fitted OutlierCapper step."""
    if not pipeline_path.exists():
        return None

    artifact = joblib.load(pipeline_path)
    pipeline = artifact.get("pipeline")
    if pipeline is None or not hasattr(pipeline, "steps"):
        return None

    for _, step in pipeline.steps:
        if hasattr(step, "bounds_") and isinstance(step.bounds_, dict) and step.bounds_:
            # Sanity check: ensure OutlierCapper was fit on raw units (not MinMax 0-1)
            sbp_bounds = step.bounds_.get("Systolic_BP")
            if sbp_bounds and float(sbp_bounds[1]) > 10.0:
                return step.bounds_
    return None


def build_ood_bounds(
    pipeline_path: Path = Path("models/champion_inference_pipeline.joblib"),
    csv_path: Path = Path("data/dataset_10.csv"),
    output_path: Path = Path("models/ood_bounds.json"),
) -> None:
    raw_bounds = _extract_from_pipeline(pipeline_path)

    if raw_bounds is not None:
        source_desc = f"{pipeline_path} (fitted OutlierCapper — training fold only)"
        bounds = {}
        for feat, (label, unit) in DISPLAY_META.items():
            if feat in raw_bounds:
                lo, hi = raw_bounds[feat]
                bounds[feat] = {
                    "low": round(float(lo), 2),
                    "high": round(float(hi), 2),
                    "label": label,
                    "unit": unit,
                }
    else:
        # Fallback: reuse ClinicalDataCleaner (schema) + PatientSessionInput (valid sensor ranges)
        ClinicalDataCleaner = _load_cleaner_class()
        df_raw = pd.read_csv(csv_path, sep=";", index_col=False)
        df_clean = ClinicalDataCleaner().transform(df_raw)
        source_desc = f"{csv_path} (via ClinicalDataCleaner + Pydantic sensor filter)"

        bounds = {}
        for feat, (label, unit) in DISPLAY_META.items():
            if feat not in df_clean.columns:
                continue
            series = pd.to_numeric(df_clean[feat], errors="coerce").dropna()

            # Reuse min/max physiological bounds directly from PatientSessionInput
            field = PatientSessionInput.model_fields.get(feat)
            if field is not None:
                for meta in field.metadata:
                    if hasattr(meta, "ge") and meta.ge is not None:
                        series = series[series >= float(meta.ge)]
                    if hasattr(meta, "gt") and meta.gt is not None:
                        series = series[series > float(meta.gt)]
                    if hasattr(meta, "le") and meta.le is not None:
                        series = series[series <= float(meta.le)]
                    if hasattr(meta, "lt") and meta.lt is not None:
                        series = series[series < float(meta.lt)]

            bounds[feat] = {
                "low": round(float(series.quantile(0.01)), 2),
                "high": round(float(series.quantile(0.99)), 2),
                "label": label,
                "unit": unit,
            }

    payload = {
        "source": source_desc,
        "lower_quantile": 0.01,
        "upper_quantile": 0.99,
        "bounds": bounds,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"[SUCCESS] Saved {len(bounds)} OOD bounds from {source_desc} -> {output_path}\n")
    for feat, meta in bounds.items():
        print(
            f"  {meta['label']:<20} 1st–99th pct: "
            f"[{meta['low']:>6}, {meta['high']:>6}] {meta['unit']}"
        )


if __name__ == "__main__":
    build_ood_bounds()