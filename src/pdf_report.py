# ==============================================================================
# MODULE: src/pdf_report.py
# OBJECTIVE: Generates a printable hospital-grade PDF Bedside Risk &
#            Prescription Order Sheet from live CDSS assessment outputs.
# ==============================================================================

from datetime import datetime
import pandas as pd
from fpdf import FPDF


_CHAR_MAP = {
    "\u2014": "-",   # em dash
    "\u2013": "-",   # en dash
    "\u2212": "-",   # minus sign
    "\u2192": "->",  # right arrow
    "\u2264": "<=",  # less-or-equal
    "\u2265": ">=",  # greater-or-equal
    "\u00b0": " deg ",  # degree sign
    "\u00d7": "x",   # multiplication sign
    "\u2022": "-",   # bullet
    "\u2019": "'",   # right single quote
    "\u2018": "'",   # left single quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
}


def _safe(text: object) -> str:
    """Converts arbitrary text to Latin-1-safe ASCII suitable for built-in PDF fonts."""
    s = str(text)
    for bad, good in _CHAR_MAP.items():
        s = s.replace(bad, good)
    return s.encode("latin-1", errors="replace").decode("latin-1").strip()


class _OrderSheetPDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            6,
            _safe(
                f"Decision support only - confirm all orders with attending nephrologist | "
                f"Page {self.page_no()}"
            ),
            align="C",
        )


def _section_title(pdf: _OrderSheetPDF, title: str) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.set_fill_color(226, 232, 240)
    pdf.cell(0, 7, f"  {_safe(title)}", fill=True,
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def _kv_row(pdf: _OrderSheetPDF, left_label: str, left_val: str, right_label: str, right_val: str) -> None:
    pdf.set_x(pdf.l_margin)
    col_l, col_v = 36, 58
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(col_l, 5.5, _safe(left_label))
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(col_v, 5.5, _safe(left_val))

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(col_l, 5.5, _safe(right_label))
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5.5, _safe(right_val), new_x="LMARGIN", new_y="NEXT")


def build_bedside_handoff_pdf(
    patient_data: dict,
    crash_prob: float,
    alert: bool,
    risk_tier: str,
    active_safety_t: float,
    policy_label: str,
    impact_df: pd.DataFrame,
    prescription_text: str | None = None,
    ood_warnings: list[str] | None = None,
) -> bytes:
    """Builds a single-page/multi-page printable PDF order sheet and returns raw PDF bytes."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf = _OrderSheetPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(30, 64, 175)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "  IDH Clinical Decision Support - Bedside Order Sheet",
             fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_fill_color(239, 246, 255)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(
        0,
        6,
        _safe(f"  Generated: {ts}   |   Policy: {policy_label}"),
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Color-Coded Risk Summary Box
    tier_lower = str(risk_tier).lower()
    if "high" in tier_lower:
        bg, fg = (254, 226, 226), (153, 27, 27)
    elif alert or "moderate" in tier_lower:
        bg, fg = (254, 243, 199), (146, 64, 14)
    else:
        bg, fg = (209, 250, 229), (6, 95, 70)

    pdf.set_fill_color(*bg)
    pdf.set_draw_color(*fg)
    pdf.set_text_color(*fg)
    pdf.set_font("Helvetica", "B", 11)
    status_str = "ALERT TRIGGERED (PRIORITY REVIEW)" if alert else "STABLE (STANDARD MONITORING)"
    pdf.cell(
        0,
        8,
        _safe(
            f"  {risk_tier.upper()}  -  Crash Risk: {crash_prob:.2%}   |   {status_str}"),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(
        0,
        5.5,
        _safe(
            f"  Applied Safety Threshold: {active_safety_t:.2%}   |   Model: Tuned LightGBM (Weighted)"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # 1. Patient Intake Snapshot
    _section_title(
        pdf, "1. Pre-Dialysis Patient Snapshot & Machine Prescription")
    sex_label = "Male" if patient_data.get("Sex") == 1 else "Female"
    sbp = float(patient_data.get("Systolic_BP", 0.0))
    dbp = float(patient_data.get("Diastolic_BP", 0.0))
    pp = sbp - dbp
    map_val = dbp + (pp / 3.0)
    dry_w = float(patient_data.get("Dry_Weight", 0.0))
    wg = float(patient_data.get("Weight_Gain", 0.0))
    rwg_pct = (wg / dry_w * 100.0) if dry_w > 0 else 0.0

    _kv_row(pdf, "Age / Sex:", f"{patient_data.get('Age')} yrs / {sex_label}",
            "Body Temp:", f"{patient_data.get('Patient_Temperature')} deg C")
    _kv_row(pdf, "Systolic / Diastolic BP:",
            f"{sbp:.0f} / {dbp:.0f} mmHg", "Pulse:", f"{patient_data.get('Pulse')} bpm")
    _kv_row(pdf, "Pulse Pressure / MAP:", f"{pp:.0f} / {map_val:.1f} mmHg", "Dry / Pre Weight:",
            f"{dry_w:.1f} / {float(patient_data.get('Pre_Weight', 0.0)):.1f} kg")
    _kv_row(pdf, "Fluid Gain (IDWG):", f"{wg:+.2f} kg ({rwg_pct:.1f}%)",
            "Dialysate Temp:", f"{patient_data.get('Dialysate_Temperature')} deg C")
    _kv_row(pdf, "Blood Flow (Qb):", f"{patient_data.get('Blood_Flow')} mL/min",
            "Dialysate Flow (Qd):", f"{patient_data.get('Dialysate_Flow')} mL/min")
    _kv_row(pdf, "Cond. / TMP:", f"{float(patient_data.get('Dialysate_Conductivity', 0)):.1f} mS/cm | {float(patient_data.get('Transmembrane_Pressure', 0)):.0f} mmHg",
            "Arterial / Venous:", f"{float(patient_data.get('Arterial_Pressure', 0)):.0f} / {float(patient_data.get('Venous_Pressure', 0)):.0f} mmHg")
    pdf.ln(3)

    # 2. Extreme-Vital (OOD) Guardrail Check
    _section_title(
        pdf, "2. Extreme-Vital (OOD) Safety Check (1st-99th Training Percentiles)")
    pdf.set_x(pdf.l_margin)
    if ood_warnings:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(153, 27, 27)
        pdf.multi_cell(
            0, 5, "DOCTOR INTERVENTION REQUIRED - Values outside historical training envelope:")
        pdf.set_font("Helvetica", "", 8.3)
        pdf.set_text_color(15, 23, 42)
        for w in ood_warnings:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 4.8, _safe(f"  - {w}"))
    else:
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(6, 95, 70)
        pdf.cell(0, 5.5, "NORMAL - All continuous vitals fall within the 1st-99th percentile training envelope.",
                 new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 3. Top Live TreeSHAP Risk Drivers
    _section_title(pdf, "3. Top Individual Risk Drivers (Live TreeSHAP)")
    pdf.set_font("Helvetica", "B", 8.3)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(100, 5.5, "  Feature", border=1)
    pdf.cell(45, 5.5, "Effect", border=1, align="C")
    pdf.cell(0, 5.5, "Log-Odds Impact", border=1,
             align="C", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 8.3)
    if impact_df is not None and not impact_df.empty:
        top_df = impact_df.reindex(
            impact_df["SHAP_Impact"].abs().sort_values(ascending=False).index).head(6)
        for _, row in top_df.iterrows():
            val = float(row["SHAP_Impact"])
            label = row["Label"] if "Label" in row else str(
                row["Feature"]).replace("_", " ")
            effect = "Increases Risk" if val > 0 else "Protective"
            pdf.set_text_color(
                153, 27, 27) if val > 0 else pdf.set_text_color(15, 118, 110)
            pdf.cell(100, 5.2, _safe(f"  {label}"), border=1)
            pdf.cell(45, 5.2, effect, border=1, align="C")
            pdf.cell(0, 5.2, f"{val:+.3f}", border=1,
                     align="C", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_text_color(71, 85, 105)
        pdf.cell(0, 5.5, "  No SHAP attribution rows provided.",
                 border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # 4. AI-Suggested Intervention / Prescription
    _section_title(pdf, "4. AI-Suggested Bedside Machine Prescription")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(15, 23, 42)
    rx_body = prescription_text.strip() if prescription_text else (
        "- No machine-only adjustment generated for this session (standard protocol or run AI Rx)."
    )
    pdf.multi_cell(0, 5, _safe(rx_body))
    pdf.ln(5)

    # 5. Attending Nephrologist Verification & Sign-Off
    _section_title(pdf, "5. Attending Nephrologist Review & Sign-Off")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        0, 6.5, "Order Decision:   [ ] Approved   [ ] Modified at Bedside   [ ] Hold / Escalate", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.cell(95, 6.5, "Reviewed By (Name / ID): ____________________________")
    pdf.cell(0, 6.5, "Signature: _____________________________",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.cell(95, 6.5, "Date / Time: ________________________________________")
    pdf.cell(0, 6.5, "Bed / Machine #: ________________________",
             new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def build_ward_triage_pdf(
    results_df: pd.DataFrame,
    policy_label: str,
    shift_rx_df: pd.DataFrame | None = None,
    ood_summary_df: pd.DataFrame | None = None,
) -> bytes:
    """Builds a landscape A4 printable Ward Shift Triage & Intervention Order Sheet PDF."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf = _OrderSheetPDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    total = len(results_df)
    high_cnt = int((results_df["Risk_Tier"] == "High Risk").sum(
    )) if "Risk_Tier" in results_df else 0
    mod_cnt = int(results_df["Risk_Tier"].astype(str).str.startswith(
        "Moderate").sum()) if "Risk_Tier" in results_df else 0
    low_cnt = int((results_df["Risk_Tier"] == "Low Risk").sum(
    )) if "Risk_Tier" in results_df else 0
    ood_cnt = int((results_df["OOD_Flags"] > 0).sum()
                  ) if "OOD_Flags" in results_df else 0

    # Header Banner
    pdf.set_fill_color(30, 64, 175)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.cell(
        0, 9.5,
        "  IDH Clinical Decision Support - Ward Shift Triage & Intervention Order Sheet",
        fill=True, new_x="LMARGIN", new_y="NEXT",
    )
    pdf.set_fill_color(239, 246, 255)
    pdf.set_text_color(30, 58, 138)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.cell(
        0, 6,
        _safe(
            f"  Generated: {ts}   |   Active Policy: {policy_label}   |   "
            f"Screened: {total}   |   High Risk: {high_cnt}   |   Safety Alerts: {mod_cnt}   |   "
            f"Low Risk: {low_cnt}   |   OOD Flagged: {ood_cnt}"
        ),
        fill=True, new_x="LMARGIN", new_y="NEXT",
    )
    pdf.ln(3)

    # 1. Prioritized Ward Triage Queue
    _section_title(
        pdf, "1. Prioritized Ward Triage Queue (Sorted by Predicted IDH Crash Risk)")
    col_w = [16, 22, 28, 22, 24, 24, 48, 20, 69]
    headers = ["Rank", "Age / Sex", "BP (mmHg)", "IDWG (kg)", "Crash Risk",
               "Cutoff", "Risk Tier", "OOD Flags", "Primary Vitals / Flow"]

    pdf.set_font("Helvetica", "B", 8.0)
    pdf.set_text_color(51, 65, 85)
    for w, h in zip(col_w, headers):
        pdf.cell(w, 6, _safe(h), border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.8)
    for idx, row in results_df.iterrows():
        tier = str(row.get("Risk_Tier", ""))
        if tier == "High Risk":
            pdf.set_text_color(153, 27, 27)
        elif tier.startswith("Moderate"):
            pdf.set_text_color(146, 64, 14)
        else:
            pdf.set_text_color(15, 23, 42)

        sex_s = "M" if int(row.get("Sex", 0)) == 1 else "F"
        age_s = f"{float(row.get('Age', 0)):.0f}y / {sex_s}"
        bp_s = f"{float(row.get('Systolic_BP', 0)):.0f} / {float(row.get('Diastolic_BP', 0)):.0f}"
        idwg_s = f"{float(row.get('Weight_Gain', 0)):+.1f}"
        prob_s = f"{float(row.get('Crash_Probability', 0)):.1%}"
        cut_s = f"{float(row.get('Applied_Cutoff', 0)):.1%}"
        ood_s = str(int(row.get("OOD_Flags", 0)))
        flow_s = (
            f"Qb {float(row.get('Blood_Flow', 0)):.0f} | "
            f"Temp {float(row.get('Dialysate_Temperature', 0)):.1f}C | "
            f"TMP {float(row.get('Transmembrane_Pressure', 0)):.0f}"
        )

        vals = [f"#{idx + 1}", age_s, bp_s, idwg_s,
                prob_s, cut_s, tier, ood_s, flow_s]
        aligns = ["C", "C", "C", "C", "C", "C", "L", "C", "L"]
        for w, v, al in zip(col_w, vals, aligns):
            pdf.cell(w, 5.4, _safe(v), border=1, align=al)
        pdf.ln()
    pdf.ln(3)

    # 2. Shift-Level Distribution-Shift (OOD) Audit
    _section_title(
        pdf, "2. Shift Distribution-Shift (OOD) Summary (1st-99th Training Percentiles)")
    pdf.set_x(pdf.l_margin)
    if ood_summary_df is not None and not ood_summary_df.empty:
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(153, 27, 27)
        pdf.cell(
            0, 5.5,
            _safe(
                f"CAUTION: {ood_cnt} / {total} screened patients sit outside the historical training envelope."),
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 8.0)
        pdf.set_text_color(15, 23, 42)
        for _, r in ood_summary_df.iterrows():
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                0, 4.8,
                _safe(
                    f"  - {r['Drifting_Vital']}: {int(r['Patients_Flagged'])} patient(s) "
                    f"({r['Shift_Drift_Rate']}) | Example: {r['Sample_Warning']}"
                ),
            )
    else:
        pdf.set_font("Helvetica", "", 8.3)
        pdf.set_text_color(6, 95, 70)
        pdf.cell(
            0, 5.5,
            _safe(
                f"NORMAL - 0 / {total} patients flagged outside the 1st-99th percentile training envelope."),
            new_x="LMARGIN", new_y="NEXT",
        )
    pdf.ln(3)

    # 3. Automated Shift Intervention Orders
    _section_title(pdf, "3. Automated Shift-Wide Bedside Intervention Orders")
    pdf.set_x(pdf.l_margin)
    if shift_rx_df is not None and not shift_rx_df.empty:
        pdf.set_font("Helvetica", "", 8.0)
        pdf.set_text_color(15, 23, 42)
        for _, r in shift_rx_df.iterrows():
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                0, 5.0,
                _safe(
                    f"  [{r['Ward_Rank']} | Age {r['Age']} | {r['Status']}] "
                    f"Risk {r['Baseline_Risk']} -> {r['Projected_Risk']} (Cutoff {r['Applied_Cutoff']}): "
                    f"{r['Recommended_Bedside_Order']}"
                ),
            )
    else:
        pdf.set_font("Helvetica", "I", 8.2)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(
            0, 5.5,
            "  No automated shift prescriptions generated yet. Click 'Generate Shift-Wide AI Prescriptions' in Tab 2 before export.",
            new_x="LMARGIN", new_y="NEXT",
        )
    pdf.ln(4)

    # 4. Shift Charge Nurse / Nephrologist Sign-Off
    _section_title(
        pdf, "4. Shift Charge Nurse & Attending Nephrologist Sign-Off")
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        135, 6.5, "Charge Nurse (Name / ID): _______________________________________")
    pdf.cell(0, 6.5, "Signature: ________________________________________",
             new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        135, 6.5, "Attending Nephrologist: _________________________________________")
    pdf.cell(0, 6.5, "Shift / Date: ______________________________________",
             new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
