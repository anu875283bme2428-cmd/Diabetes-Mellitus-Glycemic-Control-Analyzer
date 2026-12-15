import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Diabetes Mellitus & Glycemic Control Analyzer",
    page_icon="🩸",
    layout="wide",
)

# --- CORE CLINICAL LOGIC ---
def calculate_eag(hba1c: float):
    """Calculate Estimated Average Glucose (eAG) in mg/dL and mmol/L."""
    if pd.isna(hba1c) or hba1c <= 0:
        return None, None
    eag_mgdl = (28.7 * hba1c) - 46.7
    eag_mmol = eag_mgdl / 18.018
    return round(eag_mgdl, 1), round(eag_mmol, 2)


def classify_fpg(fpg: float, mode: str = "Screening"):
    """Classify Fasting Plasma Glucose (mg/dL)."""
    if pd.isna(fpg) or fpg <= 0:
        return "Not Provided"
    if mode == "Screening":
        if fpg < 100:
            return "Normal (<100 mg/dL)"
        elif fpg <= 125:
            return "Prediabetes (100–125 mg/dL)"
        else:
            return "Diabetes Range (≥126 mg/dL)"
    else:  # Management Target
        if fpg < 70:
            return "Hypoglycemia Alert (<70 mg/dL)"
        elif fpg <= 130:
            return "At ADA Target (80–130 mg/dL)"
        else:
            return "Above ADA Target (>130 mg/dL)"


def classify_ppg(ppg: float, mode: str = "Screening"):
    """Classify 2-Hour Postprandial Glucose (mg/dL)."""
    if pd.isna(ppg) or ppg <= 0:
        return "Not Provided"
    if mode == "Screening":
        if ppg < 140:
            return "Normal (<140 mg/dL)"
        elif ppg <= 199:
            return "Prediabetes (140–199 mg/dL)"
        else:
            return "Diabetes Range (≥200 mg/dL)"
    else:  # Management Target
        if ppg < 180:
            return "At ADA Target (<180 mg/dL)"
        else:
            return "Above ADA Target (≥180 mg/dL)"


def classify_hba1c(hba1c: float, mode: str = "Screening"):
    """Classify HbA1c (%)."""
    if pd.isna(hba1c) or hba1c <= 0:
        return "Not Provided"
    if mode == "Screening":
        if hba1c < 5.7:
            return "Normal (<5.7%)"
        elif hba1c <= 6.4:
            return "Prediabetes (5.7–6.4%)"
        else:
            return "Diabetes Range (≥6.5%)"
    else:  # Management Target
        if hba1c < 7.0:
            return "At ADA Target (<7.0%)"
        else:
            return "Above ADA Target (≥7.0%)"


@st.cache_resource
def load_ocr_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False)


def extract_values_from_text(text: str):
    """Regex parser to extract HbA1c, FPG, and PPG from OCR text."""
    extracted = {"hba1c": None, "fpg": None, "ppg": None}
    
    # Look for HbA1c patterns (e.g., HbA1c: 6.8% or A1C 7.2)
    hba1c_match = re.search(
        r"(?:hba1c|a1c|glycated\s*hemoglobin)[^\d]{0,15}(\d{1,2}\.\d{1,2})",
        text,
        re.IGNORECASE,
    )
    if hba1c_match:
        extracted["hba1c"] = float(hba1c_match.group(1))

    # Look for Fasting Glucose patterns (e.g., Fasting Glucose: 115)
    fpg_match = re.search(
        r"(?:fasting|fpg|fbs)[^\d]{0,20}(\d{2,3}(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if fpg_match:
        extracted["fpg"] = float(fpg_match.group(1))

    # Look for Postprandial Glucose patterns (e.g., Postprandial: 165, PPBS 190)
    ppg_match = re.search(
        r"(?:postprandial|ppg|ppbs|2-hour|post\s*meal)[^\d]{0,20}(\d{2,3}(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if ppg_match:
        extracted["ppg"] = float(ppg_match.group(1))

    return extracted


# --- SIDEBAR SETTINGS ---
st.sidebar.title("⚙️ Analyzer Settings")
eval_mode = st.sidebar.radio(
    "Clinical Evaluation Mode",
    options=["Screening", "Management Target (ADA)"],
    help="Screening evaluates diagnostic thresholds. Management Target evaluates ADA goals for nonpregnant adults with diabetes.",
)
mode_key = "Screening" if eval_mode == "Screening" else "Management"

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    ### 📋 Clinical Reference Benchmarks
    **Diagnostic (Screening):**
    * **HbA1c:** <5.7% Normal | 5.7–6.4% Pre | ≥6.5% Diabetes
    * **FPG:** <100 Normal | 100–125 Pre | ≥126 mg/dL Diabetes
    * **PPG:** <140 Normal | 140–199 Pre | ≥200 mg/dL Diabetes
    
    **ADA Management Targets:**
    * **HbA1c:** <7.0%
    * **Pre-meal (FPG):** 80–130 mg/dL
    * **Peak Post-meal (PPG):** <180 mg/dL
    * **CGM Time in Range (TIR):** ≥70% (70–180 mg/dL)
    """
)

# --- MAIN HEADER ---
st.title("🩸 Diabetes Mellitus & Glycemic Control Analyzer")
st.markdown(
    "Analyze glycemic control metrics (**HbA1c**, **Fasting Plasma Glucose**, **Postprandial Glucose**, **eAG**, and **Time in Range**) using live entry, batch numerical datasets, or lab report images."
)

# --- 3 INPUT TABS ---
tab_live, tab_num, tab_img = st.tabs(
    ["🟢 1. Live Dataset Input", "📊 2. Numerical Dataset (CSV/Excel)", "🖼️ 3. Image Dataset (Lab Reports)"]
)

# ==========================================
# TAB 1: LIVE DATASET INPUT
# ==========================================
with tab_live:
    st.subheader("Real-Time Glycemic Metric Entry")
    col1, col2, col3 = st.columns(3)

    with col1:
        live_hba1c = st.number_input("HbA1c (%)", min_value=3.0, max_value=20.0, value=6.2, step=0.1)
    with col2:
        live_fpg = st.number_input("Fasting Plasma Glucose (mg/dL)", min_value=30.0, max_value=600.0, value=112.0, step=1.0)
    with col3:
        live_ppg = st.number_input("2-Hr Postprandial Glucose (mg/dL)", min_value=30.0, max_value=600.0, value=158.0, step=1.0)

    eag_mg, eag_mmol = calculate_eag(live_hba1c)
    hba1c_status = classify_hba1c(live_hba1c, mode_key)
    fpg_status = classify_fpg(live_fpg, mode_key)
    ppg_status = classify_ppg(live_ppg, mode_key)

    st.markdown("### Diagnostic & Target Assessment")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("HbA1c Status", f"{live_hba1c}%", hba1c_status)
    m2.metric("Estimated Avg Glucose (eAG)", f"{eag_mg} mg/dL", f"{eag_mmol} mmol/L")
    m3.metric("Fasting Glucose (FPG)", f"{live_fpg} mg/dL", fpg_status)
    m4.metric("Postprandial Glucose (PPG)", f"{live_ppg} mg/dL", ppg_status)

    # Interactive Gauge / Comparison Bar Chart
    fig_live = go.Figure()
    fig_live.add_trace(
        go.Bar(
            x=["Fasting Glucose (FPG)", "Postprandial Glucose (PPG)", "Estimated Avg Glucose (eAG)"],
            y=[live_fpg, live_ppg, eag_mg],
            text=[f"{live_fpg} mg/dL", f"{live_ppg} mg/dL", f"{eag_mg} mg/dL"],
            textposition="auto",
            marker_color=["#3b82f6", "#8b5cf6", "#10b981"],
        )
    )
    fig_live.add_hline(y=100, line_dash="dash", line_color="green", annotation_text="Normal FPG (<100)")
    fig_live.add_hline(y=126, line_dash="dash", line_color="red", annotation_text="Diabetes FPG (≥126)")
    fig_live.add_hline(y=180, line_dash="dot", line_color="orange", annotation_text="ADA Post-meal Target (<180)")
    fig_live.update_layout(title="Live Glucose Profile vs. Clinical Thresholds (mg/dL)", yaxis_title="mg/dL", height=400)
    st.plotly_chart(fig_live, use_container_width=True)


# ==========================================
# TAB 2: NUMERICAL DATASET (CSV / EXCEL)
# ==========================================
with tab_num:
    st.subheader("Batch Analysis for Patient or CGM Numerical Datasets")
    st.markdown(
        "Upload a `.csv` or `.xlsx` file containing columns such as `HbA1c`, `FPG` (or `Fasting`), `PPG` (or `Postprandial`), and optionally `Glucose` (for CGM Time in Range)."
    )

    # Provide a downloadable sample dataset so users can test immediately
    sample_df = pd.DataFrame(
        {
            "Patient_ID": ["P001", "P002", "P003", "P004", "P005"],
            "HbA1c": [5.4, 6.1, 7.4, 6.8, 8.5],
            "FPG":,
            "PPG":,
        }
    )
    st.download_button(
        label="📥 Download Sample Numerical Dataset (CSV)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_glycemic_data.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Numerical Dataset", type=["csv", "xlsx"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
        st.write("### Raw Dataset Preview", df.head())

        # Normalize column names for matching
        cols_lower = {c.lower().strip(): c for c in df.columns}
        hba1c_col = next((cols_lower[k] for k in cols_lower if "hba1c" in k or "a1c" in k), None)
        fpg_col = next((cols_lower[k] for k in cols_lower if "fpg" in k or "fasting" in k), None)
        ppg_col = next((cols_lower[k] for k in cols_lower if "ppg" in k or "post" in k), None)
        cgm_col = next((cols_lower[k] for k in cols_lower if "cgm" in k or k == "glucose"), None)

        result_df = df.copy()

        if hba1c_col:
            eag_results = result_df[hba1c_col].apply(calculate_eag)
            result_df["eAG (mg/dL)"] = [r[0] for r in eag_results]
            result_df["eAG (mmol/L)"] = [r[1] for r in eag_results]
            result_df["HbA1c_Classification"] = result_df[hba1c_col].apply(lambda x: classify_hba1c(x, mode_key))

        if fpg_col:
            result_df["FPG_Classification"] = result_df[fpg_col].apply(lambda x: classify_fpg(x, mode_key))

        if ppg_col:
            result_df["PPG_Classification"] = result_df[ppg_col].apply(lambda x: classify_ppg(x, mode_key))

        st.write("### Analyzed Glycemic Control Results", result_df)

        # CGM Time in Range (TIR) calculation if continuous glucose column exists
        if cgm_col:
            total_readings = result_df[cgm_col].dropna()
            in_range = total_readings[(total_readings >= 70) & (total_readings <= 180)].count()
            below_range = total_readings[total_readings < 70].count()
            above_range = total_readings[total_readings > 180].count()
