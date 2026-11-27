"""
AtmosphereIQ - Data Management, Cleaning & Quality Pipeline
Final-Year BCA (Data Science) Project
Validates meteorological boundaries, maps column aliases, imputes missing values, and manages SQLite storage.
"""
import sys
import io
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    APP_TITLE,
    SAMPLE_DATA_PATH,
    STANDARD_COLUMNS,
    inject_custom_css
)
from src.validation import (
    validate_weather_dataset,
    validate_dataframe_schema,
    METRIC_BOUNDS
)
from src.data_cleaning import (
    clean_weather_dataframe,
    auto_detect_column_mapping,
    COLUMN_ALIASES
)
from src.database import (
    save_historical_records,
    get_historical_records,
    get_locations,
    get_forecast_snapshots,
    get_model_evaluations
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"Data Management & Quality | {APP_TITLE.split('—')[0].strip()}",
    page_icon="🧹",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-cyan"><span class="pulse-dot"></span> DATA PURIFICATION & TELEMETRY AUDIT</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    🧹 Data Management & Reliability Studio
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Validate uploaded observations, sanitize meteorological boundaries, execute time-series imputation, and manage SQLite storage.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-emerald">WMO COMPLIANT</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Schema & Sanity Guards</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar: Data Source & Pipeline Settings
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📥 **Data Ingestion**")
    ingest_source = st.radio(
        "Ingestion Source",
        ["Upload File (CSV / Excel)", "Benchmark Sample Dataset", "Inspect SQLite Database"],
        index=1
    )

    df_raw = pd.DataFrame()
    dataset_source_label = ""

    if ingest_source == "Upload File (CSV / Excel)":
        uploaded_file = st.file_uploader("Upload Weather Data", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith(".csv"):
                    df_raw = pd.read_csv(uploaded_file)
                else:
                    df_raw = pd.read_excel(uploaded_file)
                dataset_source_label = f"Uploaded: {uploaded_file.name}"
                st.success(f"Loaded {len(df_raw)} records from file.")
            except Exception as e:
                st.error(f"Error parsing file: {e}")

    elif ingest_source == "Benchmark Sample Dataset":
        if SAMPLE_DATA_PATH.exists():
            try:
                df_raw = pd.read_csv(SAMPLE_DATA_PATH)
                dataset_source_label = "Benchmark Sample Dataset"
                st.success("Loaded local benchmark dataset.")
            except Exception as e:
                st.error(f"Error loading benchmark data: {e}")
        else:
            st.error("Benchmark file missing.")

    elif ingest_source == "Inspect SQLite Database":
        dataset_source_label = "SQLite Database Records"

    st.markdown("---")
    st.markdown("### 🛠️ **Cleaning Parameters**")
    opt_impute = st.checkbox("Impute Missing Values", value=True, help="Time-series linear interpolation for continuous variables, zero-fill for rainfall.")
    opt_cap_outliers = st.checkbox("Cap Statistical Outliers (IQR 1.5x)", value=False, help="Clip extreme values to [Q1 - 1.5*IQR, Q3 + 1.5*IQR].")

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Home Dashboard](app)")
    st.markdown("- [📤 Manual Upload & Prediction](pages/8_📤_Manual_Dataset_Prediction)")
    st.markdown("- [📊 Historical Analytics](pages/1_📊_Historical_Analytics)")
    st.markdown("- [🤖 ML Forecasting](pages/2_🤖_Machine_Learning_Forecasting)")
    st.markdown("- [🎯 Forecast Evaluation](pages/4_🎯_Forecast_Evaluation)")

# -----------------------------------------------------------------------------
# Database Inspector Mode
# -----------------------------------------------------------------------------
if ingest_source == "Inspect SQLite Database":
    st.markdown("### 🗄️ **SQLite Weather Database Explorer**")

    db_tab1, db_tab2, db_tab3, db_tab4 = st.tabs([
        "📍 Locations Table",
        "📜 Historical Weather Records",
        "📸 Forecast Snapshots",
        "🤖 ML Model Evaluations"
    ])

    with db_tab1:
        locs = get_locations()
        if locs:
            st.dataframe(pd.DataFrame(locs), use_container_width=True)
        else:
            st.info("No locations recorded yet. Add cities from the main dashboard.")

    with db_tab2:
        saved_locs = get_locations()
        if saved_locs:
            loc_names = [l["name"] for l in saved_locs]
            chosen_l = st.selectbox("Filter Records by Location", ["All"] + loc_names)
            filter_loc = None if chosen_l == "All" else chosen_l
            db_records = get_historical_records(location_name=filter_loc)
            st.markdown(f"**Total Historical Records:** `{len(db_records):,}`")
            if not db_records.empty:
                st.dataframe(db_records.head(200), use_container_width=True)
            else:
                st.info("No records found.")
        else:
            st.info("No locations in database.")

    with db_tab3:
        snapshots = get_forecast_snapshots()
        st.markdown(f"**Total Snapshot Entries:** `{len(snapshots):,}`")
        if not snapshots.empty:
            st.dataframe(snapshots.head(150), use_container_width=True)
        else:
            st.info("No forecast snapshots saved yet. Click 'Save to DB' on the home dashboard.")

    with db_tab4:
        evals = get_model_evaluations(limit=25)
        st.markdown(f"**Past Model Evaluations:** `{len(evals):,}`")
        if not evals.empty:
            st.dataframe(evals, use_container_width=True)
        else:
            st.info("No model evaluations logged yet.")

    st.stop()

# -----------------------------------------------------------------------------
# Data Ingestion & Auto-Mapping View
# -----------------------------------------------------------------------------
if df_raw is None or df_raw.empty:
    st.info("👈 Please select or upload a dataset using the sidebar to begin.")
    st.stop()

st.markdown(
    f"""
    <div class="alert-banner alert-banner-info">
        <span>📋</span>
        <div>
            <strong>Active Source:</strong> {dataset_source_label} &nbsp;•&nbsp; 
            <strong>Raw Dimensions:</strong> {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Step 1: Column Mapping Auto-Detection
with st.expander("🔍 **Step 1: Column Standardisation & Alias Mapping**", expanded=True):
    detected_map = auto_detect_column_mapping(list(df_raw.columns))
    
    col_map_cols = st.columns(3)
    user_mapping = {}

    for idx, (std_col, detected) in enumerate(detected_map.items()):
        col_idx = idx % 3
        with col_map_cols[col_idx]:
            options = ["(None / Omit)"] + list(df_raw.columns)
            def_idx = options.index(detected) if detected in options else 0
            selected_alias = st.selectbox(
                f"Map to: **{std_col}**",
                options=options,
                index=def_idx,
                key=f"map_{std_col}"
            )
            if selected_alias != "(None / Omit)":
                user_mapping[std_col] = selected_alias

# Step 2: Validation & Bounds Checking
st.markdown("### 🛡️ **Step 2: Meteorological Physical Bounds & Schema Validation**")

# Run cleaning & validation
clean_df, audit_rep, val_rep = clean_weather_dataframe(
    df=df_raw,
    column_mapping=user_mapping,
    impute_missing=opt_impute,
    cap_outliers=opt_cap_outliers
)

# Validation Summary Cards
val_c1, val_c2, val_c3, val_c4 = st.columns(4)

with val_c1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Validation Status</div>
            <div class="metric-value" style="color: {'#34d399' if val_rep.is_valid else '#f87171'};">
                {'PASSED' if val_rep.is_valid else 'FAILED'}
            </div>
            <div class="metric-sub">Schema & Date Integrity</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with val_c2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Valid Rows</div>
            <div class="metric-value">{val_rep.valid_rows:,}</div>
            <div class="metric-sub">Out of {val_rep.total_rows:,} total rows</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with val_c3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Duplicate Dates</div>
            <div class="metric-value" style="color: {'#fbbf24' if val_rep.duplicate_dates_count > 0 else '#34d399'};">
                {val_rep.duplicate_dates_count}
            </div>
            <div class="metric-sub">Deduplicated chronologically</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with val_c4:
    total_bounds_issues = sum(val_rep.out_of_bounds_summary.values())
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Bounds Violations</div>
            <div class="metric-value" style="color: {'#f87171' if total_bounds_issues > 0 else '#34d399'};">
                {total_bounds_issues}
            </div>
            <div class="metric-sub">Outside realistic limits</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Display Warnings or Errors
if val_rep.errors:
    for err in val_rep.errors:
        st.error(f"❌ Validation Error: {err}")

if val_rep.warnings:
    with st.expander(f"⚠️ **Validation Diagnostic Notices ({len(val_rep.warnings)} items)**", expanded=False):
        for warn in val_rep.warnings:
            st.markdown(f"- {warn}")

# Step 3: Transformation Audit Trail
st.markdown("### 📋 **Step 3: Data Transformation Audit Trail**")

aud_c1, aud_c2 = st.columns([1.5, 2.5])

with aud_c1:
    st.markdown("#### **Imputed Values Summary**")
    if audit_rep.imputed_counts:
        imp_df = pd.DataFrame([
            {"Variable": k, "Missing Values Imputed": v}
            for k, v in audit_rep.imputed_counts.items()
        ])
        st.dataframe(imp_df, use_container_width=True)
    else:
        st.write("No missing values required imputation.")

    st.markdown("#### **Statistical Outliers (IQR)**")
    if audit_rep.outliers_detected:
        out_df = pd.DataFrame([
            {"Variable": k, "Outliers Detected": v}
            for k, v in audit_rep.outliers_detected.items()
        ])
        st.dataframe(out_df, use_container_width=True)
    else:
        st.write("No statistical outliers detected.")

with aud_c2:
    st.markdown("#### **Chronological Pipeline Action Log**")
    if audit_rep.actions_log:
        for action in audit_rep.actions_log:
            st.markdown(f"✔ `{action}`")
    else:
        st.write("No pipeline actions triggered.")

# Step 4: Preview Cleaned Data & Export
st.markdown("---")
st.markdown("### 📤 **Step 4: Cleaned Dataset Preview & Persistence**")

st.dataframe(clean_df.head(100), use_container_width=True)

exp_c1, exp_c2, exp_c3 = st.columns(3)

with exp_c1:
    csv_bytes = clean_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download as CSV",
        data=csv_bytes,
        file_name="cleaned_weather_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )

with exp_c2:
    save_location_label = st.text_input("Dataset Location Label for DB", value="Cleaned Dataset (Imported)")

with exp_c3:
    st.write("")
    st.write("")
    if st.button("💾 Persist to SQLite Database", use_container_width=True):
        if not clean_df.empty:
            try:
                saved_recs = save_historical_records(
                    df=clean_df,
                    location_name=save_location_label,
                    source="Data Cleaner Pipeline"
                )
                st.success(f"Stored {saved_recs} records to database under '{save_location_label}'!")
            except Exception as e:
                st.error(f"Error persisting records: {e}")
        else:
            st.warning("Cleaned DataFrame is empty.")
