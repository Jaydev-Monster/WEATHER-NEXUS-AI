"""
WEATHER NEXUS AI — Feature 8: Manual Weather Dataset Upload & AI Prediction Studio
Complete end-to-end user-driven dataset ingestion, validation, meteorological analysis,
leak-free machine learning model training, and multi-horizon weather forecasting.
"""
import sys
from datetime import datetime, date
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
    PLOT_THEME,
    inject_custom_css
)
from src.manual_prediction import (
    parse_uploaded_file,
    analyze_dataset_health,
    detect_weather_columns,
    clean_and_preprocess_dataset,
    generate_multi_target_forecast,
    plot_actual_vs_predicted_chart,
    plot_prediction_trend_chart,
    plot_residual_scatter_chart,
    plot_feature_importance_bar_chart,
    export_dataframe_to_csv,
    export_dataframe_to_excel
)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"Manual Upload & Prediction | {APP_TITLE.split('—')[0].strip()}",
    page_icon="📤",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
            <div>
                <span class="custom-badge badge-cyan"><span class="pulse-dot"></span> USER TELEMETRY & PREDICTION LAB</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    📤 Manual Weather Dataset Upload & AI Prediction
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Upload custom meteorological observations (CSV, Excel, JSON), auto-detect atmospheric attributes, train leak-free ML models, and generate verifiable future forecasts.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-purple">ML ADAPTIVE ARCHITECTURE</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Zero Leakage Chronological Split</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar Configuration & File Upload Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📥 **Manual Dataset Ingestion**")
    st.caption("Upload local CSV, Excel (.xlsx, .xls), or JSON weather records.")

    uploaded_file = st.file_uploader(
        "Browse Weather Dataset",
        type=["csv", "xlsx", "xls", "json"],
        help="Drag and drop or browse files. Supported formats: .csv, .xlsx, .xls, .json"
    )

    st.markdown("---")
    st.markdown("### 🧪 **Quick Demo Ingestion**")
    load_sample_btn = st.button("📂 Load Benchmark Sample Dataset", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🛠️ **Preprocessing Controls**")
    opt_dedup = st.checkbox("Remove Duplicate Records", value=True, help="Eliminate duplicate observation rows automatically.")
    opt_impute = st.checkbox("Impute Missing Values", value=True, help="Apply linear time-series interpolation for temperature/humidity and zero-fill for rainfall.")

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Command Center](app)")
    st.markdown("- [⚡ StormVision AI](pages/5_⚡_StormVision_AI)")
    st.markdown("- [🧪 What-If Simulator](pages/6_🧪_What_If_Simulator)")
    st.markdown("- [🏃 Weather Life Assistant](pages/7_Weather_Life_Assistant)")
    st.markdown("- [🤖 ML Forecasting](pages/2_🤖_Machine_Learning_Forecasting)")
    st.markdown("- [🧹 Data Management](pages/3_🧹_Data_Management_&_Cleaning)")
    st.markdown("- [⏳ Weather Time Machine](pages/1_📊_Historical_Analytics)")

# -----------------------------------------------------------------------------
# Ingestion State Management
# -----------------------------------------------------------------------------
if load_sample_btn:
    if SAMPLE_DATA_PATH.exists():
        try:
            with open(SAMPLE_DATA_PATH, "rb") as f:
                b_content = f.read()
            df_parsed, err_msg, meta = parse_uploaded_file(b_content, "sample_weather.csv")
            if df_parsed is not None:
                st.session_state["uploaded_raw_df"] = df_parsed
                st.session_state["uploaded_file_meta"] = meta
                st.session_state.pop("prediction_results", None)
                st.sidebar.success("Loaded local benchmark dataset successfully!")
            else:
                st.sidebar.error(err_msg)
        except Exception as e:
            st.sidebar.error(f"Error loading sample file: {e}")
    else:
        st.sidebar.error("Sample dataset file not found on disk.")

elif uploaded_file is not None:
    # Only re-parse if filename changed or not yet parsed
    prev_filename = st.session_state.get("uploaded_file_meta", {}).get("filename")
    if prev_filename != uploaded_file.name:
        file_bytes = uploaded_file.getvalue()
        df_parsed, err_msg, meta = parse_uploaded_file(file_bytes, uploaded_file.name)
        if df_parsed is not None:
            st.session_state["uploaded_raw_df"] = df_parsed
            st.session_state["uploaded_file_meta"] = meta
            st.session_state.pop("prediction_results", None)
        else:
            st.error(f"🚨 **File Parsing Error:** {err_msg}")
            st.stop()

# -----------------------------------------------------------------------------
# Empty State Notice (When No File is Ingested)
# -----------------------------------------------------------------------------
if "uploaded_raw_df" not in st.session_state or st.session_state["uploaded_raw_df"] is None:
    st.markdown(
        """
        <div class="alert-banner alert-banner-info" style="margin-bottom: 24px;">
            <span style="font-size: 2rem;">📂</span>
            <div>
                <strong>AWAITING WEATHER DATASET:</strong> Please upload a weather file using the sidebar (supported formats: <code>.csv</code>, <code>.xlsx</code>, <code>.xls</code>, <code>.json</code>) or click <strong>'Load Benchmark Sample Dataset'</strong> to explore the full machine learning prediction pipeline.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Feature Highlights Cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">📁 Multi-Format Support</div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #38bdf8; margin: 8px 0;">CSV, Excel & JSON</div>
                <div class="metric-sub">Drag-and-drop ingestion with automatic encoding resolution and robust corruption handling.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">🔍 Auto-Feature Detection</div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #34d399; margin: 8px 0;">Intelligent Column Mapping</div>
                <div class="metric-sub">Automatically identifies date, temperatures, rain, humidity, pressure, and wind speed headers.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">🤖 Zero-Leakage AI Models</div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #a855f7; margin: 8px 0;">RF, GB & Decision Trees</div>
                <div class="metric-sub">Authentic out-of-sample holdout validation with genuine MAE, RMSE, and R² evaluation metrics.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    st.stop()

# -----------------------------------------------------------------------------
# Active Dataset Analysis & Preprocessing
# -----------------------------------------------------------------------------
raw_df: pd.DataFrame = st.session_state["uploaded_raw_df"]
file_meta: dict = st.session_state["uploaded_file_meta"]

# Compute Health Metrics on Raw Data
health_info = analyze_dataset_health(raw_df)

# Auto-Detect Weather Columns
detected_cols = detect_weather_columns(list(raw_df.columns))

# Clean & Preprocess Data
clean_df, clean_audit = clean_and_preprocess_dataset(
    df=raw_df,
    detected_cols=detected_cols,
    drop_duplicates=opt_dedup
)
st.session_state["uploaded_clean_df"] = clean_df

# -----------------------------------------------------------------------------
# Section 1: Uploaded Dataset Telemetry & Health Audit
# -----------------------------------------------------------------------------
st.markdown("### 📋 **1. Uploaded File Telemetry & Dataset Health Audit**")

kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)

with kpi_col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Source File</div>
            <div class="metric-value" style="font-size: 1.25rem; color: #38bdf8; word-break: break-all;">
                {file_meta.get('filename', 'dataset')}
            </div>
            <div class="metric-sub">Size: {file_meta.get('size_str', 'N/A')}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Observation Rows</div>
            <div class="metric-value" style="color: #f8fafc;">
                {health_info['rows']:,}
            </div>
            <div class="metric-sub">{clean_audit['final_rows']:,} after cleansing</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Attributes (Columns)</div>
            <div class="metric-value" style="color: #f8fafc;">
                {health_info['cols']}
            </div>
            <div class="metric-sub">Memory: {health_info['memory_mb']:.1f} MB</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_col4:
    dup_color = "#f87171" if health_info['duplicates'] > 0 else "#34d399"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Duplicate Records</div>
            <div class="metric-value" style="color: {dup_color};">
                {health_info['duplicates']}
            </div>
            <div class="metric-sub">{'Removed during cleansing' if opt_dedup and health_info['duplicates'] > 0 else 'Zero duplicates'}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_col5:
    miss_color = "#fbbf24" if health_info['missing_total'] > 0 else "#34d399"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Missing Values</div>
            <div class="metric-value" style="color: {miss_color};">
                {health_info['missing_total']}
            </div>
            <div class="metric-sub">{health_info['missing_pct']}% of total matrix</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Dataset Preview & Column Health Tabs
p_tab1, p_tab2, p_tab3 = st.tabs([
    "🔍 Raw Dataset Preview",
    "✨ Cleaned & Standardized Dataset",
    "📊 Column Missing Value Audit"
])

with p_tab1:
    st.dataframe(raw_df.head(15), use_container_width=True)

with p_tab2:
    st.dataframe(clean_df.head(15), use_container_width=True)
    if clean_audit.get("date_range"):
        st.caption(f"🗓️ **Chronological Temporal Range:** {clean_audit['date_range']}")

with p_tab3:
    if health_info["missing_by_col"]:
        miss_records = [
            {"Column": col, "Missing Cells": data["count"], "Missing %": f"{data['pct']}%"}
            for col, data in health_info["missing_by_col"].items()
        ]
        st.dataframe(pd.DataFrame(miss_records), use_container_width=True)
    else:
        st.markdown(
            """
            <div class="alert-banner alert-banner-info">
                <span>🛡️</span>
                <div><strong>PRISTINE DATA QUALITY:</strong> No missing values detected in the uploaded dataset.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# Section 2: Automatic Weather Column Identification
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 🔬 **2. Automatic Meteorological Parameter Detection**")
st.caption("Weather Nexus AI scans and categorizes detected atmospheric attributes without requiring hardcoded column structures.")

det_cols_ui = st.columns(5)
detected_count = sum(1 for v in detected_cols.values() if v is not None)

attribute_display_map = [
    ("Date / Time", "date", "🗓️", "Primary chronological anchor"),
    ("Temperature", "temperature", "🌡️", "Thermal energy variable"),
    ("Rainfall / Precip", "rainfall", "🌧️", "Precipitation accumulation"),
    ("Relative Humidity", "humidity", "💧", "Atmospheric moisture"),
    ("Wind Velocity", "wind_speed", "💨", "Kinematic wind speed")
]

for idx, (label, key, icon, desc) in enumerate(attribute_display_map):
    matched_col = detected_cols.get(key)
    with det_cols_ui[idx]:
        if matched_col:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left: 3px solid #34d399;">
                    <div style="font-size: 0.78rem; font-weight: 700; color: #34d399;">{icon} DETECTED</div>
                    <div style="font-size: 1.05rem; font-weight: 800; color: #f8fafc; margin: 4px 0;">{matched_col}</div>
                    <div class="metric-sub">{label} • {desc}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left: 3px solid #64748b; opacity: 0.65;">
                    <div style="font-size: 0.78rem; font-weight: 700; color: #94a3b8;">{icon} NOT DETECTED</div>
                    <div style="font-size: 1.05rem; font-weight: 700; color: #64748b; margin: 4px 0;">None</div>
                    <div class="metric-sub">{label} (Optional)</div>
                </div>
                """,
                unsafe_allow_html=True
            )

# -----------------------------------------------------------------------------
# Section 3: Prediction Configuration & ML Control Center
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### ⚙️ **3. Machine Learning Prediction Configuration**")

# Collect candidate targets from detected columns that exist in clean_df
candidate_targets = {}
for attr in ["temperature", "rainfall", "humidity", "wind_speed", "weather_condition"]:
    matched_name = detected_cols.get(attr)
    if matched_name and matched_name in clean_df.columns:
        candidate_targets[f"{attr.replace('_', ' ').title()} ({matched_name})"] = attr

# Also allow any numeric column in clean_df as target
for c in clean_df.columns:
    if pd.api.types.is_numeric_dtype(clean_df[c]) and c != detected_cols.get("date"):
        target_display = f"Custom Column: {c}"
        if target_display not in candidate_targets:
            candidate_targets[target_display] = c

if not candidate_targets:
    st.error("🚨 No suitable target columns found in dataset. Please ensure the dataset contains at least one numeric weather column.")
    st.stop()

cfg_col1, cfg_col2, cfg_col3 = st.columns(3)

with cfg_col1:
    target_display_choice = st.selectbox(
        "Select Prediction Target",
        list(candidate_targets.keys()),
        index=0,
        help="Primary meteorological parameter to forecast using machine learning."
    )
    chosen_target_attr = candidate_targets[target_display_choice]

with cfg_col2:
    model_choice = st.selectbox(
        "Select Machine Learning Model",
        ["Random Forest", "Gradient Boosting", "Decision Tree", "Linear / Ridge Regression"],
        index=0,
        help="Ensemble and tree-based regressors/classifiers trained directly on the uploaded dataset."
    )

with cfg_col3:
    horizon_choice = st.selectbox(
        "Forecast Horizon",
        [1, 3, 7, 14, 30],
        index=2,
        format_func=lambda h: f"{h} Day{'s' if h > 1 else ''} Forward Projection",
        help="Number of future days to simulate based on recursive multi-step forecasting."
    )

# Feature Selection & Split Slider
f_col1, f_col2 = st.columns([2, 1])

with f_col1:
    available_numeric_cols = [
        c for c in clean_df.columns
        if pd.api.types.is_numeric_dtype(clean_df[c]) and c != detected_cols.get("date")
    ]
    # Default selection: choose all detected numeric columns
    default_selected_features = [
        c for c in available_numeric_cols
        if c in [detected_cols.get("temperature"), detected_cols.get("rainfall"),
                 detected_cols.get("humidity"), detected_cols.get("wind_speed"),
                 detected_cols.get("temp_max"), detected_cols.get("temp_min"),
                 detected_cols.get("pressure")]
    ]
    if not default_selected_features:
        default_selected_features = available_numeric_cols[:5]

    selected_features = st.multiselect(
        "Select Model Input Features",
        options=available_numeric_cols,
        default=default_selected_features,
        help="Features supplied to model. Autoregressive lags and calendar cyclic harmonics will be automatically augmented."
    )

with f_col2:
    test_split_ratio = st.slider(
        "Chronological Test Split Ratio",
        min_value=0.10,
        max_value=0.35,
        value=0.20,
        step=0.05,
        help="Fraction of data reserved exclusively for out-of-sample temporal testing."
    )

# Execution Action Button
st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
start_pred_btn = st.button("🚀 START WEATHER PREDICTION", use_container_width=True, type="primary")

# -----------------------------------------------------------------------------
# Trigger Machine Learning Pipeline
# -----------------------------------------------------------------------------
if start_pred_btn:
    if len(clean_df) < 15:
        st.error(
            f"🚨 **Dataset Insufficient for Machine Learning:** Uploaded dataset contains only {len(clean_df)} valid observations. "
            f"A minimum of 15 contiguous chronological observations is required to engineer lag features and evaluate out-of-sample models."
        )
    elif not selected_features:
        st.error("🚨 Please select at least one numeric input feature to train the model.")
    else:
        with st.spinner("🤖 Training Machine Learning models and projecting atmospheric trajectory..."):
            try:
                pred_results = generate_multi_target_forecast(
                    df_clean=clean_df,
                    detected_cols=detected_cols,
                    primary_target_attr=chosen_target_attr,
                    selected_features=selected_features,
                    model_name=model_choice,
                    horizon_days=horizon_choice,
                    test_ratio=test_split_ratio
                )
                st.session_state["prediction_results"] = pred_results
                st.success("✅ Machine Learning prediction generated successfully!")
            except Exception as e:
                st.error(f"🚨 **Prediction Execution Error:** {str(e)}")

# -----------------------------------------------------------------------------
# Section 4: Prediction Results Dashboard
# -----------------------------------------------------------------------------
if "prediction_results" in st.session_state and st.session_state["prediction_results"] is not None:
    res = st.session_state["prediction_results"]
    forecast_df = res["forecast_df"]
    train_res = res["train_result"]
    metrics = train_res["metrics"]
    eval_df = train_res["evaluation_df"]
    kpi = res["kpi_summary"]

    st.markdown("---")
    st.markdown("### 📊 **4. AI Prediction Results & Meteorological Dashboard**")

    # 5 Futuristic KPI Cards
    r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns(5)

    with r_col1:
        t_val = kpi["next_day_temperature"]
        t_color = "#f87171" if t_val >= 35.0 else "#fbbf24" if t_val >= 28.0 else "#38bdf8"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Temperature</div>
                <div class="metric-value" style="color: {t_color};">
                    {t_val:.1f}<span style="font-size: 1.2rem;">°C</span>
                </div>
                <div class="metric-sub">Day 1 Forward Forecast</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r_col2:
        r_val = kpi["next_day_rainfall"]
        r_color = "#60a5fa" if r_val >= 5.0 else "#94a3b8"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Rainfall</div>
                <div class="metric-value" style="color: {r_color};">
                    {r_val:.1f}<span style="font-size: 1.2rem;">mm</span>
                </div>
                <div class="metric-sub">Precipitation Accumulation</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r_col3:
        h_val = kpi["next_day_humidity"]
        h_color = "#34d399" if 40.0 <= h_val <= 70.0 else "#fbbf24"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Humidity</div>
                <div class="metric-value" style="color: {h_color};">
                    {h_val:.1f}<span style="font-size: 1.2rem;">%</span>
                </div>
                <div class="metric-sub">Relative Atmospheric Saturation</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r_col4:
        w_val = kpi["next_day_wind"]
        w_color = "#f87171" if w_val >= 40.0 else "#fbbf24" if w_val >= 25.0 else "#94a3b8"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Wind Speed</div>
                <div class="metric-value" style="color: {w_color};">
                    {w_val:.1f}<span style="font-size: 1.2rem;">km/h</span>
                </div>
                <div class="metric-sub">Kinematic Surface Velocity</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r_col5:
        c_val = str(kpi["next_day_condition"])
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Predicted Condition</div>
                <div class="metric-value" style="font-size: 1.2rem; color: #a855f7; word-break: break-word;">
                    {c_val}
                </div>
                <div class="metric-sub">Weather Condition Projection</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Detailed Charts and Analytics Tabs
    tab_forecast, tab_eval, tab_importance, tab_scorecard = st.tabs([
        "📈 Future Forecast Trajectory",
        "🎯 Actual vs Predicted Verification",
        "🧠 Feature Importance Hierarchy",
        "📋 Model Performance Scorecard"
    ])

    with tab_forecast:
        st.markdown("#### **Multi-Horizon Forecast Trajectory**")
        fig_trend = plot_prediction_trend_chart(
            forecast_df=forecast_df,
            primary_metric="predicted_temperature_c" if "predicted_temperature_c" in forecast_df.columns else forecast_df.columns[2],
            metric_label=res["primary_target"].replace("_", " ").title()
        )
        st.plotly_chart(fig_trend, use_container_width=True, key="manual_pred_trend_chart")

        st.markdown("##### **Projected Weather Schedule Table**")
        st.dataframe(forecast_df, use_container_width=True)

    with tab_eval:
        st.markdown("#### **Out-of-Sample Holdout Verification**")
        if not metrics.get("is_classification", False):
            c_e1, c_e2 = st.columns(2)
            with c_e1:
                fig_act_pred = plot_actual_vs_predicted_chart(
                    evaluation_df=eval_df,
                    target_label=res["primary_target"].replace("_", " ").title()
                )
                st.plotly_chart(fig_act_pred, use_container_width=True, key="manual_act_vs_pred_chart")

            with c_e2:
                fig_scatter = plot_residual_scatter_chart(
                    evaluation_df=eval_df,
                    target_label=res["primary_target"].replace("_", " ").title()
                )
                st.plotly_chart(fig_scatter, use_container_width=True, key="manual_scatter_chart")
        else:
            fig_act_pred = plot_actual_vs_predicted_chart(
                evaluation_df=eval_df,
                target_label="Condition"
            )
            st.plotly_chart(fig_act_pred, use_container_width=True, key="manual_act_vs_pred_cat_chart")

        with st.expander("🔍 View Raw Test Set Predictions Table", expanded=False):
            st.dataframe(eval_df, use_container_width=True)

    with tab_importance:
        st.markdown("#### **Top Predictive Features (Gini Gain / Relative Weight)**")
        fig_imp = plot_feature_importance_bar_chart(train_res["feature_importances"])
        st.plotly_chart(fig_imp, use_container_width=True, key="manual_feat_imp_chart")

    with tab_scorecard:
        st.markdown("#### **Model Performance Verification & Telemetry**")
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)

        if not metrics.get("is_classification", False):
            with s_col1:
                st.metric("Mean Absolute Error (MAE)", f"{metrics['mae']:.2f}")
            with s_col2:
                st.metric("Root Mean Squared Error (RMSE)", f"{metrics['rmse']:.2f}")
            with s_col3:
                st.metric("Coefficient of Determination (R²)", f"{metrics['r2']:.3f}")
            with s_col4:
                st.metric("Test Holdout Samples", f"{metrics['test_samples']} rows")
        else:
            with s_col1:
                st.metric("Accuracy Score", f"{metrics['accuracy_pct']:.1f}%")
            with s_col2:
                st.metric("Weighted Precision", f"{metrics['precision']:.3f}")
            with s_col3:
                st.metric("Weighted Recall", f"{metrics['recall']:.3f}")
            with s_col4:
                st.metric("Weighted F1-Score", f"{metrics['f1_score']:.3f}")

        st.markdown("---")
        st.markdown("##### **Model Metadata & Architecture Specifications**")
        st.markdown(
            f"""
            - **Algorithm Selected:** `{metrics['model_name']}`
            - **Supervised Task:** `{'Categorical Classification' if metrics['is_classification'] else 'Continuous Time-Series Regression'}`
            - **Training Set Size:** `{metrics['train_samples']} samples`
            - **Test Holdout Size:** `{metrics['test_samples']} samples` ({int(test_split_ratio * 100)}% chronological split)
            - **Engineered Input Dimensions:** `{metrics['features_count']} features`
            - **Temporal Leakage Protection:** Active (Strict Chronological Forward Split)
            """
        )

    # -------------------------------------------------------------------------
    # Section 5: Download Prediction Results & Cleaned Dataset
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 💾 **5. Export Predictions & Cleaned Dataset**")
    st.caption("Download verified prediction results and the preprocessed dataset in CSV or Excel formats.")

    d_col1, d_col2, d_col3, d_col4 = st.columns(4)

    # Export Forecast CSV
    csv_forecast_bytes = export_dataframe_to_csv(forecast_df)
    with d_col1:
        st.download_button(
            label="📥 Download Predictions (CSV)",
            data=csv_forecast_bytes,
            file_name=f"weather_nexus_forecast_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    # Export Forecast Excel
    xlsx_forecast_bytes = export_dataframe_to_excel(forecast_df, sheet_name="AI_Forecast")
    with d_col2:
        st.download_button(
            label="📊 Download Predictions (Excel)",
            data=xlsx_forecast_bytes,
            file_name=f"weather_nexus_forecast_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

    # Export Cleaned Dataset CSV
    csv_clean_bytes = export_dataframe_to_csv(clean_df)
    with d_col3:
        st.download_button(
            label="📥 Download Cleaned Data (CSV)",
            data=csv_clean_bytes,
            file_name=f"weather_nexus_cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    # Export Cleaned Dataset Excel
    xlsx_clean_bytes = export_dataframe_to_excel(clean_df, sheet_name="Cleaned_Weather_Data")
    with d_col4:
        st.download_button(
            label="📊 Download Cleaned Data (Excel)",
            data=xlsx_clean_bytes,
            file_name=f"weather_nexus_cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
