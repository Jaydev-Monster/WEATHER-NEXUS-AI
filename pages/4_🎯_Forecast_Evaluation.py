"""
AtmosphereIQ - Forecast Verification & Accuracy Evaluation
Final-Year BCA (Data Science) Project
Validates past forecast snapshots against ground-truth actual observations, computes MAE, RMSE, MBE,
and analyzes forecast lead-time accuracy degradation.
"""
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    APP_TITLE,
    SAMPLE_DATA_PATH,
    inject_custom_css
)
from src.evaluation import (
    align_forecast_with_actuals,
    analyze_horizon_decay
)
from src.database import (
    get_forecast_snapshots,
    get_historical_records,
    get_locations
)
from src.visualizations import PLOT_THEME

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"Forecast Verification | {APP_TITLE.split('—')[0].strip()}",
    page_icon="🎯",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-cyan"><span class="pulse-dot"></span> GROUND-TRUTH VERIFICATION</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    🎯 Forecast Verification & Accuracy Lab
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Match past forecast snapshots against actual ground-truth observations, track MAE, RMSE, MBE bias, and analyze lead-time accuracy degradation.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-amber">HORIZON DECAY AUDIT</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Day 1 to Day 7 Lead Times</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar: Target Variable & Source Selection
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎯 **Verification Target**")
    target_var = st.selectbox(
        "Evaluation Variable",
        ["temp_max", "temp_min", "temp_mean", "precipitation", "wind_speed"],
        format_func=lambda x: {
            "temp_max": "Max Temperature (°C)",
            "temp_min": "Min Temperature (°C)",
            "temp_mean": "Mean Temperature (°C)",
            "precipitation": "Precipitation (mm)",
            "wind_speed": "Wind Speed (km/h)"
        }.get(x, x)
    )

    st.markdown("### 📂 **Data Source**")
    eval_source = st.radio(
        "Evaluation Source",
        ["Benchmark Simulation Engine", "Stored Database Snapshots"],
        index=0
    )

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Home Dashboard](app)")
    st.markdown("- [📊 Historical Analytics](pages/1_📊_Historical_Analytics)")
    st.markdown("- [🤖 ML Forecasting](pages/2_🤖_Machine_Learning_Forecasting)")
    st.markdown("- [🧹 Data Cleaner](pages/3_🧹_Data_Management_&_Cleaning)")

# -----------------------------------------------------------------------------
# Benchmark Generator Helper
# -----------------------------------------------------------------------------
def generate_benchmark_verification_data() -> tuple:
    """Generate paired forecast snapshots and actuals across horizons 1-7 for demonstration."""
    if not SAMPLE_DATA_PATH.exists():
        return pd.DataFrame(), pd.DataFrame()

    actual_df = pd.read_csv(SAMPLE_DATA_PATH)
    actual_df["date"] = pd.to_datetime(actual_df["date"])
    actual_df = actual_df.sort_values("date").reset_index(drop=True).tail(180)

    # Simulate forecasts generated with increasing error variance per lead day
    snapshots = []
    for _, row in actual_df.iterrows():
        tgt_date = row["date"]
        # Generate horizons 1 to 7
        for h in [1, 2, 3, 4, 5, 6, 7]:
            gen_date = tgt_date - timedelta(days=h)
            # Atmospheric forecast error grows with lead horizon
            error_scale = 0.7 + 0.35 * h
            bias = 0.2  # Slight mild overprediction bias

            s_item = {
                "forecast_generated_date": gen_date.strftime("%Y-%m-%d"),
                "target_date": tgt_date.strftime("%Y-%m-%d"),
                "forecast_horizon_days": h,
                "temp_max": round(row["temp_max"] + bias + np.random.normal(0, error_scale), 1) if pd.notna(row.get("temp_max")) else None,
                "temp_min": round(row["temp_min"] + np.random.normal(0, error_scale * 0.8), 1) if pd.notna(row.get("temp_min")) else None,
                "temp_mean": round(row["temp_mean"] + np.random.normal(0, error_scale * 0.7), 1) if pd.notna(row.get("temp_mean")) else None,
                "precipitation": round(max(0.0, row["precipitation"] + np.random.normal(0, error_scale * 1.5)), 1) if pd.notna(row.get("precipitation")) else 0.0,
                "wind_speed": round(max(0.0, row["wind_speed"] + np.random.normal(0, error_scale * 1.2)), 1) if pd.notna(row.get("wind_speed")) else None
            }
            snapshots.append(s_item)

    forecast_df = pd.DataFrame(snapshots)
    return forecast_df, actual_df

# -----------------------------------------------------------------------------
# Data Loading & Alignment
# -----------------------------------------------------------------------------
forecast_df = pd.DataFrame()
actual_df = pd.DataFrame()
source_description = ""

if eval_source == "Benchmark Simulation Engine":
    forecast_df, actual_df = generate_benchmark_verification_data()
    source_description = "Benchmark Climatological Verification Engine (180 Observations × 7 Lead Horizons)"

elif eval_source == "Stored Database Snapshots":
    forecast_df = get_forecast_snapshots()
    actual_df = get_historical_records()
    source_description = "Stored SQLite Database Snapshots & Historical Actuals"
    if forecast_df.empty:
        st.warning("No forecast snapshots found in SQLite database. Switch to 'Benchmark Simulation Engine' to test verification metrics.")

# -----------------------------------------------------------------------------
# Main Evaluation View
# -----------------------------------------------------------------------------
if forecast_df.empty or actual_df.empty:
    st.info("👈 No evaluation data available. Please select the Benchmark Simulation Engine from the sidebar.")
else:
    # Run alignment
    merged_df, summary = align_forecast_with_actuals(
        forecast_df=forecast_df,
        actual_df=actual_df,
        variable=target_var
    )

    if "error" in summary or merged_df.empty:
        st.error(f"Alignment Error: {summary.get('error', 'No overlapping records found.')}")
        st.stop()

    st.markdown(
        f"""
        <div class="alert-banner alert-banner-info">
            <span>🎯</span>
            <div>
                <strong>Evaluation Dataset:</strong> {source_description} &nbsp;•&nbsp; 
                <strong>Matched Records:</strong> {summary.get('matched_days', len(merged_df)):,} paired forecast-actual dates &nbsp;•&nbsp; 
                <strong>Target Metric:</strong> <code>{target_var}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 4 Core Verification Metric Cards
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        mae_val = summary.get("MAE", 0.0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Mean Absolute Error (MAE)</div>
                <div class="metric-value">{mae_val:.2f}</div>
                <div class="metric-sub">Average magnitude of deviation</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        rmse_val = summary.get("RMSE", 0.0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Root Mean Squared Error (RMSE)</div>
                <div class="metric-value" style="color: #fbbf24;">{rmse_val:.2f}</div>
                <div class="metric-sub">Penalizes large forecast errors</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        mbe_val = summary.get("MBE", 0.0)
        bias_label = "Slight Over-forecasting" if mbe_val > 0 else "Slight Under-forecasting" if mbe_val < 0 else "Unbiased"
        bias_color = "#38bdf8" if abs(mbe_val) < 0.2 else "#fb923c"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Mean Bias Error (MBE)</div>
                <div class="metric-value" style="color: {bias_color};">{mbe_val:+.2f}</div>
                <div class="metric-sub">{bias_label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m4:
        max_over = summary.get("max_overprediction", 0.0)
        max_under = summary.get("max_underprediction", 0.0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Peak Discrepancies</div>
                <div class="metric-value" style="font-size: 1.5rem; color: #f87171;">
                    +{max_over:.1f} / {max_under:.1f}
                </div>
                <div class="metric-sub">Max over / under error</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------------------
    # Lead-Time Horizon Accuracy Decay Analysis
    # -------------------------------------------------------------------------
    st.markdown("### 📉 **Forecast Horizon Degradation Analysis (Lead Time Day 1 to 7)**")
    decay_df = analyze_horizon_decay(merged_df, variable=target_var)

    if not decay_df.empty:
        col_d1, col_d2 = st.columns([2.5, 1.5])

        with col_d1:
            fig_decay = go.Figure()

            fig_decay.add_trace(go.Scatter(
                x=decay_df["forecast_horizon_days"],
                y=decay_df["MAE"],
                name="MAE (Average Error)",
                mode="lines+markers",
                line={"color": "#38bdf8", "width": 3},
                marker={"size": 8}
            ))

            fig_decay.add_trace(go.Scatter(
                x=decay_df["forecast_horizon_days"],
                y=decay_df["RMSE"],
                name="RMSE (Root Mean Square)",
                mode="lines+markers",
                line={"color": "#fbbf24", "width": 2.5, "dash": "dash"},
                marker={"size": 7}
            ))

            fig_decay.update_layout(
                **PLOT_THEME,
                title="<b>Forecast Error vs. Lead Horizon (Days Ahead)</b>",
                xaxis_title="Forecast Lead Time (Days Ahead)",
                yaxis_title=f"Error Metric ({target_var})",
                xaxis={"tickmode": "linear", "tick0": 1, "dtick": 1}
            )
            st.plotly_chart(fig_decay, use_container_width=True, key="forecast_eval_lead_decay_chart")

        with col_d2:
            st.markdown("#### **Horizon Metrics Breakdown**")
            st.dataframe(decay_df, use_container_width=True)
            st.caption("As expected in atmospheric physics, numerical weather prediction errors compound and grow as the lead horizon extends from Day 1 to Day 7.")

    # -------------------------------------------------------------------------
    # Error Residuals & Distribution
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 📊 **Error Distribution & Timeline Residuals**")

    t_col1, t_col2 = st.columns(2)

    with t_col1:
        # Error distribution histogram
        fig_hist = px.histogram(
            merged_df,
            x="signed_error",
            nbins=30,
            color_discrete_sequence=["#06b6d4"],
            labels={"signed_error": f"Signed Error ({target_var} Forecast - Actual)"},
            title="<b>Forecast Error Distribution (Residuals)</b>"
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="#ffffff", annotation_text="Ideal Zero Error")
        fig_hist.update_layout(**PLOT_THEME)
        st.plotly_chart(fig_hist, use_container_width=True, key="forecast_eval_residuals_hist_chart")

    with t_col2:
        # Scatter of Forecast vs Actual
        fig_scat = go.Figure()
        f_vals = merged_df[f"{target_var}_forecast"]
        a_vals = merged_df[f"{target_var}_actual"]
        min_v = min(float(f_vals.min()), float(a_vals.min())) - 1
        max_v = max(float(f_vals.max()), float(a_vals.max())) + 1

        fig_scat.add_trace(go.Scatter(
            x=[min_v, max_v], y=[min_v, max_v],
            name="Perfect Forecast (y = x)",
            mode="lines",
            line={"color": "#64748b", "dash": "dash"}
        ))

        fig_scat.add_trace(go.Scatter(
            x=a_vals, y=f_vals,
            name="Forecast vs Actual",
            mode="markers",
            marker={"color": "#38bdf8", "opacity": 0.6, "size": 6}
        ))

        fig_scat.update_layout(
            **PLOT_THEME,
            title="<b>Observed vs. Forecast Values</b>",
            xaxis_title="Actual Ground-Truth Observation",
            yaxis_title="Forecast Prediction",
            xaxis={"range": [min_v, max_v]},
            yaxis={"range": [min_v, max_v]}
        )
        st.plotly_chart(fig_scat, use_container_width=True, key="forecast_eval_actual_vs_forecast_scatter_chart")

    # Raw aligned table
    with st.expander("🔍 **Inspect Raw Aligned Forecast vs. Actual Observation Table**"):
        st.dataframe(merged_df.head(100), use_container_width=True)
