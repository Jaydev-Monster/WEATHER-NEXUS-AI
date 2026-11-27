"""
WEATHER NEXUS AI — Feature 5: What-If Weather Simulator
Atmospheric Scenario Sandbox & Hypothetical Stress-Testing Lab
"""
import sys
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
    ALERT_THRESHOLDS,
    SIMULATOR_SCENARIOS,
    inject_custom_css
)
from src.simulator import (
    simulate_weather_scenario,
    compute_heat_index,
    compute_wind_chill,
    compute_severe_threat_index,
    compute_outdoor_event_feasibility,
    compute_wildfire_risk_index,
    plot_scenario_radar_chart
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"What-If Simulator | {APP_TITLE.split('—')[0].strip()}",
    page_icon="🧪",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-amber">⚠️ SYNTHETIC SIMULATION ENVIRONMENT</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    🧪 What-If Weather Simulator
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Stress-test biological comfort indices, severe weather threat multipliers, and threshold breaches under hypothetical atmospheric anomalies.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-purple">MATHEMATICAL MODELING</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Zero Forecast Claim</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Mandatory Simulation Honesty Disclaimer
st.markdown(
    """
    <div class="alert-banner alert-banner-warning" style="margin-bottom: 24px;">
        <span style="font-size: 1.8rem;">⚠️</span>
        <div>
            <strong>HYPOTHETICAL SIMULATION NOTICE:</strong> All values, threat indices, and threshold warnings computed in this lab are synthetic mathematical simulations. They are strictly non-forecast experiments designed to evaluate sensitivity to hypothetical climate extremes.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar: Scenario Selection & Slider Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎛️ **Scenario Presets**")
    scenario_keys = list(SIMULATOR_SCENARIOS.keys()) if SIMULATOR_SCENARIOS else ["Baseline Atmosphere"]
    preset_choice = st.selectbox(
        "Load Preset Scenario",
        scenario_keys,
        index=0
    )
    p_info = SIMULATOR_SCENARIOS.get(preset_choice, {
        "temp_delta": 0.0,
        "rain_delta": 0.0,
        "wind_delta": 0.0,
        "humidity_delta": 0.0,
        "desc": "Baseline scenario"
    })
    st.caption(f"ℹ️ {p_info.get('desc', 'Atmospheric Scenario Preset')}")

    st.markdown("---")
    st.markdown("### 🧪 **Hypothetical Atmospheric Inputs**")

    # Baseline defaults safely clamped to slider boundaries
    base_t = max(-25.0, min(52.0, 24.0 + float(p_info.get("temp_delta", 0.0))))
    base_r = max(0.0, min(120.0, 0.0 + float(p_info.get("rain_delta", 0.0))))
    base_w = max(0.0, min(130.0, 14.0 + float(p_info.get("wind_delta", 0.0))))
    base_h = max(10.0, min(100.0, 60.0 + float(p_info.get("humidity_delta", 0.0))))

    sim_temp = st.slider("Hypothetical Temperature (°C)", min_value=-25.0, max_value=52.0, value=float(round(base_t, 1)), step=0.5)
    sim_rain = st.slider("Hypothetical Rainfall (mm/day)", min_value=0.0, max_value=120.0, value=float(round(base_r, 1)), step=1.0)
    sim_wind = st.slider("Hypothetical Wind Speed (km/h)", min_value=0.0, max_value=130.0, value=float(round(base_w, 1)), step=1.0)
    sim_humidity = st.slider("Hypothetical Relative Humidity (%)", min_value=10.0, max_value=100.0, value=float(round(base_h, 1)), step=1.0)

    st.markdown("---")
    st.markdown("### ⚙️ **Configurable Hazard Thresholds**")
    def_heat = float(ALERT_THRESHOLDS.get("high_temperature", {}).get("default", 35.0)) if isinstance(ALERT_THRESHOLDS, dict) else 35.0
    def_cold = float(ALERT_THRESHOLDS.get("low_temperature", {}).get("default", 5.0)) if isinstance(ALERT_THRESHOLDS, dict) else 5.0
    def_rain = float(ALERT_THRESHOLDS.get("heavy_rainfall", {}).get("default", 20.0)) if isinstance(ALERT_THRESHOLDS, dict) else 20.0
    def_wind = float(ALERT_THRESHOLDS.get("strong_wind", {}).get("default", 40.0)) if isinstance(ALERT_THRESHOLDS, dict) else 40.0

    th_heat = st.number_input("Heat Advisory Threshold (°C)", value=def_heat, step=1.0)
    th_cold = st.number_input("Cold Freeze Threshold (°C)", value=def_cold, step=1.0)
    th_rain = st.number_input("Heavy Rain Threshold (mm)", value=def_rain, step=1.0)
    th_wind = st.number_input("Gale Wind Threshold (km/h)", value=def_wind, step=1.0)

    active_th = {
        "high_temp": float(th_heat),
        "low_temp": float(th_cold),
        "heavy_rain": float(th_rain),
        "strong_wind": float(th_wind)
    }

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Command Center](app)")
    st.markdown("- [⚡ StormVision AI](pages/5_⚡_StormVision_AI)")
    st.markdown("- [🏃 Weather Life Assistant](pages/7_Weather_Life_Assistant)")
    st.markdown("- [⏳ Weather Time Machine](pages/1_📊_Historical_Analytics)")

# -----------------------------------------------------------------------------
# Execute Simulation
# -----------------------------------------------------------------------------
sim_results = simulate_weather_scenario(
    name=f"Custom: {preset_choice}",
    temp_c=sim_temp,
    rain_mm=sim_rain,
    wind_kmh=sim_wind,
    humidity_pct=sim_humidity,
    custom_thresholds=active_th
)

# -----------------------------------------------------------------------------
# Metric Impact Cards
# -----------------------------------------------------------------------------
m_col1, m_col2, m_col3, m_col4 = st.columns(4)

with m_col1:
    hi = sim_results["heat_index"]
    hi_delta = round(hi - sim_temp, 1)
    hi_color = "#f87171" if hi >= 38.0 else "#fbbf24" if hi >= 30.0 else "#38bdf8"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Simulated Heat Index</div>
            <div class="metric-value" style="color: {hi_color};">
                {hi:.1f}<span style="font-size: 1.2rem;">°C</span>
            </div>
            <div class="metric-sub">Apparent felt heat (Δ {hi_delta:+.1f}°C vs air)</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m_col2:
    wc = sim_results["wind_chill"]
    wc_color = "#38bdf8" if wc <= 5.0 else "#94a3b8"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Simulated Wind Chill</div>
            <div class="metric-value" style="color: {wc_color};">
                {wc:.1f}<span style="font-size: 1.2rem;">°C</span>
            </div>
            <div class="metric-sub">Convective wind cooling on skin</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m_col3:
    swti = sim_results["threat_index"]
    swti_color = "#f87171" if swti >= 65 else "#fbbf24" if swti >= 35 else "#34d399"
    risk_cat = sim_results.get("risk_category", "NORMAL")
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Severe Threat Index</div>
            <div class="metric-value" style="color: {swti_color};">
                {swti:.0f}<span style="font-size: 1.2rem; color: #94a3b8;">/100</span>
            </div>
            <div class="metric-sub">{risk_cat} Hazard Tier</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m_col4:
    feas = sim_results["event_feasibility"]
    feas_color = "#34d399" if feas >= 70 else "#fbbf24" if feas >= 40 else "#f87171"
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Outdoor Event Viability</div>
            <div class="metric-value" style="color: {feas_color};">
                {feas:.0f}<span style="font-size: 1.2rem; color: #94a3b8;">%</span>
            </div>
            <div class="metric-sub">Weather feasibility score</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# Threshold Breach Diagnosis
# -----------------------------------------------------------------------------
st.markdown("### 📋 **Simulated Threshold Breach Evaluation**")

b_col1, b_col2 = st.columns([1.5, 2.5])

with b_col1:
    breach_count = len(sim_results["threshold_breaches"])
    st.markdown(
        f"""
        <div class="metric-card" style="text-align: center;">
            <div class="metric-title">Breached Configured Thresholds</div>
            <div class="metric-value" style="color: {'#f87171' if sim_results['breaches'] else '#34d399'}; font-size: 3rem;">
                {breach_count}
            </div>
            <div class="metric-sub">Out of 4 monitored parameters</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with b_col2:
    if sim_results["threshold_breaches"]:
        for breach_msg in sim_results["threshold_breaches"]:
            st.markdown(
                f"""
                <div class="alert-banner alert-banner-severe" style="padding: 10px 16px; margin-bottom: 8px;">
                    <span>🚨</span>
                    <div><strong>SIMULATED BREACH:</strong> {breach_msg}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.markdown(
            """
            <div class="alert-banner alert-banner-info">
                <span>🛡️</span>
                <div><strong>NO BREACHES:</strong> Hypothetical atmospheric inputs remain comfortably within your customized baseline limits.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# Multi-Scenario Comparison Radar & Table
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 📊 **Scenario Comparison: Active Simulation vs. Presets**")

# Generate benchmark scenarios
benchmark_scenarios = [
    sim_results,
    simulate_weather_scenario("Baseline Reference", 24.0, 0.0, 12.0, 55.0, active_th),
    simulate_weather_scenario("Supercharged Heatwave", 38.0, 0.0, 20.0, 40.0, active_th),
    simulate_weather_scenario("Monsoon Cloudburst", 21.0, 50.0, 32.0, 85.0, active_th),
    simulate_weather_scenario("Arctic Freeze", -10.0, 2.0, 42.0, 50.0, active_th)
]

c_tab1, c_tab2 = st.tabs(["🕸️ Multi-Dimensional Radar Comparison", "📋 Detailed Scenario Comparison Table"])

with c_tab1:
    fig_radar = plot_scenario_radar_chart(benchmark_scenarios)
    st.plotly_chart(fig_radar, use_container_width=True, key="what_if_simulator_radar_chart")

with c_tab2:
    table_rows = []
    for sc in benchmark_scenarios:
        if isinstance(sc, dict):
            table_rows.append({
                "Scenario": sc.get("scenario_name", "Scenario"),
                "Air Temp (°C)": sc.get("temperature", 0.0),
                "Rain (mm)": sc.get("rain", 0.0),
                "Wind (km/h)": sc.get("wind_speed", 0.0),
                "Humidity (%)": sc.get("humidity", 0.0),
                "Heat Index (°C)": sc.get("heat_index", 0.0),
                "Threat Index (0-100)": sc.get("threat_index", 0.0),
                "Outdoor Feasibility (%)": sc.get("event_feasibility", 0.0),
                "Wildfire Risk (0-100)": sc.get("wildfire_risk", 0.0),
                "Threshold Breaches": sc.get("breach_count", 0)
            })
    comp_df = pd.DataFrame(table_rows)
    st.dataframe(comp_df, use_container_width=True)
