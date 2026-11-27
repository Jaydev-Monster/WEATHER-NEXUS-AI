"""
WEATHER NEXUS AI — Feature 6: Weather Life Assistant
Explainable Atmospheric Lifestyle Recommendations & Transit Guidance
"""
import sys
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    APP_TITLE,
    DEFAULT_CITIES,
    inject_custom_css,
    PLOT_THEME
)
from src.weather_api import fetch_weather_forecast
from src.life_assistant import generate_activity_recommendations

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"Life Assistant | {APP_TITLE.split('—')[0].strip()}",
    page_icon="🏃",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-emerald">EXPLAINABLE INTELLIGENCE</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    🏃 Weather Life Assistant
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Context-aware outdoor sports windows, rain-aware commute buffers, and thermal clothing advice powered by forecast telemetry.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-cyan">LIFESTYLE ADVISORY</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Heuristic Guidance Only</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Non-guaranteed Safety Disclaimer
st.markdown(
    """
    <div class="alert-banner alert-banner-info" style="margin-bottom: 24px;">
        <span style="font-size: 1.6rem;">ℹ️</span>
        <div>
            <strong>Advisory Notice:</strong> Recommendations presented by Weather Life Assistant are explainable lifestyle heuristics derived from numerical atmospheric predictions. They do not constitute guaranteed safety directives or emergency instructions.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar: Location Target
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📍 **Target Location**")
    chosen_city = st.selectbox("Select City", list(DEFAULT_CITIES.keys()), index=0)
    city_meta = DEFAULT_CITIES[chosen_city]
    lat = city_meta["latitude"]
    lon = city_meta["longitude"]
    tz = city_meta["timezone"]

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Command Center](app)")
    st.markdown("- [⚡ StormVision AI](pages/5_⚡_StormVision_AI)")
    st.markdown("- [🧪 What-If Simulator](pages/6_What_If_Simulator)")
    st.markdown("- [⏳ Weather Time Machine](pages/1_📊_Historical_Analytics)")

# -----------------------------------------------------------------------------
# Telemetry Retrieval
# -----------------------------------------------------------------------------
with st.spinner(f"Synthesizing forecast models for {chosen_city}..."):
    try:
        weather_res = fetch_weather_forecast(latitude=lat, longitude=lon, timezone=tz, forecast_days=7)
    except Exception:
        weather_res = None

if not weather_res or not weather_res.get("success"):
    from app import load_sample_fallback_data
    weather_res = load_sample_fallback_data()

current = weather_res.get("current", {})
daily_df = weather_res.get("daily_df", pd.DataFrame())
hourly_df = weather_res.get("hourly_df", pd.DataFrame())

# Generate Heuristic Life Advice
life_output = generate_activity_recommendations(current=current, hourly_df=hourly_df, daily_df=daily_df)
recommendations = life_output.get("recommendations", [])

# -----------------------------------------------------------------------------
# Atmospheric Context Overview Cards
# -----------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)

with c1:
    t = current.get("temperature", 24.0)
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Ambient Air Temp</div>
            <div class="metric-value">{t:.1f}<span style="font-size: 1.2rem; color: #38bdf8;">°C</span></div>
            <div class="metric-sub">{current.get('condition', 'Variable')}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    fl = current.get("feels_like", t)
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Apparent Felt Temp</div>
            <div class="metric-value" style="color: #fbbf24;">{fl:.1f}<span style="font-size: 1.2rem;">°C</span></div>
            <div class="metric-sub">Thermoregulation index</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c3:
    r_prob = daily_df.iloc[0].get("precip_probability", 0) if not daily_df.empty else 0
    r_val = daily_df.iloc[0].get("precipitation", 0.0) if not daily_df.empty else 0.0
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Precipitation Risk</div>
            <div class="metric-value" style="color: #00f0ff;">{r_prob:.0f}<span style="font-size: 1.2rem;">%</span></div>
            <div class="metric-sub">Expected rain: {r_val:.1f} mm</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c4:
    w = current.get("wind_speed", 12.0)
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Surface Wind</div>
            <div class="metric-value" style="color: #a855f7;">{w:.1f}<span style="font-size: 1.2rem;"> km/h</span></div>
            <div class="metric-sub">Convective airflow</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# Recommendation Cards with Full Explanations
# -----------------------------------------------------------------------------
st.markdown("### 💡 **Explainable Activity & Routine Recommendations**")

for rec in recommendations:
    st_val = rec["status"]
    if st_val in ["OPTIMAL", "SMOOTH", "NOT REQUIRED", "COMFORTABLE CASUAL", "MODERATE / LOW UV"]:
        border_c = "rgba(16, 185, 129, 0.45)"
        badge_c = "badge-emerald"
    elif st_val in ["CAUTION", "MODERATE IMPACT", "LIGHT LAYERING"]:
        border_c = "rgba(245, 158, 11, 0.45)"
        badge_c = "badge-amber"
    else:
        border_c = "rgba(239, 68, 68, 0.45)"
        badge_c = "badge-red"

    st.markdown(
        f"""
        <div class="metric-card" style="border-color: {border_c};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 1.8rem;">{rec['icon']}</span>
                    <strong style="color: #f8fafc; font-size: 1.15rem;">{rec['category']}</strong>
                </div>
                <span class="custom-badge {badge_c}">{rec['status']}</span>
            </div>
            <div style="color: #f8fafc; font-size: 1rem; font-weight: 600; margin-top: 6px;">
                👉 {rec['action']}
            </div>
            <div style="margin-top: 8px; padding: 10px 14px; background: rgba(0, 0, 0, 0.25); border-radius: 8px; font-size: 0.85rem; color: #94a3b8; line-height: 1.4;">
                <strong style="color: #38bdf8;">Meteorological Explanation:</strong> {rec['reasoning']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# Hourly Activity Suitability Index (Next 24 Hours)
# -----------------------------------------------------------------------------
if not hourly_df.empty:
    st.markdown("---")
    st.markdown("### ⏱️ **Next 24-Hour Outdoor Activity Suitability Timeline**")

    h_sub = hourly_df.head(24).copy()
    scores = []
    for _, row in h_sub.iterrows():
        temp = float(row.get("temperature", 22.0))
        rain_prob = float(row.get("precip_probability", 0))
        wind = float(row.get("wind_speed", 10))

        # 100 baseline
        sc = 100.0
        # Deductions
        sc -= rain_prob * 0.7
        if temp < 14.0: sc -= (14.0 - temp) * 3.5
        elif temp > 24.0: sc -= (temp - 24.0) * 3.5
        if wind > 18.0: sc -= (wind - 18.0) * 1.5
        scores.append(max(5.0, min(100.0, round(sc, 1))))

    h_sub["suitability_score"] = scores

    fig_life = go.Figure()

    fig_life.add_trace(go.Scatter(
        x=h_sub["time"],
        y=h_sub["suitability_score"],
        name="Activity Suitability Score",
        mode="lines+markers",
        line=dict(color="#34d399", width=2.8),
        marker=dict(size=7, color="#00f0ff"),
        fill="tozeroy",
        fillcolor="rgba(16, 185, 129, 0.12)",
        hovertemplate="<b>Time:</b> %{x|%a %H:%M}<br><b>Suitability:</b> %{y:.0f}/100<extra></extra>"
    ))

    fig_life.update_layout(
        **PLOT_THEME,
        title="<b>Hourly Outdoor Activity Feasibility Index (0 - 100)</b>",
        xaxis_title="Time",
        yaxis_title="Suitability Index (100 = Optimal)",
        yaxis=dict(range=[0, 105]),
        hovermode="x unified"
    )

    st.plotly_chart(fig_life, use_container_width=True, key="weather_life_assistant_diurnal_chart")
