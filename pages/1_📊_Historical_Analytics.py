"""
AtmosphereIQ - Historical Weather Analytics & Pattern Engine
Final-Year BCA (Data Science) Project
Explores historical trends, seasonal distributions, monthly aggregations, and extreme weather events.
"""
import sys
from datetime import datetime, date, timedelta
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
    DEFAULT_CITIES,
    SAMPLE_DATA_PATH,
    inject_custom_css
)
from src.weather_api import fetch_historical_weather
from src.analytics import (
    compute_summary_statistics,
    aggregate_monthly_weather,
    aggregate_seasonal_weather,
    detect_extreme_weather_events,
    calculate_correlation_matrix
)
from src.visualizations import (
    plot_temperature_trends,
    plot_temperature_range_band,
    plot_precipitation_bars,
    plot_humidity_and_wind,
    plot_monthly_aggregations,
    plot_correlation_heatmap,
    plot_seasonal_distribution
)
from src.database import (
    get_historical_records,
    save_historical_records,
    get_locations
)
from src.timemachine import (
    build_past_present_future_timeline,
    compute_year_over_year_analysis,
    plot_yoy_comparison_chart
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"Weather Time Machine | {APP_TITLE.split('—')[0].strip()}",
    page_icon="⏳",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    """
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-cyan">CHRONO-CLIMATIC SURVEILLANCE</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    ⏳ Weather Time Machine & Historical Analytics
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Reconstruct historical ground-truth observations, track Year-over-Year (YoY) variances, and align past climatology with future numerical forecasts.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-purple">TIME-SERIES ARCHIVE</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Ground-Truth vs. Projections</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Data Source Selection
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🗂️ **Data Source Selection**")
    source_type = st.radio(
        "Choose Data Source",
        ["Benchmark Sample Dataset", "Live Open-Meteo Archive API", "Stored SQLite Records"],
        index=0
    )

    df_history = pd.DataFrame()
    data_label = ""

    if source_type == "Benchmark Sample Dataset":
        if SAMPLE_DATA_PATH.exists():
            try:
                df_history = pd.read_csv(SAMPLE_DATA_PATH)
                df_history["date"] = pd.to_datetime(df_history["date"])
                data_label = "Benchmark Sample Dataset (Bengaluru 2-Year Record)"
                st.success("Loaded benchmark historical dataset.")
            except Exception as e:
                st.error(f"Error loading sample dataset: {e}")
        else:
            st.warning("Sample dataset not found on disk.")

    elif source_type == "Live Open-Meteo Archive API":
        st.markdown("#### **Location & Date Parameters**")
        city_choice = st.selectbox("Select Target City", list(DEFAULT_CITIES.keys()), index=0)
        c_info = DEFAULT_CITIES[city_choice]
        lat = c_info["latitude"]
        lon = c_info["longitude"]
        tz = c_info["timezone"]

        # Date range picker
        today = date.today()
        default_start = today - timedelta(days=365)
        default_end = today - timedelta(days=2)  # Open-Meteo archive has ~2 day lag for finalized archive

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            start_d = st.date_input("Start Date", value=default_start, min_value=date(1980, 1, 1), max_value=default_end)
        with d_col2:
            end_d = st.date_input("End Date", value=default_end, min_value=date(1980, 1, 1), max_value=default_end)

        if st.button("Fetch Historical Archive", use_container_width=True):
            if start_d >= end_d:
                st.error("Start Date must be before End Date.")
            else:
                with st.spinner(f"Querying Open-Meteo Archive for {city_choice}..."):
                    raw_df, err = fetch_historical_weather(
                        latitude=lat,
                        longitude=lon,
                        start_date=start_d.strftime("%Y-%m-%d"),
                        end_date=end_d.strftime("%Y-%m-%d"),
                        timezone=tz
                    )
                if raw_df is not None and not raw_df.empty:
                    st.session_state["fetched_historical_df"] = raw_df
                    st.session_state["fetched_city_name"] = city_choice
                    st.success(f"Retrieved {len(raw_df)} historical observation records!")
                else:
                    st.error(f"Failed to fetch historical data: {err}")

        # Check session state
        if "fetched_historical_df" in st.session_state:
            df_history = st.session_state["fetched_historical_df"].copy()
            data_label = f"Live Archive: {st.session_state.get('fetched_city_name', city_choice)}"

    elif source_type == "Stored SQLite Records":
        saved_locs = get_locations()
        if saved_locs:
            loc_names = [loc["name"] for loc in saved_locs]
            selected_loc = st.selectbox("Select Saved Location", loc_names)
            df_history = get_historical_records(location_name=selected_loc)
            data_label = f"SQLite Database: {selected_loc}"
            if df_history.empty:
                st.info(f"No records stored yet for '{selected_loc}'. Save records from live fetch or sample data.")
        else:
            st.info("No saved locations found in database. You can save live data from the home dashboard.")

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Home Dashboard](app)")
    st.markdown("- [🤖 ML Forecasting](pages/2_🤖_Machine_Learning_Forecasting)")
    st.markdown("- [🧹 Data Cleaner](pages/3_🧹_Data_Management_&_Cleaning)")
    st.markdown("- [🎯 Forecast Evaluation](pages/4_🎯_Forecast_Evaluation)")

# -----------------------------------------------------------------------------
# Main Dashboard View
# -----------------------------------------------------------------------------
if df_history is None or df_history.empty:
    st.info("👈 Please select or fetch a dataset from the sidebar to begin exploration.")
else:
    # Ensure date is parsed
    df_history["date"] = pd.to_datetime(df_history["date"])
    df_history = df_history.sort_values("date").reset_index(drop=True)

    # Dataset Banner
    min_date = df_history["date"].min().strftime("%b %d, %Y")
    max_date = df_history["date"].max().strftime("%b %d, %Y")
    total_records = len(df_history)

    st.markdown(
        f"""
        <div class="alert-banner alert-banner-info">
            <span style="font-size: 1.5rem;">📂</span>
            <div style="flex-grow: 1;">
                <strong>Dataset:</strong> {data_label} &nbsp;•&nbsp; 
                <strong>Range:</strong> {min_date} to {max_date} &nbsp;•&nbsp; 
                <strong>Observations:</strong> {total_records:,} daily records
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 4 Quick Metric Cards
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        avg_temp = df_history["temp_mean"].mean() if "temp_mean" in df_history.columns else df_history["temp_max"].mean()
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Mean Temperature</div>
                <div class="metric-value">{avg_temp:.1f}°C</div>
                <div class="metric-sub">Over period of record</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with q2:
        max_record = df_history["temp_max"].max() if "temp_max" in df_history.columns else np.nan
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Historical Peak</div>
                <div class="metric-value" style="color: #f87171;">{max_record:.1f}°C</div>
                <div class="metric-sub">Maximum recorded temp</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with q3:
        min_record = df_history["temp_min"].min() if "temp_min" in df_history.columns else np.nan
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Historical Low</div>
                <div class="metric-value" style="color: #38bdf8;">{min_record:.1f}°C</div>
                <div class="metric-sub">Minimum recorded temp</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with q4:
        total_prcp = df_history["precipitation"].sum() if "precipitation" in df_history.columns else 0.0
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Total Cumulative Rain</div>
                <div class="metric-value" style="color: #06b6d4;">{total_prcp:.1f} mm</div>
                <div class="metric-sub">Aggregated precipitation</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------------------
    # Analytical Tabs: Weather Time Machine & Climatological Engines
    # -------------------------------------------------------------------------
    tab_timemachine, tab_trends, tab_stats, tab_monthly, tab_seasonal, tab_extremes, tab_corr = st.tabs([
        "⏳ Weather Time Machine & YoY",
        "📈 Temperature Trends",
        "📋 Summary Statistics",
        "📅 Monthly Aggregations",
        "🍂 Seasonal Patterns",
        "⚡ Extreme Weather Events",
        "🔬 Correlation Matrix"
    ])

    # Tab 0: Weather Time Machine
    with tab_timemachine:
        st.markdown("### ⏳ **Chrono-Atmospheric Alignment: Past Actuals vs. Present vs. Future Projections**")
        st.caption("Visually distinguish ground-truth observed history (solid line) from real-time current telemetry and future numerical forecast projections (dashed line).")

        # Create sample near-term forecast extension based on last available history for seamless demonstration
        last_hist_date = df_history["date"].max()
        f_dates = [last_hist_date + timedelta(days=i) for i in range(1, 8)]
        last_mean = float(df_history["temp_mean"].iloc[-1]) if "temp_mean" in df_history.columns and pd.notna(df_history["temp_mean"].iloc[-1]) else 24.0
        
        sim_forecast = pd.DataFrame({
            "date": f_dates,
            "temp_mean": [round(last_mean + np.sin(i) * 1.8, 1) for i in range(1, 8)],
            "precipitation": [0.0, 2.0, 12.0, 4.0, 0.0, 0.0, 1.5],
            "wind_speed": [12.0, 15.0, 22.0, 16.0, 11.0, 10.0, 13.0]
        })

        cur_mock = {
            "time": last_hist_date.strftime("%Y-%m-%d"),
            "temperature": last_mean,
            "condition": "Observed"
        }

        chrono_var = st.selectbox(
            "Time Machine Variable",
            ["temp_mean", "precipitation", "wind_speed"],
            format_func=lambda x: {"temp_mean": "Mean Temperature (°C)", "precipitation": "Precipitation (mm)", "wind_speed": "Wind Speed (km/h)"}.get(x, x),
            key="tm_var_select"
        )
        
        fig_time_align = build_past_present_future_timeline(
            historical_df=df_history.tail(90),
            current=cur_mock,
            forecast_df=sim_forecast,
            variable=chrono_var,
            var_label=chrono_var.replace("_", " ").title()
        )
        st.plotly_chart(fig_time_align, use_container_width=True, key="hist_analytics_time_align_chart")

        st.markdown("---")
        st.markdown("### 📅 **Year-over-Year (YoY) Climatological Differential**")
        yoy_df, yoy_meta = compute_year_over_year_analysis(df_history)

        if yoy_meta.get("has_yoy"):
            y1 = yoy_meta["previous_year"]
            y2 = yoy_meta["latest_year"]
            w_delta = yoy_meta["mean_temp_yoy_delta"]
            trend_label = "Warming Anomaly" if w_delta > 0 else "Cooling Anomaly" if w_delta < 0 else "Stationary"
            t_color = "#f87171" if w_delta > 0 else "#38bdf8"

            st.markdown(
                f"""
                <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(6, 182, 212, 0.3); border-radius: 12px; padding: 14px 20px; margin-bottom: 16px;">
                    <span class="custom-badge badge-cyan">YOY CLIMATE TREND ({y1} vs. {y2})</span>
                    <div style="font-size: 1.25rem; font-weight: 700; color: #f8fafc; margin-top: 6px;">
                        Mean Inter-Annual Shift: <span style="color: {t_color};">{w_delta:+.2f}°C</span> ({trend_label})
                    </div>
                    <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 4px;">
                        Compares matching calendar months across two distinct observation cycles to isolate climatological drift from seasonal variance.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            fig_yoy = plot_yoy_comparison_chart(yoy_df, yoy_meta)
            st.plotly_chart(fig_yoy, use_container_width=True, key="hist_analytics_yoy_comparison_chart")

            with st.expander("🔍 View Detailed Year-over-Year Monthly Differentials Table"):
                st.dataframe(yoy_df, use_container_width=True)
        else:
            st.info(f"ℹ️ {yoy_meta.get('message', 'Multi-year data required for YoY analysis.')} Upload multi-year records in Data Management or select a wider date range from Open-Meteo Archive.")

    # Tab 1: Trends
    with tab_trends:
        st.markdown("### **Temperature Time-Series & Diurnal Range**")
        fig_trend = plot_temperature_trends(df_history, title=f"Daily Max, Min & Mean Temperatures - {data_label}")
        st.plotly_chart(fig_trend, use_container_width=True, key="hist_analytics_temp_trends_chart")

        st.markdown("### **Diurnal Temperature Range Band (Min - Max Envelope)**")
        fig_band = plot_temperature_range_band(df_history, title="Diurnal Temperature Variation")
        st.plotly_chart(fig_band, use_container_width=True, key="hist_analytics_range_band_chart")

        st.markdown("### **Daily & Cumulative Precipitation Trends**")
        fig_precip = plot_precipitation_bars(df_history, title="Precipitation Timeline")
        st.plotly_chart(fig_precip, use_container_width=True, key="hist_analytics_precipitation_bars_chart")

        if "relative_humidity" in df_history.columns and "wind_speed" in df_history.columns:
            st.markdown("### **Atmospheric Moisture & Wind Velocity**")
            fig_hw = plot_humidity_and_wind(df_history, title="Relative Humidity and Wind Speed")
            st.plotly_chart(fig_hw, use_container_width=True, key="hist_analytics_humidity_wind_chart")

    # Tab 2: Statistics
    with tab_stats:
        st.markdown("### **Comprehensive Meteorological Statistical Profiling**")
        stats_dict = compute_summary_statistics(df_history)
        if stats_dict:
            stats_table = []
            for col_name, metrics in stats_dict.items():
                row_data = {
                    "Variable": col_name,
                    "Count": metrics.get("count"),
                    "Mean": metrics.get("mean"),
                    "Std Dev": metrics.get("std"),
                    "Min": metrics.get("min"),
                    "25% (Q1)": metrics.get("q25"),
                    "Median (Q2)": metrics.get("median"),
                    "75% (Q3)": metrics.get("q75"),
                    "Max": metrics.get("max")
                }
                stats_table.append(row_data)

            stats_df = pd.DataFrame(stats_table)
            st.dataframe(stats_df, use_container_width=True)

            if "precipitation" in stats_dict:
                p_meta = stats_dict["precipitation"]
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Total Rainfall Sum", f"{p_meta.get('total_sum', 0):.1f} mm")
                with c2:
                    st.metric("Rainy Days (>0.1mm)", f"{p_meta.get('rainy_days', 0)} days")
                with c3:
                    st.metric("Heavy Rain Days (≥20mm)", f"{p_meta.get('heavy_rain_days', 0)} days")
        else:
            st.info("No numeric columns available to compute statistics.")

    # Tab 3: Monthly Aggregations
    with tab_monthly:
        st.markdown("### **Monthly Climatological Patterns**")
        monthly_df = aggregate_monthly_weather(df_history)
        if not monthly_df.empty:
            fig_monthly = plot_monthly_aggregations(monthly_df)
            st.plotly_chart(fig_monthly, use_container_width=True, key="hist_analytics_monthly_aggregations_chart")
            with st.expander("View Monthly Aggregated Data Table"):
                st.dataframe(monthly_df, use_container_width=True)
        else:
            st.info("Insufficient temporal data to compute monthly aggregations.")

    # Tab 4: Seasonal Patterns
    with tab_seasonal:
        st.markdown("### **Meteorological Seasons Distribution**")
        fig_season = plot_seasonal_distribution(df_history)
        st.plotly_chart(fig_season, use_container_width=True, key="hist_analytics_seasonal_distribution_chart")

        seasonal_summary = aggregate_seasonal_weather(df_history)
        if not seasonal_summary.empty:
            st.markdown("#### **Seasonal Aggregated Means & Totals**")
            st.dataframe(seasonal_summary, use_container_width=True)

    # Tab 5: Extreme Events
    with tab_extremes:
        st.markdown("### **Detection of Meteorological Extremes**")
        extremes = detect_extreme_weather_events(df_history)

        col_ex1, col_ex2 = st.columns(2)
        with col_ex1:
            st.markdown("#### 🔥 **Top 5 Hottest Days**")
            if "hottest_days" in extremes and extremes["hottest_days"]:
                h_df = pd.DataFrame(extremes["hottest_days"])
                st.dataframe(h_df, use_container_width=True)
            else:
                st.write("No max temperature data.")

            st.markdown("#### 🌧️ **Top 5 Heaviest Rainfall Days**")
            if "heaviest_rain_days" in extremes and extremes["heaviest_rain_days"]:
                r_df = pd.DataFrame(extremes["heaviest_rain_days"])
                st.dataframe(r_df, use_container_width=True)
            else:
                st.write("No heavy rainfall events.")

        with col_ex2:
            st.markdown("#### ❄️ **Top 5 Coldest Days**")
            if "coldest_days" in extremes and extremes["coldest_days"]:
                c_df = pd.DataFrame(extremes["coldest_days"])
                st.dataframe(c_df, use_container_width=True)
            else:
                st.write("No min temperature data.")

            st.markdown("#### 💨 **Top 5 Windiest Days**")
            if "windiest_days" in extremes and extremes["windiest_days"]:
                w_df = pd.DataFrame(extremes["windiest_days"])
                st.dataframe(w_df, use_container_width=True)
            else:
                st.write("No wind speed data.")

    # Tab 6: Correlation
    with tab_corr:
        st.markdown("### **Multi-Variable Pearson Correlation Matrix**")
        corr_matrix = calculate_correlation_matrix(df_history)
        if not corr_matrix.empty:
            fig_corr = plot_correlation_heatmap(corr_matrix)
            st.plotly_chart(fig_corr, use_container_width=True, key="hist_analytics_correlation_heatmap_chart")
            with st.expander("View Correlation Coefficients Table"):
                st.dataframe(corr_matrix, use_container_width=True)
        else:
            st.info("Insufficient numeric variables for correlation matrix.")

    # Save to Database Section
    st.markdown("---")
    c_save1, c_save2 = st.columns([3, 1])
    with c_save1:
        st.caption("Store this dataset into the local SQLite database for machine learning and cross-module retrieval.")
    with c_save2:
        if st.button("💾 Save Dataset to Database", use_container_width=True):
            try:
                rec_count = save_historical_records(df_history, location_name=data_label, source="Historical Analytics")
                st.success(f"Successfully saved {rec_count} records to database!")
            except Exception as e:
                st.error(f"Failed to save to database: {e}")
