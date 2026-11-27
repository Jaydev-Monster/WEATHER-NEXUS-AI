"""
AtmosphereIQ - Machine Learning Weather Prediction Studio
Final-Year BCA (Data Science) Project
Chronological time-series forecasting, lag feature engineering, Random Forest, Ridge regression, and evaluation.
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
    inject_custom_css
)
from src.forecasting import (
    engineer_weather_features,
    train_test_chronological_split,
    train_and_evaluate_models,
    save_trained_model,
    load_trained_model,
    RF_BACKEND
)
from src.visualizations import (
    plot_ml_actual_vs_predicted,
    plot_ml_scatter,
    plot_feature_importance
)
from src.database import (
    save_model_evaluation,
    get_model_evaluations,
    get_historical_records,
    get_locations
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"AI Prediction Lab | {APP_TITLE.split('—')[0].strip()}",
    page_icon="🤖",
    layout="wide"
)
inject_custom_css()

# Futuristic HUD Header
st.markdown(
    f"""
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="custom-badge badge-cyan"><span class="pulse-dot"></span> ZERO LEAKAGE ARCHITECTURE</span>
                <h1 style="color: #f8fafc; margin: 8px 0 4px 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.02em;">
                    🤖 AI Weather Prediction Lab
                </h1>
                <p style="color: #94a3b8; margin: 0; font-size: 0.95rem;">
                    Chronological time-series forecasting of next-day temperatures (T<sub>t+1</sub>) comparing Baseline Persistence against Random Forest & Ridge regression.
                </p>
            </div>
            <div style="text-align: right;">
                <span class="custom-badge badge-purple">{RF_BACKEND}</span>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 6px;">Chronological Train-Test Split</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Sidebar: Dataset Selection & Training Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ **Modeling Configuration**")
    
    # Dataset choice
    data_option = st.selectbox(
        "Select Training Dataset",
        ["Benchmark Sample Dataset (2-Year Record)", "Stored Database Records"]
    )

    df_ml = pd.DataFrame()
    data_name = ""

    if data_option == "Benchmark Sample Dataset (2-Year Record)":
        if SAMPLE_DATA_PATH.exists():
            try:
                df_ml = pd.read_csv(SAMPLE_DATA_PATH)
                df_ml["date"] = pd.to_datetime(df_ml["date"])
                data_name = "Benchmark Sample Dataset"
            except Exception as e:
                st.error(f"Error loading dataset: {e}")
        else:
            st.error("Sample dataset file missing.")

    elif data_option == "Stored Database Records":
        locs = get_locations()
        if locs:
            chosen_loc = st.selectbox("Location from DB", [l["name"] for l in locs])
            df_ml = get_historical_records(location_name=chosen_loc)
            data_name = f"DB: {chosen_loc}"
            if df_ml.empty or len(df_ml) < 30:
                st.warning("Insufficient stored records (minimum 30 daily observations required for ML).")
        else:
            st.info("No stored locations in database. Utilizing benchmark dataset.")
            if SAMPLE_DATA_PATH.exists():
                df_ml = pd.read_csv(SAMPLE_DATA_PATH)
                df_ml["date"] = pd.to_datetime(df_ml["date"])
                data_name = "Benchmark Sample Dataset"

    st.markdown("---")
    st.markdown("#### **Hyperparameters**")
    test_ratio = st.slider("Test Set Split Ratio", min_value=0.10, max_value=0.35, value=0.20, step=0.05, help="Chronological split: last X% of data used exclusively for out-of-sample testing.")
    n_estimators = st.slider("Random Forest Trees (n_estimators)", min_value=25, max_value=250, value=100, step=25)
    max_depth = st.slider("Max Tree Depth (max_depth)", min_value=3, max_value=20, value=10, step=1)

    train_btn = st.button("🚀 Train & Evaluate Models", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🧭 **Quick Links**")
    st.markdown("- [🏠 Home Dashboard](app)")
    st.markdown("- [📤 Manual Upload & Prediction](pages/8_📤_Manual_Dataset_Prediction)")
    st.markdown("- [📊 Historical Analytics](pages/1_📊_Historical_Analytics)")
    st.markdown("- [🧹 Data Cleaner](pages/3_🧹_Data_Management_&_Cleaning)")
    st.markdown("- [🎯 Forecast Evaluation](pages/4_🎯_Forecast_Evaluation)")

# -----------------------------------------------------------------------------
# Methodology & Architecture Overview
# -----------------------------------------------------------------------------
with st.expander("ℹ️ **Data Science Methodology: Time-Series Leakage Prevention & Feature Engineering**", expanded=False):
    st.markdown("""
    **Time-Series Modeling Principles in AtmosphereIQ:**
    1. **Target Formulation**: Predict next-day mean temperature: $T_{t+1}$ using only observations available at or before day $t$.
    2. **Zero Data Leakage**: Standard random cross-validation leaks temporal patterns into training folds. We enforce a **strict chronological split** where the training set strictly precedes the test set.
    3. **Engineered Predictors**:
       - **Autoregressive Lags**: $T_t$ (Lag 1), $T_{t-1}$ (Lag 2), $T_{t-2}$ (Lag 3), $T_{t-6}$ (Lag 7, one-week cycle).
       - **Rolling Statistics**: 3-day and 7-day rolling means and standard deviations.
       - **Diurnal Range**: $T_{max} - T_{min}$ as an indicator of atmospheric stability and cloud cover.
       - **Cyclic Calendar Features**: Day of Year sine and cosine transformations: $\\sin\\left(\\frac{2\\pi \\cdot \\text{day}}{365.25}\\right)$ and $\\cos\\left(\\frac{2\\pi \\cdot \\text{day}}{365.25}\\right)$ to preserve smooth seasonal transitions without artificial jump discontinuities.
    4. **Benchmark Persistence Baseline**: Compares ML performance against the standard meteorological persistence forecast ($T_{t+1} = T_t$).
    """)

# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------
if df_ml is None or df_ml.empty or len(df_ml) < 20:
    st.info("👈 Please select a valid dataset with at least 20 daily observations from the sidebar.")
else:
    # Feature Engineering
    try:
        data_matrix, feature_cols, target_col = engineer_weather_features(df_ml)
    except Exception as e:
        st.error(f"Feature engineering error: {e}")
        st.stop()

    st.markdown(
        f"""
        <div class="alert-banner alert-banner-info">
            <span>🧠</span>
            <div>
                <strong>Feature Matrix Prepared:</strong> {len(data_matrix):,} time-series samples &nbsp;•&nbsp; 
                <strong>Engineered Predictors:</strong> {len(feature_cols)} features &nbsp;•&nbsp; 
                <strong>Target Variable:</strong> <code>{target_col}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Automatically run or retrieve from session state
    if train_btn or "ml_results" not in st.session_state:
        with st.spinner("Executing chronological split, training Random Forest & Ridge models..."):
            split_data = train_test_chronological_split(
                data=data_matrix,
                feature_cols=feature_cols,
                target_col=target_col,
                test_ratio=test_ratio
            )
            model_outputs = train_and_evaluate_models(
                split_data=split_data,
                n_estimators=n_estimators,
                max_depth=max_depth
            )
            st.session_state["ml_results"] = model_outputs
            st.session_state["split_data"] = split_data
            st.session_state["feature_cols"] = feature_cols
            st.session_state["data_name"] = data_name

    # Retrieve cached results
    model_outputs = st.session_state.get("ml_results", {})
    split_data = st.session_state.get("split_data", {})
    results = model_outputs.get("results", {})
    test_dates = model_outputs.get("test_dates", pd.Series())
    y_test = model_outputs.get("y_test", np.array([]))

    # -------------------------------------------------------------------------
    # Model Comparison Metrics Table
    # -------------------------------------------------------------------------
    st.markdown("### 🏆 **Model Performance Comparison (Out-of-Sample Test Evaluation)**")
    
    comp_rows = []
    for model_name, m_data in results.items():
        m = m_data["metrics"]
        comp_rows.append({
            "Model Name": model_name,
            "MAE (°C)": m["MAE"],
            "RMSE (°C)": m["RMSE"],
            "R² Score": m["R2"],
            "MAPE (%)": f"{m['MAPE']}%"
        })

    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True)

    # Highlight Best Performer
    if "Random Forest" in results and "Baseline (Persistence)" in results:
        rf_mae = results["Random Forest"]["metrics"]["MAE"]
        base_mae = results["Baseline (Persistence)"]["metrics"]["MAE"]
        pct_improvement = ((base_mae - rf_mae) / base_mae) * 100.0 if base_mae > 0 else 0
        st.markdown(
            f"""
            <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 12px; padding: 12px 18px; margin-bottom: 20px;">
                <span style="color: #34d399; font-weight: 700;">✨ Performance Advantage:</span> 
                Random Forest achieved an MAE of <strong>{rf_mae:.2f}°C</strong> (vs. {base_mae:.2f}°C Baseline Persistence), representing a <strong>{pct_improvement:.1f}% reduction in forecasting error</strong>.
            </div>
            """,
            unsafe_allow_html=True
        )

    # Uncertainty Limitations & Evidence Disclosure
    st.markdown(
        """
        <div style="background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 12px; padding: 12px 18px; margin-bottom: 20px; font-size: 0.84rem; color: #94a3b8;">
            🔬 <strong>Model Evidence & Uncertainty Disclosure:</strong> Machine learning forecasts are empirical statistical estimates conditioned on past observations.
            Residual prediction errors expand during rapid synoptic frontal transitions. Reported MAE and RMSE reflect strictly out-of-sample held-out performance; model projections should never be interpreted as deterministic guarantees.
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # Visualizations: Actual vs Predicted, Scatter, Feature Importance
    # -------------------------------------------------------------------------
    v_tab1, v_tab2, v_tab3 = st.tabs([
        "📈 Actual vs. Predicted Timeline",
        "🎯 Regression Scatter & Goodness of Fit",
        "⭐ Relative Feature Importance"
    ])

    with v_tab1:
        st.markdown("#### **Timeline Tracking on Test Set**")
        selected_model_plot = st.radio("Model for Visualization", ["Random Forest", "Ridge Regression", "Baseline (Persistence)"], horizontal=True)
        pred_vals = results[selected_model_plot]["predictions"]
        fig_time = plot_ml_actual_vs_predicted(
            dates=test_dates,
            actual=y_test,
            predicted=pred_vals,
            model_name=selected_model_plot
        )
        st.plotly_chart(fig_time, use_container_width=True, key="ml_forecasting_timeseries_eval_chart")

    with v_tab2:
        st.markdown("#### **Scatter Plot & Deviation from 45° Ideal Fit**")
        fig_scat = plot_ml_scatter(
            actual=y_test,
            predicted=pred_vals,
            model_name=selected_model_plot
        )
        st.plotly_chart(fig_scat, use_container_width=True, key="ml_forecasting_actual_vs_predicted_scatter_chart")

    with v_tab3:
        st.markdown("#### **Random Forest Relative Feature Importance**")
        if "Random Forest" in results and "feature_importance" in results["Random Forest"]:
            fi_list = results["Random Forest"]["feature_importance"]
            f_names = [item["feature"] for item in fi_list][:12]
            f_scores = [item["importance"] for item in fi_list][:12]
            fig_fi = plot_feature_importance(f_names, f_scores)
            st.plotly_chart(fig_fi, use_container_width=True, key="ml_forecasting_feature_importance_chart")
            st.caption("Lag 1 Mean Temperature (today's temperature) and 3-day rolling statistics typically exhibit the highest predictive power.")

    # -------------------------------------------------------------------------
    # Interactive Real-Time Prediction Sandbox
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🔮 **Interactive Real-Time Tomorrow Temperature Predictor**")
    st.markdown("Supply current and recent atmospheric conditions to forecast tomorrow's expected mean temperature:")

    c_in1, c_in2, c_in3, c_in4 = st.columns(4)
    with c_in1:
        in_tmean = st.number_input("Today's Mean Temp (°C)", value=24.5, step=0.5)
        in_tmax = st.number_input("Today's Max Temp (°C)", value=28.5, step=0.5)
    with c_in2:
        in_tmin = st.number_input("Today's Min Temp (°C)", value=19.5, step=0.5)
        in_lag2 = st.number_input("Yesterday's Mean Temp (°C)", value=24.0, step=0.5)
    with c_in3:
        in_humidity = st.number_input("Relative Humidity (%)", value=65.0, min_value=0.0, max_value=100.0, step=1.0)
        in_wind = st.number_input("Wind Speed (km/h)", value=12.0, min_value=0.0, max_value=150.0, step=1.0)
    with c_in4:
        in_prcp = st.number_input("Rainfall Today (mm)", value=0.0, min_value=0.0, step=0.5)
        predict_btn = st.button("🔮 Forecast Tomorrow", use_container_width=True)

    if predict_btn and "Random Forest" in results:
        rf_mod = results["Random Forest"]["model"]
        f_cols = model_outputs.get("feature_cols", [])

        # Build feature vector
        now = datetime.now()
        day_of_yr = now.timetuple().tm_yday
        sample_dict = {col: 0.0 for col in f_cols}

        # Populate matched features
        if "tmean_lag1" in sample_dict: sample_dict["tmean_lag1"] = in_tmean
        if "tmean_lag2" in sample_dict: sample_dict["tmean_lag2"] = in_lag2
        if "tmean_lag3" in sample_dict: sample_dict["tmean_lag3"] = in_lag2 - 0.2
        if "tmean_lag7" in sample_dict: sample_dict["tmean_lag7"] = in_lag2
        if "tmax_lag1" in sample_dict: sample_dict["tmax_lag1"] = in_tmax
        if "tmin_lag1" in sample_dict: sample_dict["tmin_lag1"] = in_tmin
        if "diurnal_range_lag1" in sample_dict: sample_dict["diurnal_range_lag1"] = in_tmax - in_tmin
        if "humidity_lag1" in sample_dict: sample_dict["humidity_lag1"] = in_humidity
        if "wind_lag1" in sample_dict: sample_dict["wind_lag1"] = in_wind
        if "prcp_lag1" in sample_dict: sample_dict["prcp_lag1"] = in_prcp
        if "tmean_roll3_mean" in sample_dict: sample_dict["tmean_roll3_mean"] = (in_tmean + in_lag2 * 2) / 3.0
        if "tmean_roll7_mean" in sample_dict: sample_dict["tmean_roll7_mean"] = in_tmean
        if "sin_day_of_year" in sample_dict: sample_dict["sin_day_of_year"] = np.sin(2 * np.pi * day_of_yr / 365.25)
        if "cos_day_of_year" in sample_dict: sample_dict["cos_day_of_year"] = np.cos(2 * np.pi * day_of_yr / 365.25)
        if "month" in sample_dict: sample_dict["month"] = now.month

        input_vector = pd.DataFrame([sample_dict])[f_cols]
        predicted_tomorrow = float(rf_mod.predict(input_vector)[0])
        rf_mae = results["Random Forest"]["metrics"]["MAE"]

        st.markdown(
            f"""
            <div class="metric-card" style="border-color: rgba(6, 182, 212, 0.4); text-align: center; margin-top: 15px;">
                <div class="metric-title">Random Forest Forecast for Tomorrow</div>
                <div class="metric-value" style="color: #38bdf8; font-size: 2.8rem;">
                    {predicted_tomorrow:.2f}°C
                </div>
                <div class="metric-sub" style="font-size: 0.95rem;">
                    Estimated 95% Confidence Range: <strong>[{predicted_tomorrow - 1.96 * rf_mae:.1f}°C, {predicted_tomorrow + 1.96 * rf_mae:.1f}°C]</strong> (MAE: ±{rf_mae:.2f}°C)
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------------------
    # Save Model & Evaluation Logging
    # -------------------------------------------------------------------------
    st.markdown("---")
    s_col1, s_col2 = st.columns([3, 1])
    with s_col1:
        st.caption("Serialize the trained Random Forest model to disk and record its performance metrics in the SQLite audit log.")
    with s_col2:
        if st.button("💾 Persist Model & Log to DB", use_container_width=True):
            if "Random Forest" in results:
                try:
                    # Save model file
                    save_path = save_trained_model(results["Random Forest"]["model"], filename="rf_weather_model.joblib")
                    # Save DB log
                    log_id = save_model_evaluation(
                        model_name="Random Forest Regressor",
                        target_variable=target_col,
                        train_size=model_outputs["train_size"],
                        test_size=model_outputs["test_size"],
                        metrics=results["Random Forest"]["metrics"],
                        hyperparameters={"n_estimators": n_estimators, "max_depth": max_depth, "dataset": data_name}
                    )
                    st.success(f"Model saved to {save_path.name} and logged to DB (Evaluation ID #{log_id})!")
                except Exception as err:
                    st.error(f"Error saving model: {err}")

    # Display past evaluations from SQLite DB
    past_evals = get_model_evaluations(limit=6)
    if not past_evals.empty:
        with st.expander("📜 Historical Model Evaluation Log (from SQLite Database)"):
            st.dataframe(past_evals, use_container_width=True)
