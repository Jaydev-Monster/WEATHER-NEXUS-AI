"""
Unit Test Suite for Weather Forecasting & Analytics System (AtmosphereIQ).
Tests API integration logic, data cleaning, validation boundaries, analytics,
machine learning time-series pipelines, database operations, and forecast verification.
"""
import sys
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.weather_api import get_wmo_description
from src.validation import validate_weather_dataset
from src.data_cleaning import clean_weather_dataframe, auto_detect_column_mapping
from src.analytics import (
    compute_summary_statistics,
    aggregate_monthly_weather,
    aggregate_seasonal_weather,
    assign_meteorological_season,
    detect_extreme_weather_events,
    calculate_correlation_matrix
)
from src.forecasting import (
    engineer_weather_features,
    train_test_chronological_split,
    calculate_regression_metrics,
    train_and_evaluate_models
)
from src.evaluation import align_forecast_with_actuals, analyze_horizon_decay
from src.database import (
    init_db,
    save_location,
    get_locations,
    save_historical_records,
    get_historical_records,
    save_forecast_snapshots,
    get_forecast_snapshots,
    save_model_evaluation,
    get_model_evaluations
)
from src.stormvision import evaluate_stormvision_hazards, plot_stormvision_risk_map
from src.timemachine import (
    build_past_present_future_timeline,
    compute_year_over_year_analysis,
    plot_yoy_comparison_chart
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
from src.life_assistant import generate_activity_recommendations
from src.manual_prediction import (
    parse_uploaded_file,
    analyze_dataset_health,
    detect_weather_columns,
    clean_and_preprocess_dataset,
    build_prediction_feature_matrix,
    train_and_evaluate_weather_model,
    generate_multi_target_forecast,
    export_dataframe_to_csv,
    export_dataframe_to_excel
)
from src.datetime_service import (
    get_live_datetime,
    format_event_time,
    render_live_clock_html,
    resolve_timezone
)
from src.extreme_weather import (
    evaluate_extreme_weather_events,
    plot_weather_event_timeline
)
from src.cyclone_intelligence import (
    check_active_cyclone_surveillance,
    classify_cyclone_intensity,
    plot_cyclone_tracking_map,
    OFFICIAL_CYCLONE_ARCHIVE
)
from src.alerts_service import (
    generate_official_weather_alerts
)


class TestWeatherSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        # Create a small valid test dataframe
        dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(40)]
        self.test_df = pd.DataFrame({
            "date": dates,
            "temp_max": [25.0 + i * 0.1 for i in range(40)],
            "temp_min": [15.0 + i * 0.1 for i in range(40)],
            "temp_mean": [20.0 + i * 0.1 for i in range(40)],
            "precipitation": [0.0 if i % 4 != 0 else 5.0 for i in range(40)],
            "relative_humidity": [60.0 + (i % 10) for i in range(40)],
            "wind_speed": [12.0 + (i % 5) for i in range(40)],
            "weather_code": [0 if i % 4 != 0 else 61 for i in range(40)]
        })

    def test_wmo_weather_codes(self):
        """Test WMO weather code translation to text description and icon."""
        desc_0, icon_0 = get_wmo_description(0)
        self.assertEqual(desc_0, "Clear sky")
        self.assertEqual(icon_0, "☀️")

        desc_95, icon_95 = get_wmo_description(95)
        self.assertEqual(desc_95, "Thunderstorm")
        self.assertEqual(icon_95, "⚡")

        # Unknown / None code
        desc_none, icon_none = get_wmo_description(None)
        self.assertEqual(desc_none, "Unknown")

    def test_validation_bounds_and_swap(self):
        """Test meteorological sanity bounds and swapping of inverted min > max temperatures."""
        bad_df = pd.DataFrame({
            "date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "temp_max": [20.0, 10.0, 100.0],  # 100 is out of bounds
            "temp_min": [10.0, 25.0, 5.0]     # row 1: min (25) > max (10), inverted
        })
        clean_df, report = validate_weather_dataset(bad_df)
        self.assertTrue(report.is_valid)

        # Verify swap on row 1
        self.assertEqual(clean_df.loc[1, "temp_max"], 25.0)
        self.assertEqual(clean_df.loc[1, "temp_min"], 10.0)

        # Verify out of bounds set to NaN
        self.assertTrue(pd.isna(clean_df.loc[2, "temp_max"]))

    def test_data_cleaning_pipeline(self):
        """Test column alias detection, missing value imputation, and audit reporting."""
        # Test alias detection
        raw_cols = ["Observation_Date", "TMax", "TMin", "Rainfall", "Humidity_%"]
        mapping = auto_detect_column_mapping(raw_cols)
        self.assertEqual(mapping["date"], "Observation_Date")
        self.assertEqual(mapping["temp_max"], "TMax")
        self.assertEqual(mapping["precipitation"], "Rainfall")

        # Test cleaning and interpolation
        messy_df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=10),
            "temp_max": [20.0, np.nan, 22.0, 23.0, np.nan, 25.0, 26.0, 27.0, 28.0, 29.0],
            "temp_min": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0],
            "precipitation": [0.0, np.nan, 2.0, np.nan, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0]
        })
        cleaned, audit, val_rep = clean_weather_dataframe(messy_df, impute_missing=True)
        self.assertTrue(val_rep.is_valid)
        self.assertEqual(cleaned["temp_max"].isna().sum(), 0)
        self.assertEqual(cleaned["precipitation"].isna().sum(), 0)
        self.assertIn("temp_max", audit.imputed_counts)

    def test_analytics_computations(self):
        """Test summary statistics, monthly/seasonal aggregation, and extreme events."""
        stats = compute_summary_statistics(self.test_df)
        self.assertIn("temp_max", stats)
        self.assertIn("mean", stats["temp_max"])
        self.assertEqual(stats["precipitation"]["rainy_days"], 10)

        # Monthly aggregation
        monthly = aggregate_monthly_weather(self.test_df)
        self.assertFalse(monthly.empty)
        self.assertIn("temp_mean", monthly.columns)

        # Seasonal mapping
        self.assertEqual(assign_meteorological_season(1), "Winter")
        self.assertEqual(assign_meteorological_season(7), "Summer / Monsoon")

        # Seasonal aggregation
        seasonal = aggregate_seasonal_weather(self.test_df)
        self.assertFalse(seasonal.empty)

        # Extreme events
        extremes = detect_extreme_weather_events(self.test_df)
        self.assertIn("hottest_days", extremes)
        self.assertEqual(len(extremes["hottest_days"]), 5)

        # Correlation matrix
        corr = calculate_correlation_matrix(self.test_df)
        self.assertFalse(corr.empty)

    def test_forecasting_pipeline(self):
        """Test feature engineering without time leakage, chronological split, and model training."""
        features_df, feature_cols, target_col = engineer_weather_features(self.test_df)
        self.assertEqual(target_col, "target_next_day_temp_mean")
        self.assertIn("tmean_lag1", feature_cols)
        self.assertIn("sin_day_of_year", feature_cols)

        # Chronological split
        split_data = train_test_chronological_split(features_df, feature_cols, target_col, test_ratio=0.25)
        self.assertGreater(len(split_data["X_train"]), 0)
        self.assertGreater(len(split_data["X_test"]), 0)

        # Train models
        outputs = train_and_evaluate_models(split_data, n_estimators=20, max_depth=4)
        results = outputs["results"]
        self.assertIn("Baseline (Persistence)", results)
        self.assertIn("Random Forest", results)
        self.assertIn("Ridge Regression", results)

        # Verify metrics structure
        rf_metrics = results["Random Forest"]["metrics"]
        self.assertIn("MAE", rf_metrics)
        self.assertIn("RMSE", rf_metrics)
        self.assertIn("R2", rf_metrics)
        self.assertGreaterEqual(rf_metrics["MAE"], 0.0)

    def test_forecast_evaluation_engine(self):
        """Test alignment of forecast snapshots with ground-truth actuals and horizon decay."""
        dates = [f"2025-02-{i:02d}" for i in range(1, 10)]
        actuals = pd.DataFrame({
            "date": dates,
            "temp_max": [25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0]
        })
        forecasts = pd.DataFrame({
            "target_date": dates,
            "forecast_horizon_days": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "temp_max": [25.5, 26.8, 26.2, 28.1, 29.5, 31.0, 31.2, 32.8, 32.5]
        })

        merged, summary = align_forecast_with_actuals(forecasts, actuals, variable="temp_max")
        self.assertEqual(summary["matched_days"], 9)
        self.assertIn("MAE", summary)
        self.assertIn("RMSE", summary)
        self.assertIn("MBE", summary)

        # Test horizon decay
        decay_df = analyze_horizon_decay(merged, variable="temp_max")
        self.assertFalse(decay_df.empty)
        self.assertEqual(len(decay_df), 3)

    def test_database_crud(self):
        """Test SQLite database operations: locations, historical records, snapshots, ML evals."""
        # Location
        loc_name = "TestCity_UnitTesting"
        res = save_location(name=loc_name, latitude=15.0, longitude=75.0, country="TestCountry")
        self.assertTrue(res)
        all_locs = get_locations()
        self.assertTrue(any(l["name"] == loc_name for l in all_locs))

        # Historical records
        inserted = save_historical_records(self.test_df, location_name=loc_name, source="Unit Tests")
        self.assertGreater(inserted, 0)
        retrieved = get_historical_records(location_name=loc_name)
        self.assertFalse(retrieved.empty)

        # Forecast snapshots
        snap_count = save_forecast_snapshots(self.test_df, location_name=loc_name, generated_date="2025-01-01")
        self.assertGreater(snap_count, 0)
        retrieved_snaps = get_forecast_snapshots(location_name=loc_name)
        self.assertFalse(retrieved_snaps.empty)

        # ML model evaluations
        log_id = save_model_evaluation(
            model_name="TestRF",
            target_variable="temp_mean",
            train_size=100,
            test_size=25,
            metrics={"MAE": 1.25, "RMSE": 1.65, "R2": 0.88, "MAPE": 4.5}
        )
        self.assertGreater(log_id, 0)
        evals = get_model_evaluations(limit=5)
        self.assertFalse(evals.empty)

    def test_stormvision_hazards_and_map(self):
        """Test StormVision AI hazard detection rules, composite score, and risk map."""
        severe_current = {
            "temperature": 41.5,
            "wind_speed": 48.0,
            "precipitation": 35.0,
            "weather_code": 95,
            "time": "2026-10-28 14:00"
        }
        res = evaluate_stormvision_hazards(
            current=severe_current,
            location_name="TestStation",
            coords=(12.0, 77.0)
        )
        self.assertEqual(res["location"], "TestStation")
        self.assertGreater(len(res["alerts"]), 0)
        self.assertEqual(res["risk_level"], "CRITICAL")
        self.assertIn("disclaimer", res)

        # Verify heat alert was created
        heat_alert = next((a for a in res["alerts"] if a["category"] == "Extreme Heatwave"), None)
        self.assertIsNotNone(heat_alert)
        self.assertEqual(heat_alert["severity"], "CRITICAL")
        self.assertGreater(heat_alert["trigger_value"], 35.0)

        # Test map rendering
        fig = plot_stormvision_risk_map([{
            "location": "TestCity", "lat": 12.0, "lon": 77.0,
            "risk_level": "CRITICAL", "composite_score": 85,
            "temp": 41.5, "wind": 48.0, "rain": 35.0, "alert_count": 3
        }])
        self.assertIsNotNone(fig)

    def test_weather_time_machine_yoy(self):
        """Test Weather Time Machine timeline generation and Year-over-Year calculations."""
        # Multi-year mock dataset
        dates_2024 = [datetime(2024, m, 15) for m in range(1, 13)]
        dates_2025 = [datetime(2025, m, 15) for m in range(1, 13)]
        multi_year_df = pd.DataFrame({
            "date": dates_2024 + dates_2025,
            "temp_mean": [20.0 + m * 0.5 for m in range(1, 13)] + [21.0 + m * 0.5 for m in range(1, 13)],
            "precipitation": [10.0 + m for m in range(1, 13)] + [12.0 + m for m in range(1, 13)],
            "wind_speed": [15.0 for _ in range(24)]
        })

        comp_df, summary = compute_year_over_year_analysis(multi_year_df)
        self.assertTrue(summary["has_yoy"])
        self.assertEqual(summary["previous_year"], 2024)
        self.assertEqual(summary["latest_year"], 2025)
        self.assertEqual(summary["mean_temp_yoy_delta"], 1.0)
        self.assertTrue(summary["warming_trend"])

        # Timeline chart
        fig_time = build_past_present_future_timeline(multi_year_df.head(10))
        self.assertIsNotNone(fig_time)

    def test_what_if_simulator(self):
        """Test What-If simulator mathematical models and hypothetical scenario stress-testing."""
        # Heat index: 35°C at 70% RH should be much hotter than 35°C
        hi = compute_heat_index(35.0, 70.0)
        self.assertGreater(hi, 35.0)

        # Wind chill: 2°C with 40 km/h wind should feel sub-zero
        wc = compute_wind_chill(2.0, 40.0)
        self.assertLess(wc, 2.0)

        # Severe threat index: High rain + high wind should yield elevated threat
        swti = compute_severe_threat_index(36.0, 45.0, 60.0, 85.0)
        self.assertGreater(swti, 60.0)

        # Outdoor feasibility: Torrential rain should drop feasibility score
        feas_bad = compute_outdoor_event_feasibility(25.0, 30.0, 45.0, 90.0)
        feas_good = compute_outdoor_event_feasibility(22.0, 0.0, 10.0, 50.0)
        self.assertLess(feas_bad, feas_good)

        # Full scenario simulation
        sim = simulate_weather_scenario("Extreme Storm", temp_c=38.0, rain_mm=55.0, wind_kmh=65.0, humidity_pct=80.0)
        self.assertTrue(sim["is_simulation"])
        self.assertIn("SIMULATED", sim["label"])
        self.assertIn("breaches", sim)
        self.assertIn("threshold_breaches", sim)
        self.assertIn("breach_count", sim)
        self.assertIn("has_breaches", sim)
        self.assertIsInstance(sim["breaches"], list)
        self.assertGreater(sim["breach_count"], 0)
        self.assertEqual(sim["breach_count"], len(sim["breaches"]))
        self.assertTrue(sim["has_breaches"])

        # Radar chart
        fig_radar = plot_scenario_radar_chart([sim])
        self.assertIsNotNone(fig_radar)

    def test_what_if_simulator_breach_evaluations_and_edge_cases(self):
        """Test all threshold breach conditions, no-breach states, custom thresholds, and invalid inputs."""
        # 1. No Breaches scenario (normal comfortable weather)
        normal_sim = simulate_weather_scenario("Pleasant Day", temp_c=22.0, rain_mm=0.0, wind_kmh=12.0, humidity_pct=50.0)
        self.assertIn("breaches", normal_sim)
        self.assertEqual(len(normal_sim["breaches"]), 0)
        self.assertEqual(normal_sim["breach_count"], 0)
        self.assertFalse(normal_sim["has_breaches"])
        self.assertEqual(normal_sim["risk_category"], "NORMAL")

        # 2. Individual parameter breach checks
        # High Temperature breach
        hot_sim = simulate_weather_scenario("Heatwave", temp_c=42.0, rain_mm=0.0, wind_kmh=10.0, humidity_pct=40.0)
        self.assertTrue(any("High Heat" in b for b in hot_sim["breaches"]))
        self.assertGreater(hot_sim["breach_count"], 0)

        # Cold Freeze breach
        cold_sim = simulate_weather_scenario("Freeze", temp_c=-10.0, rain_mm=0.0, wind_kmh=10.0, humidity_pct=40.0)
        self.assertTrue(any("Cold Freeze" in b for b in cold_sim["breaches"]))

        # Heavy Rain breach
        rain_sim = simulate_weather_scenario("Torrential Rain", temp_c=22.0, rain_mm=50.0, wind_kmh=10.0, humidity_pct=80.0)
        self.assertTrue(any("Heavy Rain" in b for b in rain_sim["breaches"]))

        # Gale Wind breach
        wind_sim = simulate_weather_scenario("Gale Winds", temp_c=22.0, rain_mm=0.0, wind_kmh=65.0, humidity_pct=50.0)
        self.assertTrue(any("Gale" in b for b in wind_sim["breaches"]))

        # 3. Custom Thresholds including humidity evaluation
        custom_th = {
            "high_temp": 30.0,
            "low_temp": 10.0,
            "heavy_rain": 15.0,
            "strong_wind": 30.0,
            "high_humidity": 80.0,
            "low_humidity": 25.0
        }
        cust_sim = simulate_weather_scenario(
            "Humid Storm",
            temp_c=32.0,
            rain_mm=18.0,
            wind_kmh=35.0,
            humidity_pct=88.0,
            custom_thresholds=custom_th
        )
        self.assertGreater(len(cust_sim["breaches"]), 2)
        self.assertTrue(any("High Humidity" in b for b in cust_sim["breaches"]))

        # Low humidity custom threshold
        dry_sim = simulate_weather_scenario(
            "Arid Heat",
            temp_c=31.0,
            rain_mm=0.0,
            wind_kmh=15.0,
            humidity_pct=15.0,
            custom_thresholds=custom_th
        )
        self.assertTrue(any("Low Humidity" in b for b in dry_sim["breaches"]))

        # 4. Safe handling of missing, None, NaN, and string inputs
        robust_sim = simulate_weather_scenario(
            name=None,
            temp_c="36.5",
            rain_mm=None,
            wind_kmh=np.nan,
            humidity_pct="invalid_humidity",
            custom_thresholds={"high_temp": "invalid"}
        )
        self.assertIn("breaches", robust_sim)
        self.assertIsInstance(robust_sim["breaches"], list)
        self.assertIn("threshold_breaches", robust_sim)
        self.assertIn("breach_count", robust_sim)
        self.assertIn("heat_index", robust_sim)
        self.assertIn("wind_chill", robust_sim)
        self.assertIn("threat_index", robust_sim)
        self.assertIn("event_feasibility", robust_sim)
        self.assertIn("wildfire_risk", robust_sim)
        self.assertIn("risk_category", robust_sim)

        # 5. Empty and edge cases for radar chart
        empty_radar = plot_scenario_radar_chart([])
        self.assertIsNotNone(empty_radar)
        none_radar = plot_scenario_radar_chart(None)
        self.assertIsNotNone(none_radar)
        malformed_radar = plot_scenario_radar_chart([{"invalid": 123}, robust_sim])
        self.assertIsNotNone(malformed_radar)

    def test_weather_life_assistant(self):
        """Test Weather Life Assistant explainable lifestyle and commute recommendations."""
        good_weather = {
            "temperature": 19.5,
            "feels_like": 19.5,
            "precipitation": 0.0,
            "wind_speed": 10.0,
            "humidity": 55.0,
            "weather_code": 1
        }
        res = generate_activity_recommendations(current=good_weather)
        recs = res["recommendations"]
        self.assertGreater(len(recs), 3)

        # Check sports recommendation
        sport_rec = next(r for r in recs if r["category"] == "Outdoor Sports & Running")
        self.assertEqual(sport_rec["status"], "OPTIMAL")
        self.assertIn("19.5", sport_rec["reasoning"])

        # Check rain umbrella advice for dry weather
        umb_rec = next(r for r in recs if r["category"] == "Umbrella & Rain Gear")
        self.assertEqual(umb_rec["status"], "NOT REQUIRED")

    def test_manual_dataset_upload_and_parsing(self):
        """Test multi-format file parsing (CSV, Excel, JSON) and error resilience."""
        # 1. Valid CSV parsing
        csv_bytes = b"date,temperature,humidity,rainfall,wind_speed\n2026-01-01,22.5,60.0,0.0,12.0\n2026-01-02,24.0,55.0,2.5,14.5\n"
        df_csv, err, meta = parse_uploaded_file(csv_bytes, "weather_test.csv")
        self.assertIsNone(err)
        self.assertIsNotNone(df_csv)
        self.assertEqual(len(df_csv), 2)
        self.assertEqual(meta["raw_cols"], 5)

        # 2. Valid JSON parsing
        json_data = [
            {"date": "2026-01-01", "temp": 20.0, "rain": 0.0},
            {"date": "2026-01-02", "temp": 21.5, "rain": 4.0}
        ]
        json_bytes = json.dumps(json_data).encode("utf-8")
        df_json, err_json, meta_json = parse_uploaded_file(json_bytes, "weather_test.json")
        self.assertIsNone(err_json)
        self.assertEqual(len(df_json), 2)

        # 3. Valid Excel parsing (.xlsx)
        sample_df = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "temp": [18.0, 19.5]})
        excel_bytes = export_dataframe_to_excel(sample_df)
        df_excel, err_excel, meta_excel = parse_uploaded_file(excel_bytes, "weather_test.xlsx")
        self.assertIsNone(err_excel)
        self.assertEqual(len(df_excel), 2)

        # 4. Error handling for empty file
        df_empty, err_empty, _ = parse_uploaded_file(b"", "empty.csv")
        self.assertIsNone(df_empty)
        self.assertIn("empty", err_empty.lower())

        # 5. Error handling for unsupported format
        df_bad, err_bad, _ = parse_uploaded_file(b"content", "data.pdf")
        self.assertIsNone(df_bad)
        self.assertIn("unsupported", err_bad.lower())

    def test_manual_dataset_column_detection_and_cleaning(self):
        """Test intelligent column detection, health auditing, and preprocessing."""
        cols = ["ObsDate", "Temp_Mean_C", "Relative_Humidity_%", "Precipitation_mm", "WindSpeed_kmh", "Atm_Pressure", "Sky_Condition"]
        detected = detect_weather_columns(cols)
        self.assertEqual(detected["date"], "ObsDate")
        self.assertEqual(detected["temperature"], "Temp_Mean_C")
        self.assertEqual(detected["humidity"], "Relative_Humidity_%")
        self.assertEqual(detected["rainfall"], "Precipitation_mm")
        self.assertEqual(detected["wind_speed"], "WindSpeed_kmh")
        self.assertEqual(detected["pressure"], "Atm_Pressure")
        self.assertEqual(detected["weather_condition"], "Sky_Condition")

        # Health audit & cleaning
        test_df = pd.DataFrame({
            "ObsDate": ["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-04"],
            "Temp_Mean_C": [20.0, np.nan, 21.0, 22.0, 23.5],
            "Precipitation_mm": [0.0, np.nan, 1.5, 0.0, 5.0],
            "WindSpeed_kmh": [10.0, 12.0, 12.0, np.nan, 15.0]
        })
        health = analyze_dataset_health(test_df)
        self.assertEqual(health["rows"], 5)
        self.assertGreater(health["missing_total"], 0)

        # Clean
        clean_df, audit = clean_and_preprocess_dataset(test_df, detected, drop_duplicates=True)
        self.assertLessEqual(len(clean_df), 4)  # Duplicate removed
        self.assertEqual(clean_df["Temp_Mean_C"].isna().sum(), 0)  # Interpolated
        self.assertEqual(clean_df["Precipitation_mm"].isna().sum(), 0)  # Zero-filled

    def test_manual_ml_training_and_multi_target_forecast(self):
        """Test leak-free feature matrix, model training (RF, GB, DT), and forward forecast generation."""
        # Generate 40 days synthetic meteorological series
        n_days = 40
        dates = pd.date_range("2026-01-01", periods=n_days, freq="D")
        np.random.seed(42)
        temps = 20.0 + 5.0 * np.sin(np.linspace(0, 3, n_days)) + np.random.normal(0, 0.5, n_days)
        rains = np.maximum(0.0, np.random.exponential(1.5, n_days) - 1.0)
        hums = np.clip(60.0 + 10.0 * np.cos(np.linspace(0, 3, n_days)), 20.0, 95.0)
        winds = np.clip(12.0 + np.random.normal(0, 2.0, n_days), 2.0, 45.0)

        df = pd.DataFrame({
            "date": dates,
            "temperature": temps,
            "rainfall": rains,
            "humidity": hums,
            "wind_speed": winds
        })

        detected = {
            "date": "date",
            "temperature": "temperature",
            "rainfall": "rainfall",
            "humidity": "humidity",
            "wind_speed": "wind_speed",
            "weather_condition": None
        }

        # Test Random Forest training & multi-target forecasting for 7 days
        res_rf = generate_multi_target_forecast(
            df_clean=df,
            detected_cols=detected,
            primary_target_attr="temperature",
            selected_features=["temperature", "rainfall", "humidity", "wind_speed"],
            model_name="Random Forest",
            horizon_days=7,
            test_ratio=0.20
        )
        self.assertIn("forecast_df", res_rf)
        self.assertIn("train_result", res_rf)
        self.assertEqual(len(res_rf["forecast_df"]), 7)
        self.assertIn("predicted_temperature_c", res_rf["forecast_df"].columns)
        self.assertIn("predicted_rainfall_mm", res_rf["forecast_df"].columns)
        self.assertIn("predicted_humidity_pct", res_rf["forecast_df"].columns)
        self.assertIn("predicted_wind_speed_kmh", res_rf["forecast_df"].columns)
        self.assertIn("predicted_condition", res_rf["forecast_df"].columns)

        # Verify authentic metrics
        metrics = res_rf["train_result"]["metrics"]
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("r2", metrics)
        self.assertGreater(metrics["train_samples"], 15)
        self.assertGreater(metrics["test_samples"], 3)

        # Test Gradient Boosting
        res_gb = generate_multi_target_forecast(
            df_clean=df,
            detected_cols=detected,
            primary_target_attr="rainfall",
            selected_features=["temperature", "rainfall", "humidity", "wind_speed"],
            model_name="Gradient Boosting",
            horizon_days=3,
            test_ratio=0.20
        )
        self.assertEqual(len(res_gb["forecast_df"]), 3)

        # Test Decision Tree
        res_dt = generate_multi_target_forecast(
            df_clean=df,
            detected_cols=detected,
            primary_target_attr="wind_speed",
            selected_features=["temperature", "wind_speed"],
            model_name="Decision Tree",
            horizon_days=5,
            test_ratio=0.20
        )
        self.assertEqual(len(res_dt["forecast_df"]), 5)

        # Test exports
        csv_bytes = export_dataframe_to_csv(res_rf["forecast_df"])
        self.assertGreater(len(csv_bytes), 50)
        excel_bytes = export_dataframe_to_excel(res_rf["forecast_df"])
        self.assertGreater(len(excel_bytes), 500)

    def test_datetime_service_and_live_clock(self):
        """Test live date/time generation, timezone resolution, event time formatting, and clock rendering."""
        # 1. Test live datetime for Asia/Kolkata
        dt_info = get_live_datetime("Asia/Kolkata")
        self.assertIn("date_str", dt_info)
        self.assertIn("time_str", dt_info)
        self.assertIn("day_of_week", dt_info)
        self.assertIn("timezone", dt_info)
        self.assertEqual(dt_info["timezone"], "Asia/Kolkata")
        self.assertIn("IST", dt_info["tz_abbr"])
        self.assertTrue("AM" in dt_info["time_str"] or "PM" in dt_info["time_str"])

        # 2. Test event time formatting
        sample_dt = datetime(2026, 11, 26, 14, 30)
        formatted = format_event_time(sample_dt, "Asia/Kolkata")
        self.assertIn("26 November 2026", formatted)
        self.assertIn("02:30 PM", formatted)
        self.assertIn("IST", formatted)

        # 3. Test "End time unavailable" fallback
        self.assertEqual(format_event_time(None), "End time unavailable")
        self.assertEqual(format_event_time(""), "End time unavailable")

        # 4. Test render live clock HTML string
        clock_html = render_live_clock_html(
            timezone="Asia/Kolkata",
            location_name="Bengaluru",
            last_data_update="2026-11-26 14:00:00",
            last_prediction_time="2026-11-26 14:15:00"
        )
        self.assertIn("nexus-live-clock-container", clock_html)
        self.assertIn("Bengaluru", clock_html)
        self.assertIn("Asia/Kolkata", clock_html)
        self.assertIn("<script>", clock_html)

    def test_extreme_weather_detection_and_timeline(self):
        """Test detection and timeline computation for the 12 extreme weather events."""
        now = datetime.now()
        # Create severe weather scenario: heavy rain, gale wind, extreme heat
        hourly_times = [now + timedelta(hours=i) for i in range(48)]
        severe_hourly = pd.DataFrame({
            "time": hourly_times,
            "temperature": [42.5 if 10 <= i <= 18 else 30.0 for i in range(48)],
            "precipitation": [25.0 if 14 <= i <= 20 else 0.0 for i in range(48)],
            "precip_probability": [90 if 14 <= i <= 20 else 10 for i in range(48)],
            "wind_speed": [75.0 if 12 <= i <= 16 else 15.0 for i in range(48)],
            "humidity": [85 for _ in range(48)],
            "visibility": [400 if 4 <= i <= 8 else 10000 for i in range(48)]
        })
        daily_dates = [pd.to_datetime(now.date() + timedelta(days=i)) for i in range(7)]
        severe_daily = pd.DataFrame({
            "date": daily_dates,
            "temp_max": [43.0, 41.0, 32.0, 30.0, 29.0, 28.0, 28.0],
            "temp_min": [28.0, 27.0, 22.0, 20.0, 19.0, 18.0, 18.0],
            "precipitation": [65.0, 45.0, 5.0, 0.0, 0.0, 0.0, 0.0],
            "wind_speed": [75.0, 50.0, 18.0, 14.0, 12.0, 10.0, 10.0]
        })
        current_data = {
            "temperature": 42.5,
            "wind_speed": 75.0,
            "precipitation": 25.0,
            "humidity": 85.0,
            "pressure": 992.0
        }

        events = evaluate_extreme_weather_events(
            current=current_data,
            hourly_df=severe_hourly,
            daily_df=severe_daily,
            location_name="Bengaluru",
            timezone="Asia/Kolkata"
        )
        self.assertGreater(len(events), 0)

        # Check required timeline fields on all detected events
        for ev in events:
            self.assertIn("event", ev)
            self.assertIn("location", ev)
            self.assertIn("probability", ev)
            self.assertIn("severity", ev)
            self.assertIn("risk_level", ev)
            self.assertIn("expected_start", ev)
            self.assertIn("expected_peak", ev)
            self.assertIn("expected_weakening", ev)
            self.assertIn("expected_end", ev)
            self.assertIn("estimated_duration", ev)
            self.assertIn("safety_precautions", ev)

        # Check specific event detections
        event_names = [e["event"] for e in events]
        self.assertTrue(any("Heavy Rainfall" in name or "Flood" in name for name in event_names))
        self.assertTrue(any("Strong Wind" in name or "Gale" in name for name in event_names))
        self.assertTrue(any("Heatwave" in name or "Extreme Temperature" in name for name in event_names))

        # Test Plotly Gantt timeline chart generation
        fig = plot_weather_event_timeline(events, severe_hourly)
        self.assertIsNotNone(fig)
        self.assertIn("data", fig.to_dict())

    def test_cyclone_surveillance_and_official_archive(self):
        """Test active cyclone surveillance rules, official classifications, and archive integrity."""
        # 1. Clear surveillance test (normal conditions)
        clear_check = check_active_cyclone_surveillance(
            lat=12.97,
            lon=77.59,
            current_wind_speed=20.0,
            current_pressure=1012.0
        )
        self.assertFalse(clear_check["active"])
        self.assertIn(
            "No active cyclone detected in the selected monitoring area based on the latest available official data.",
            clear_check["message"]
        )

        # 2. Severe cyclone detection test (winds > 62 km/h and low pressure)
        cyclone_check = check_active_cyclone_surveillance(
            lat=14.5,
            lon=81.2,
            current_wind_speed=95.0,
            current_pressure=980.0
        )
        self.assertTrue(cyclone_check["active"])
        self.assertIn("cyclone_details", cyclone_check)
        self.assertIn("landfall_location", cyclone_check["cyclone_details"])
        self.assertIn("landfall_time", cyclone_check["cyclone_details"])

        # 3. IMD/WMO Intensity classification scale tests
        class_dep = classify_cyclone_intensity(45.0)
        self.assertEqual(class_dep["code"], "D")
        self.assertEqual(class_dep["classification"], "Depression")

        class_cs = classify_cyclone_intensity(75.0)
        self.assertEqual(class_cs["code"], "CS")
        self.assertEqual(class_cs["classification"], "Cyclonic Storm")

        class_vscs = classify_cyclone_intensity(140.0)
        self.assertEqual(class_vscs["code"], "VSCS")
        self.assertEqual(class_vscs["classification"], "Very Severe Cyclonic Storm")

        class_sucs = classify_cyclone_intensity(230.0)
        self.assertEqual(class_sucs["code"], "SuCS")
        self.assertEqual(class_sucs["classification"], "Super Cyclonic Storm")

        # 4. Official Archive validation (Michaung, Biparjoy, Mocha)
        self.assertIn("Cyclone Michaung (2023)", OFFICIAL_CYCLONE_ARCHIVE)
        self.assertIn("Cyclone Biparjoy (2023)", OFFICIAL_CYCLONE_ARCHIVE)
        self.assertIn("Cyclone Mocha (2023)", OFFICIAL_CYCLONE_ARCHIVE)

        michaung = OFFICIAL_CYCLONE_ARCHIVE["Cyclone Michaung (2023)"]
        self.assertEqual(michaung["category_code"], "SCS")
        self.assertIn("Bapatla", michaung["landfall_location"])
        self.assertGreater(len(michaung["track_points"]), 3)

        # 5. Plotly tracking map generation
        fig_map = plot_cyclone_tracking_map(michaung)
        self.assertIsNotNone(fig_map)
        self.assertIn("data", fig_map.to_dict())

    def test_official_weather_alerts_service(self):
        """Test generation of CAP/WMO compliant official weather alerts."""
        detected_events = [
            {
                "event": "Heavy Rainfall",
                "severity": "SEVERE",
                "risk_level": "High",
                "expected_start": "26 November 2026 – 02:30 PM IST",
                "expected_end": "26 November 2026 – 08:30 PM IST",
                "safety_precautions": "Avoid waterlogged roads and low-lying underpasses."
            }
        ]
        alerts = generate_official_weather_alerts(
            events=detected_events,
            location_name="Bengaluru",
            timezone="Asia/Kolkata"
        )
        self.assertEqual(len(alerts), 1)
        alert = alerts[0]
        self.assertTrue("RED ALERT" in alert["title"] or "ORANGE ALERT" in alert["title"] or "ALERT" in alert["title"])
        self.assertEqual(alert["area"], "Bengaluru")
        self.assertIn("Meteorological", alert["issuing_authority"])
        self.assertEqual(alert["valid_from"], "26 November 2026 – 02:30 PM IST")
        self.assertEqual(alert["valid_until"], "26 November 2026 – 08:30 PM IST")
        self.assertEqual(alert["action"], "Avoid waterlogged roads and low-lying underpasses.")

    def test_stormvision_hazards_complete_integration(self):
        """Test evaluate_stormvision_hazards returns all new intelligence engines."""
        current = {"temperature": 25.0, "wind_speed": 12.0, "precipitation": 0.0, "pressure": 1013.0}
        hourly_df = pd.DataFrame({"time": pd.date_range("2026-11-26", periods=24, freq="h"), "temperature": 25.0, "precipitation": 0.0, "wind_speed": 12.0})
        daily_df = pd.DataFrame({"date": pd.date_range("2026-11-26", periods=7), "temp_max": 28.0, "temp_min": 18.0, "precipitation": 0.0, "wind_speed": 12.0})

        res = evaluate_stormvision_hazards(current, daily_df, hourly_df, location_name="Bengaluru")
        self.assertIn("risk_level", res)
        self.assertIn("composite_score", res)
        self.assertIn("alerts", res)
        self.assertIn("extreme_events", res)
        self.assertIn("timeline_events", res)
        self.assertIn("official_alerts", res)
        self.assertIn("cyclone_surveillance", res)
        self.assertFalse(res["cyclone_surveillance"]["active"])



if __name__ == "__main__":
    unittest.main()

