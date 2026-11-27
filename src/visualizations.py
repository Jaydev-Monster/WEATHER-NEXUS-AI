"""
Interactive Visualization Engine using Plotly.
Provides dark-themed, publication-ready meteorological charts with glowing accents,
hover tooltips, dual-axis displays, and responsive layouts.
"""
from typing import List
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Standard Theme Layout Configuration
PLOT_THEME = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(15, 23, 42, 0.6)",
    "plot_bgcolor": "rgba(15, 23, 42, 0.4)",
    "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#f1f5f9"},
    "hoverlabel": {
        "bgcolor": "#1e293b",
        "font_size": 13,
        "font_family": "Plus Jakarta Sans, sans-serif"
    },
    "margin": {"t": 45, "b": 40, "l": 50, "r": 40}
}

def plot_temperature_trends(df: pd.DataFrame, title: str = "Temperature History & Trends") -> go.Figure:
    """Line chart showing Max, Min, and Mean temperatures with 7-day moving average."""
    fig = go.Figure()

    if "temp_max" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_max"],
            name="Max Temp",
            mode="lines",
            line={"color": "#f87171", "width": 1.8},
            hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Max Temp:</b> %{y:.1f}°C<extra></extra>"
        ))

    if "temp_min" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_min"],
            name="Min Temp",
            mode="lines",
            line={"color": "#38bdf8", "width": 1.8},
            hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Min Temp:</b> %{y:.1f}°C<extra></extra>"
        ))

    if "temp_mean" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_mean"],
            name="Mean Temp",
            mode="lines",
            line={"color": "#fbbf24", "width": 2.2, "dash": "solid"},
            hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Mean Temp:</b> %{y:.1f}°C<extra></extra>"
        ))

        # 7-day rolling average for smoother trend visualization
        if len(df) > 14:
            roll_mean = df["temp_mean"].rolling(window=7, min_periods=3).mean()
            fig.add_trace(go.Scatter(
                x=df["date"], y=roll_mean,
                name="7-Day Rolling Avg",
                mode="lines",
                line={"color": "#a855f7", "width": 2.5, "dash": "dot"},
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>7d Trend:</b> %{y:.1f}°C<extra></extra>"
            ))

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>{title}</b>",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x unified"
    )
    return fig

def plot_temperature_range_band(df: pd.DataFrame, title: str = "Daily Temperature Range Band (Min - Max)") -> go.Figure:
    """Shaded range band chart highlighting diurnal temperature variation."""
    fig = go.Figure()

    if "temp_max" in df.columns and "temp_min" in df.columns:
        # Lower bound (invisible baseline)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_min"],
            name="Min Temp",
            mode="lines",
            line={"color": "rgba(56, 189, 248, 0.4)", "width": 1},
            showlegend=False,
            hoverinfo="skip"
        ))

        # Upper bound filled down to lower bound
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["temp_max"],
            name="Diurnal Range (Min to Max)",
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.18)",
            line={"color": "#38bdf8", "width": 1.5},
            hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Max Temp:</b> %{y:.1f}°C<extra></extra>"
        ))

        if "temp_mean" in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["temp_mean"],
                name="Daily Mean",
                mode="lines",
                line={"color": "#ffffff", "width": 2},
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Mean:</b> %{y:.1f}°C<extra></extra>"
            ))

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>{title}</b>",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig

def plot_precipitation_bars(df: pd.DataFrame, title: str = "Precipitation & Cumulative Rainfall") -> go.Figure:
    """Dual-axis chart: Daily rainfall bars and cumulative rainfall line."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if "precipitation" in df.columns:
        # Daily bars
        fig.add_trace(
            go.Bar(
                x=df["date"], y=df["precipitation"],
                name="Daily Rain (mm)",
                marker_color="#06b6d4",
                opacity=0.85,
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Precip:</b> %{y:.1f} mm<extra></extra>"
            ),
            secondary_y=False
        )

        # Cumulative line
        cumulative = df["precipitation"].fillna(0).cumsum()
        fig.add_trace(
            go.Scatter(
                x=df["date"], y=cumulative,
                name="Cumulative Total (mm)",
                mode="lines",
                line={"color": "#38bdf8", "width": 2.5, "dash": "dash"},
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Cumulative:</b> %{y:.1f} mm<extra></extra>"
            ),
            secondary_y=True
        )

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>{title}</b>",
        xaxis_title="Date",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    fig.update_yaxes(title_text="Daily Rainfall (mm)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative (mm)", secondary_y=True, showgrid=False)
    return fig

def plot_humidity_and_wind(df: pd.DataFrame, title: str = "Humidity & Wind Speed Trends") -> go.Figure:
    """Dual-axis chart comparing Relative Humidity and Wind Speed."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if "relative_humidity" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"], y=df["relative_humidity"],
                name="Relative Humidity (%)",
                mode="lines",
                line={"color": "#34d399", "width": 2},
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Humidity:</b> %{y:.1f}%<extra></extra>"
            ),
            secondary_y=False
        )

    if "wind_speed" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"], y=df["wind_speed"],
                name="Wind Speed (km/h)",
                mode="lines",
                line={"color": "#f59e0b", "width": 2},
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Wind Speed:</b> %{y:.1f} km/h<extra></extra>"
            ),
            secondary_y=True
        )

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>{title}</b>",
        xaxis_title="Date",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    fig.update_yaxes(title_text="Relative Humidity (%)", secondary_y=False, range=[0, 105])
    fig.update_yaxes(title_text="Wind Speed (km/h)", secondary_y=True, showgrid=False)
    return fig

def plot_monthly_aggregations(monthly_df: pd.DataFrame) -> go.Figure:
    """Subplots showing monthly mean temperature and total rainfall."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Monthly Average Temperature (°C)", "Monthly Total Rainfall (mm)")
    )

    x_labels = monthly_df["year_month"] if "year_month" in monthly_df.columns else monthly_df["month_name"]

    if "temp_mean" in monthly_df.columns:
        fig.add_trace(
            go.Bar(
                x=x_labels, y=monthly_df["temp_mean"],
                name="Mean Temp",
                marker_color="#f59e0b",
                hovertemplate="<b>Period:</b> %{x}<br><b>Mean Temp:</b> %{y:.1f}°C<extra></extra>"
            ),
            row=1, col=1
        )

    if "precipitation" in monthly_df.columns:
        fig.add_trace(
            go.Bar(
                x=x_labels, y=monthly_df["precipitation"],
                name="Total Rainfall",
                marker_color="#06b6d4",
                hovertemplate="<b>Period:</b> %{x}<br><b>Rainfall:</b> %{y:.1f} mm<extra></extra>"
            ),
            row=1, col=2
        )

    fig.update_layout(
        **PLOT_THEME,
        showlegend=False,
        title="<b>Monthly Meteorological Aggregations</b>"
    )
    return fig

def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap with custom teal/cyan color scale."""
    if corr_df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOT_THEME, title="Insufficient Numeric Variables for Correlation Heatmap")
        return fig

    z = corr_df.values
    x = list(corr_df.columns)
    y = list(corr_df.index)

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y,
        colorscale=[
            [0.0, "#0f172a"],
            [0.5, "#1e293b"],
            [1.0, "#00D2FF"]
        ],
        zmin=-1.0, zmax=1.0,
        text=np.round(z, 2),
        texttemplate="%{text}",
        textfont={"size": 13, "color": "#f8fafc"},
        hoverongaps=False,
        colorbar={"title": "Correlation (r)"}
    ))

    fig.update_layout(
        **PLOT_THEME,
        title="<b>Pearson Correlation Heatmap (Numeric Weather Variables)</b>"
    )
    return fig

def plot_seasonal_distribution(df: pd.DataFrame) -> go.Figure:
    """Seasonal boxplots for temperature comparison."""
    if df is None or df.empty or "date" not in df.columns or "temp_mean" not in df.columns:
        return go.Figure()

    from src.analytics import assign_meteorological_season
    s_df = df.copy()
    s_df["season"] = s_df["date"].dt.month.apply(assign_meteorological_season)

    fig = px.box(
        s_df, x="season", y="temp_mean",
        color="season",
        color_discrete_sequence=["#38bdf8", "#34d399", "#f59e0b", "#f87171"],
        labels={"season": "Season", "temp_mean": "Daily Mean Temp (°C)"},
        title="<b>Seasonal Temperature Distribution</b>"
    )
    fig.update_layout(**PLOT_THEME, showlegend=False)
    return fig

def plot_hourly_forecast(hourly_df: pd.DataFrame) -> go.Figure:
    """Hourly forecast line chart with Temperature, Feels-like, and Precip Probability."""
    if hourly_df.empty:
        return go.Figure()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Temperature
    fig.add_trace(
        go.Scatter(
            x=hourly_df["time"], y=hourly_df["temperature"],
            name="Temperature (°C)",
            mode="lines",
            line={"color": "#f59e0b", "width": 2.5},
            hovertemplate="<b>Time:</b> %{x|%a %H:%M}<br><b>Temp:</b> %{y:.1f}°C<extra></extra>"
        ),
        secondary_y=False
    )

    # Apparent Temperature
    if "feels_like" in hourly_df.columns:
        fig.add_trace(
            go.Scatter(
                x=hourly_df["time"], y=hourly_df["feels_like"],
                name="Feels Like (°C)",
                mode="lines",
                line={"color": "#fb923c", "width": 1.5, "dash": "dot"},
                hovertemplate="<b>Feels Like:</b> %{y:.1f}°C<extra></extra>"
            ),
            secondary_y=False
        )

    # Precipitation Probability
    if "precip_probability" in hourly_df.columns:
        fig.add_trace(
            go.Bar(
                x=hourly_df["time"], y=hourly_df["precip_probability"],
                name="Rain Chance (%)",
                marker_color="#06b6d4",
                opacity=0.35,
                hovertemplate="<b>Rain Probability:</b> %{y}%<extra></extra>"
            ),
            secondary_y=True
        )

    fig.update_layout(
        **PLOT_THEME,
        title="<b>Hourly Forecast Trends (Next 48-72 Hours)</b>",
        xaxis_title="Time",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    fig.update_yaxes(title_text="Temperature (°C)", secondary_y=False)
    fig.update_yaxes(title_text="Precipitation Probability (%)", secondary_y=True, range=[0, 100], showgrid=False)
    return fig

def plot_ml_actual_vs_predicted(dates: pd.Series, actual: np.ndarray, predicted: np.ndarray, model_name: str = "Random Forest") -> go.Figure:
    """Timeline comparison of actual observations vs machine learning predictions on test set."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates, y=actual,
        name="Actual Observation",
        mode="lines",
        line={"color": "#38bdf8", "width": 2},
        hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Actual:</b> %{y:.2f}°C<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=dates, y=predicted,
        name=f"Predicted ({model_name})",
        mode="lines",
        line={"color": "#f59e0b", "width": 2, "dash": "dash"},
        hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Predicted:</b> %{y:.2f}°C<extra></extra>"
    ))

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>Model Evaluation: Actual vs. Predicted Temperature ({model_name})</b>",
        xaxis_title="Date",
        yaxis_title="Next-Day Mean Temperature (°C)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig

def plot_ml_scatter(actual: np.ndarray, predicted: np.ndarray, model_name: str = "Model") -> go.Figure:
    """Scatter plot with 45-degree ideal regression line."""
    fig = go.Figure()

    min_val = min(float(np.min(actual)), float(np.min(predicted))) - 2
    max_val = max(float(np.max(actual)), float(np.max(predicted))) + 2

    # 45-degree reference line
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        name="Ideal Perfect Fit (y = x)",
        mode="lines",
        line={"color": "#64748b", "dash": "dash", "width": 1.5}
    ))

    # Actual vs Predicted points
    fig.add_trace(go.Scatter(
        x=actual, y=predicted,
        name="Predictions",
        mode="markers",
        marker={"color": "#06b6d4", "size": 6, "opacity": 0.75, "line": {"width": 0.5, "color": "#ffffff"}},
        hovertemplate="<b>Actual:</b> %{x:.2f}°C<br><b>Predicted:</b> %{y:.2f}°C<extra></extra>"
    ))

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>Scatter Plot: Actual vs. Predicted ({model_name})</b>",
        xaxis_title="Actual Temperature (°C)",
        yaxis_title="Predicted Temperature (°C)",
        xaxis={"range": [min_val, max_val]},
        yaxis={"range": [min_val, max_val]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1}
    )
    return fig

def plot_feature_importance(features: List[str], importances: List[float]) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importance scores."""
    df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=df["Importance"],
        y=df["Feature"],
        orientation="h",
        marker_color="#38bdf8",
        hovertemplate="<b>Feature:</b> %{y}<br><b>Importance:</b> %{x:.4f}<extra></extra>"
    ))

    fig.update_layout(
        **PLOT_THEME,
        title="<b>Machine Learning Feature Importance (Random Forest Regressor)</b>",
        xaxis_title="Relative Feature Importance Score",
        yaxis_title="Engineered Feature"
    )
    return fig
