"""
Weather Time Machine Engine.
Compares historical observed weather with current conditions and future numerical forecasts,
computes Year-over-Year (YoY) climatological variance, and generates multi-temporal visualizations.
"""
from typing import Dict, Tuple, Any, Optional
from datetime import datetime, date
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config import PLOT_THEME


def build_past_present_future_timeline(
    historical_df: pd.DataFrame,
    current: Optional[Dict[str, Any]] = None,
    forecast_df: Optional[pd.DataFrame] = None,
    variable: str = "temp_mean",
    var_label: str = "Mean Temperature (°C)"
) -> go.Figure:
    """
    Constructs a unified, seamless time-series chart clearly separating:
    - Observed Historical Data (Solid line / cyan)
    - Current Observation (Pulsing marker / amber)
    - Numerical Forecast (Dashed line / purple)
    """
    fig = go.Figure()

    # 1. Historical Actuals (Solid Line)
    if historical_df is not None and not historical_df.empty and variable in historical_df.columns:
        h_df = historical_df.copy().sort_values("date")
        fig.add_trace(go.Scatter(
            x=h_df["date"],
            y=h_df[variable],
            name="Observed Ground-Truth (Historical)",
            mode="lines",
            line=dict(color="#00f0ff", width=2.2),
            hovertemplate="<b>Historical Observation</b><br>Date: %{x|%Y-%m-%d}<br>Value: %{y:.1f}<extra></extra>"
        ))

    # 2. Current Telemetry (Highlighted Point)
    if current and current.get("temperature") is not None:
        c_time = pd.to_datetime(current.get("time", datetime.now()))
        c_val = current.get("temperature") if variable in ["temp_mean", "temp_max", "temp_min"] else current.get(variable, 0.0)
        if c_val is not None:
            fig.add_trace(go.Scatter(
                x=[c_time],
                y=[c_val],
                name="Current Live Telemetry",
                mode="markers",
                marker=dict(color="#fbbf24", size=14, symbol="diamond", line=dict(width=2, color="#ffffff")),
                hovertemplate="<b>Current Observation</b><br>Time: %{x|%Y-%m-%d %H:%M}<br>Value: %{y:.1f}<extra></extra>"
            ))

    # 3. Numerical Forecast (Dashed Line)
    if forecast_df is not None and not forecast_df.empty and variable in forecast_df.columns:
        f_df = forecast_df.copy().sort_values("date")
        fig.add_trace(go.Scatter(
            x=f_df["date"],
            y=f_df[variable],
            name="Numerical Forecast (Model Projection)",
            mode="lines+markers",
            line=dict(color="#c084fc", width=2.5, dash="dash"),
            marker=dict(size=6, color="#c084fc"),
            hovertemplate="<b>Future Forecast Projection</b><br>Date: %{x|%Y-%m-%d}<br>Predicted: %{y:.1f}<extra></extra>"
        ))

    fig.update_layout(
        **PLOT_THEME,
        title=f"<b>Weather Time Machine: Past Actuals vs. Present vs. Future Projections ({var_label})</b>",
        xaxis_title="Timeline",
        yaxis_title=var_label,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )

    return fig


def compute_year_over_year_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes Year-over-Year (YoY) temperature and precipitation differentials
    when the dataset spans two or more calendar years.
    """
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame(), {"has_yoy": False, "message": "Dataset is empty."}

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["month_name"] = data["date"].dt.strftime("%b")

    years = sorted(data["year"].unique())
    if len(years) < 2:
        return pd.DataFrame(), {
            "has_yoy": False,
            "years": years,
            "message": f"Dataset contains only {len(years)} year ({years}). At least 2 years are required for Year-over-Year comparisons."
        }

    agg_rules = {}
    if "temp_mean" in data.columns: agg_rules["temp_mean"] = "mean"
    elif "temp_max" in data.columns: agg_rules["temp_max"] = "mean"
    if "precipitation" in data.columns: agg_rules["precipitation"] = "sum"
    if "wind_speed" in data.columns: agg_rules["wind_speed"] = "mean"

    monthly = data.groupby(["year", "month", "month_name"]).agg(agg_rules).reset_index().round(2)

    # Pivot for direct delta comparison between latest two years
    latest_yr = years[-1]
    prev_yr = years[-2]

    m_latest = monthly[monthly["year"] == latest_yr].set_index("month")
    m_prev = monthly[monthly["year"] == prev_yr].set_index("month")

    comparison_rows = []
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for m in range(1, 13):
        m_name = month_names[m - 1]
        t_latest = m_latest.loc[m, "temp_mean"] if m in m_latest.index and "temp_mean" in m_latest.columns else None
        t_prev = m_prev.loc[m, "temp_mean"] if m in m_prev.index and "temp_mean" in m_prev.columns else None
        p_latest = m_latest.loc[m, "precipitation"] if m in m_latest.index and "precipitation" in m_latest.columns else None
        p_prev = m_prev.loc[m, "precipitation"] if m in m_prev.index and "precipitation" in m_prev.columns else None

        t_delta = round(t_latest - t_prev, 2) if (t_latest is not None and t_prev is not None) else None
        p_delta = round(p_latest - p_prev, 2) if (p_latest is not None and p_prev is not None) else None

        comparison_rows.append({
            "month": m,
            "month_name": m_name,
            f"temp_{prev_yr}": t_prev,
            f"temp_{latest_yr}": t_latest,
            "temp_yoy_delta": t_delta,
            f"rain_{prev_yr}": p_prev,
            f"rain_{latest_yr}": p_latest,
            "rain_yoy_delta": p_delta
        })

    comp_df = pd.DataFrame(comparison_rows)
    valid_deltas = comp_df["temp_yoy_delta"].dropna()
    avg_warming_delta = round(float(valid_deltas.mean()), 2) if not valid_deltas.empty else 0.0

    summary = {
        "has_yoy": True,
        "years": years,
        "latest_year": latest_yr,
        "previous_year": prev_yr,
        "mean_temp_yoy_delta": avg_warming_delta,
        "warming_trend": avg_warming_delta > 0
    }

    return comp_df, summary


def plot_yoy_comparison_chart(comp_df: pd.DataFrame, summary: Dict[str, Any]) -> go.Figure:
    """
    Renders Year-over-Year comparative bar chart for temperature and precipitation.
    """
    if comp_df.empty or not summary.get("has_yoy"):
        fig = go.Figure()
        fig.update_layout(**PLOT_THEME, title="Insufficient Multi-Year Data for YoY Analysis")
        return fig

    y1 = summary["previous_year"]
    y2 = summary["latest_year"]

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"Mean Temperature Comparison ({y1} vs. {y2})",
            f"Total Precipitation Comparison ({y1} vs. {y2})"
        )
    )

    # Temperature Bars
    fig.add_trace(
        go.Bar(
            x=comp_df["month_name"],
            y=comp_df[f"temp_{y1}"],
            name=f"{y1} Temp (°C)",
            marker_color="#38bdf8",
            hovertemplate=f"<b>{y1}</b>: %{{y:.1f}}°C<extra></extra>"
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(
            x=comp_df["month_name"],
            y=comp_df[f"temp_{y2}"],
            name=f"{y2} Temp (°C)",
            marker_color="#f59e0b",
            hovertemplate=f"<b>{y2}</b>: %{{y:.1f}}°C<extra></extra>"
        ),
        row=1, col=1
    )

    # Rainfall Bars
    fig.add_trace(
        go.Bar(
            x=comp_df["month_name"],
            y=comp_df[f"rain_{y1}"],
            name=f"{y1} Rain (mm)",
            marker_color="#0284c7",
            hovertemplate=f"<b>{y1}</b>: %{{y:.1f}} mm<extra></extra>"
        ),
        row=1, col=2
    )
    fig.add_trace(
        go.Bar(
            x=comp_df["month_name"],
            y=comp_df[f"rain_{y2}"],
            name=f"{y2} Rain (mm)",
            marker_color="#00f0ff",
            hovertemplate=f"<b>{y2}</b>: %{{y:.1f}} mm<extra></extra>"
        ),
        row=1, col=2
    )

    fig.update_layout(
        **PLOT_THEME,
        barmode="group",
        title=f"<b>Climatological Year-over-Year Dynamic ({y1} vs. {y2})</b>",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )

    return fig
