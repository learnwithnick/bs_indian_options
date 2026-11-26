"""Plotly chart helpers with a dark institutional trading-terminal theme.

Green = calls / positive, Red = puts / negative, muted grid on near-black.
Every helper returns a go.Figure the Streamlit layer renders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Palette (dark terminal).
BG = "#0b0f1a"          # near-black navy
PANEL = "#121826"
GRID = "#1f2a3d"
TEXT = "#d7e0f0"
GREEN = "#26d07c"       # calls / up
RED = "#ff5c6c"         # puts / down
BLUE = "#4ea8ff"
AMBER = "#ffb02e"
PURPLE = "#b388ff"

MODEL_COLORS = {
    "Market": TEXT,
    "Black-Scholes": BLUE,
    "Random Forest": GREEN,
    "Gradient Boosting": AMBER,
}


def _apply_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color=TEXT, size=16)),
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=50, r=24, t=50, b=44),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                    yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def call_put_sweep(df: pd.DataFrame, x_col: str, title: str, x_label: str) -> go.Figure:
    """Line chart of Call & Put price against a swept parameter."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df[x_col], y=df["Call"], name="Call",
                             line=dict(color=GREEN, width=2.5)))
    fig.add_trace(go.Scatter(x=df[x_col], y=df["Put"], name="Put",
                             line=dict(color=RED, width=2.5)))
    fig.update_layout(xaxis_title=x_label, yaxis_title="Option price")
    return _apply_theme(fig, title)


def model_comparison_scatter(df: pd.DataFrame, x_col: str,
                             market_col: str, model_cols: dict,
                             title: str, x_label: str) -> go.Figure:
    """Overlay market premium and each model's prediction against a spine
    (e.g. strike). ``model_cols`` maps display name -> column name."""
    fig = go.Figure()
    d = df.sort_values(x_col)
    fig.add_trace(go.Scatter(
        x=d[x_col], y=d[market_col], name="Market", mode="markers",
        marker=dict(color=TEXT, size=6, opacity=0.7)))
    for name, col in model_cols.items():
        if col in d.columns:
            fig.add_trace(go.Scatter(
                x=d[x_col], y=d[col], name=name, mode="lines",
                line=dict(color=MODEL_COLORS.get(name, PURPLE), width=2)))
    fig.update_layout(xaxis_title=x_label, yaxis_title="Premium")
    return _apply_theme(fig, title)


def predicted_vs_actual(df: pd.DataFrame, market_col: str,
                        model_cols: dict, title: str) -> go.Figure:
    """Predicted-vs-actual scatter with a 45-degree reference line."""
    fig = go.Figure()
    all_vals = [df[market_col]]
    for name, col in model_cols.items():
        if col in df.columns:
            all_vals.append(df[col])
            fig.add_trace(go.Scatter(
                x=df[market_col], y=df[col], name=name, mode="markers",
                marker=dict(color=MODEL_COLORS.get(name, PURPLE), size=5, opacity=0.6)))
    lo = float(np.nanmin([v.min() for v in all_vals]))
    hi = float(np.nanmax([v.max() for v in all_vals]))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], name="Perfect fit",
                             mode="lines", line=dict(color=GRID, dash="dash")))
    fig.update_layout(xaxis_title="Market premium", yaxis_title="Predicted premium")
    return _apply_theme(fig, title)


def error_by_moneyness(df: pd.DataFrame, title: str) -> go.Figure:
    """Grouped bar of MAE by moneyness bucket for each model.

    Expects a long dataframe with columns: moneyness_bucket, Model, MAE.
    """
    fig = go.Figure()
    for name in df["Model"].unique():
        sub = df[df["Model"] == name]
        fig.add_trace(go.Bar(x=sub["moneyness_bucket"], y=sub["MAE"], name=name,
                             marker_color=MODEL_COLORS.get(name, PURPLE)))
    fig.update_layout(barmode="group", xaxis_title="Moneyness bucket",
                      yaxis_title="MAE")
    return _apply_theme(fig, title)


def metric_bars(metric_df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    """Simple bar chart of one metric across models."""
    fig = go.Figure(go.Bar(
        x=metric_df["Model"], y=metric_df[metric],
        marker_color=[MODEL_COLORS.get(m, PURPLE) for m in metric_df["Model"]]))
    fig.update_layout(yaxis_title=metric)
    return _apply_theme(fig, title, height=360)
