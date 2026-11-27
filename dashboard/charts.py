"""Plotly chart builders.

All charts share a single theme function so the dashboard looks consistent in
both dark and light mode. Colours come from ``config.CLASS_COLORS`` so a class
always has the same colour in the video overlay, the legend and every chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

FONT_FAMILY = "Inter, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "paper": "#080D0A",
        "bg_soft": "#101A13",
        "plot": "#101A13",
        "surface": "#142019",
        "text": "#FFFFFF",
        "muted": "#A7B5AA",
        "grid": "rgba(38, 56, 44, 0.55)",
        "line": "#26382C",
        "accent": "#10B981",
        "accent_soft": "rgba(16, 185, 129, 0.14)",
        "accent_glow": "rgba(16, 185, 129, 0.28)",
        "secondary": "#86EFAC",
        "control": "#142019",
        "good": "#10B981",
        "good_soft": "rgba(16, 185, 129, 0.15)",
        "warning": "#F59E0B",
        "warning_soft": "rgba(245, 158, 11, 0.12)",
        "danger": "#EF4444",
        "danger_soft": "rgba(239, 68, 68, 0.12)",
    },
    "light": {
        "paper": "#080D0A",
        "bg_soft": "#101A13",
        "plot": "#101A13",
        "surface": "#142019",
        "text": "#FFFFFF",
        "muted": "#A7B5AA",
        "grid": "rgba(38, 56, 44, 0.55)",
        "line": "#26382C",
        "accent": "#10B981",
        "accent_soft": "rgba(16, 185, 129, 0.14)",
        "accent_glow": "rgba(16, 185, 129, 0.28)",
        "secondary": "#86EFAC",
        "control": "#142019",
        "good": "#10B981",
        "good_soft": "rgba(16, 185, 129, 0.15)",
        "warning": "#F59E0B",
        "warning_soft": "rgba(245, 158, 11, 0.12)",
        "danger": "#EF4444",
        "danger_soft": "rgba(239, 68, 68, 0.12)",
    },
}

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def theme(theme_name: str = "dark") -> dict[str, str]:
    return THEMES.get(theme_name, THEMES["dark"])


def _base_layout(fig: go.Figure, theme_name: str, height: int = 340, title: str = "") -> go.Figure:
    tokens = theme(theme_name)
    fig.update_layout(
        height=height,
        paper_bgcolor=tokens["paper"],
        plot_bgcolor=tokens["plot"],
        font=dict(family=FONT_FAMILY, color=tokens["text"], size=13),
        margin=dict(l=12, r=12, t=48 if title else 16, b=12),
        title=dict(text=title, font=dict(size=15, color=tokens["text"])) if title else None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=tokens["muted"], size=12),
        ),
        hoverlabel=dict(
            bgcolor=tokens["surface"],
            font=dict(color=tokens["text"], family=FONT_FAMILY),
            bordercolor=tokens["line"],
        ),
    )
    fig.update_xaxes(
        gridcolor=tokens["grid"],
        zerolinecolor=tokens["line"],
        linecolor=tokens["line"],
        tickfont=dict(color=tokens["muted"]),
        title_font=dict(color=tokens["muted"]),
    )
    fig.update_yaxes(
        gridcolor=tokens["grid"],
        zerolinecolor=tokens["line"],
        linecolor=tokens["line"],
        tickfont=dict(color=tokens["muted"]),
        title_font=dict(color=tokens["muted"]),
    )
    return fig


def empty_figure(message: str, theme_name: str = "dark", height: int = 340) -> go.Figure:
    """Placeholder figure explaining that real data is not available yet."""
    tokens = theme(theme_name)
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        font=dict(color=tokens["muted"], size=14, family=FONT_FAMILY),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base_layout(fig, theme_name, height=height)


# --------------------------------------------------------------------------- #
# Distribution charts
# --------------------------------------------------------------------------- #
def behaviour_pie(df: pd.DataFrame, theme_name: str = "dark", title: str = "Behaviour Distribution") -> go.Figure:
    """Donut chart of observation counts per behaviour class."""
    if df is None or df.empty or int(df["observations"].sum()) == 0:
        return empty_figure("No observations recorded for this session yet.", theme_name)

    data = df[df["observations"] > 0].copy()
    fig = go.Figure(
        go.Pie(
            labels=data["class_name"],
            values=data["observations"],
            hole=0.55,
            sort=False,
            marker=dict(
                colors=[config.CLASS_COLORS.get(c, "#94A3B8") for c in data["class_name"]],
                line=dict(color=theme(theme_name)["paper"], width=2),
            ),
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="%{label}<br>%{value} observations<br>%{percent}<extra></extra>",
        )
    )
    total = int(data["observations"].sum())
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px'>observations</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color=theme(theme_name)["text"], family=FONT_FAMILY),
    )
    fig.update_layout(showlegend=True)
    return _base_layout(fig, theme_name, height=380, title=title)


def behaviour_bar(
    df: pd.DataFrame,
    theme_name: str = "dark",
    title: str = "Activity Statistics",
    value_column: str = "observations",
    horizontal: bool = True,
) -> go.Figure:
    """Bar chart of activity counts (observations or unique tracks)."""
    if df is None or df.empty or int(df[value_column].sum()) == 0:
        return empty_figure("No activity statistics available yet.", theme_name)

    data = df[df[value_column] > 0].copy()
    colors = [config.CLASS_COLORS.get(c, "#94A3B8") for c in data["class_name"]]

    if horizontal:
        fig = go.Figure(
            go.Bar(
                x=data[value_column],
                y=data["class_name"],
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=data[value_column],
                textposition="outside",
                hovertemplate="%{y}: %{x}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(
            go.Bar(
                x=data["class_name"],
                y=data[value_column],
                marker=dict(color=colors, line=dict(width=0)),
                hovertemplate="%{x}: %{y}<extra></extra>",
            )
        )
    return _base_layout(fig, theme_name, height=380, title=title)


def group_bar(df: pd.DataFrame, theme_name: str = "dark", title: str = "Behaviour Groups") -> go.Figure:
    """Compact KPI-group bar chart for the home page."""
    if df is None or df.empty or int(df["observations"].sum()) == 0:
        return empty_figure("No observations recorded yet.", theme_name, height=280)

    palette = {"other": "#94A3B8"}
    for _group, _members in config.KPI_GROUPS.items():
        palette[_group] = config.CLASS_COLORS.get(_members[0], "#94A3B8") if _members else "#94A3B8"
    fig = go.Figure(
        go.Bar(
            x=df["label"],
            y=df["observations"],
            marker=dict(color=[palette.get(g, "#94A3B8") for g in df["group"]], line=dict(width=0)),
            hovertemplate="%{x}: %{y}<extra></extra>",
        )
    )
    return _base_layout(fig, theme_name, height=280, title=title)


# --------------------------------------------------------------------------- #
# Time based charts
# --------------------------------------------------------------------------- #
def timeline_chart(df: pd.DataFrame, theme_name: str = "dark", title: str = "Detections Over Session Progress") -> go.Figure:
    """Stacked area chart of behaviour counts across the session/video."""
    if df is None or df.empty:
        return empty_figure("Not enough data to build a timeline yet.", theme_name, height=380)

    fig = go.Figure()
    for class_name in config.CLASS_NAMES:
        subset = df[df["class_name"] == class_name]
        if subset.empty or int(subset["observations"].sum()) == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["progress_pct"],
                y=subset["observations"],
                name=class_name,
                mode="lines",
                stackgroup="one",
                line=dict(width=0.6, color=config.CLASS_COLORS.get(class_name)),
                fillcolor=config.CLASS_COLORS.get(class_name),
                hovertemplate=f"{class_name}<br>%{{x:.0f}}% through<br>%{{y}} observations<extra></extra>",
            )
        )
    fig.update_xaxes(title="Session progress (%)", range=[0, 100])
    fig.update_yaxes(title="Observations")
    return _base_layout(fig, theme_name, height=380, title=title)


def time_buckets_chart(df: pd.DataFrame, theme_name: str = "dark", title: str = "Observations by Time") -> go.Figure:
    """Grouped bar chart keyed on wall-clock buckets."""
    if df is None or df.empty:
        return empty_figure("No timestamped observations yet.", theme_name, height=380)

    pivot = df.pivot_table(index="bucket", columns="class_name", values="observations", aggfunc="sum").fillna(0)
    fig = go.Figure()
    for class_name in pivot.columns:
        fig.add_trace(
            go.Bar(
                x=pivot.index,
                y=pivot[class_name],
                name=str(class_name),
                marker=dict(color=config.CLASS_COLORS.get(str(class_name), "#94A3B8")),
                hovertemplate="%{x}<br>%{y} observations<extra>" + str(class_name) + "</extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Time")
    fig.update_yaxes(title="Observations")
    return _base_layout(fig, theme_name, height=380, title=title)


def hour_heatmap(df: pd.DataFrame, theme_name: str = "dark", title: str = "Activity by Hour of Day") -> go.Figure:
    if df is None or df.empty:
        return empty_figure("No cross-session history available yet.", theme_name, height=340)

    matrix = df.pivot_table(index="class_name", columns="hour", values="observations", aggfunc="sum").fillna(0)
    matrix = matrix.reindex([c for c in config.CLASS_NAMES if c in matrix.index])
    fig = go.Figure(
        go.Heatmap(
            z=matrix.values,
            x=[f"{h}:00" for h in matrix.columns],
            y=list(matrix.index),
            colorscale=[[0, theme(theme_name)["plot"]], [1, theme(theme_name)["accent"]]],
            hovertemplate="%{y} at %{x}<br>%{z} observations<extra></extra>",
            showscale=True,
        )
    )
    return _base_layout(fig, theme_name, height=340, title=title)


# --------------------------------------------------------------------------- #
# Comparison charts
# --------------------------------------------------------------------------- #
def session_comparison_chart(df: pd.DataFrame, theme_name: str = "dark", title: str = "Session Comparison") -> go.Figure:
    if df is None or df.empty:
        return empty_figure("Select at least one session with data to compare.", theme_name, height=380)

    pivot = df.pivot_table(index="session_id", columns="class_name", values="observations", aggfunc="sum").fillna(0)
    fig = go.Figure()
    for class_name in pivot.columns:
        fig.add_trace(
            go.Bar(
                x=pivot.index,
                y=pivot[class_name],
                name=str(class_name),
                marker=dict(color=config.CLASS_COLORS.get(str(class_name), "#94A3B8")),
            )
        )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Session")
    fig.update_yaxes(title="Observations")
    return _base_layout(fig, theme_name, height=380, title=title)


def confidence_histogram(detections: pd.DataFrame, theme_name: str = "dark", title: str = "Confidence Score Distribution") -> go.Figure:
    if detections is None or detections.empty or "confidence" not in detections:
        return empty_figure("No confidence scores recorded yet.", theme_name, height=320)

    tokens = theme(theme_name)
    fig = go.Figure(
        go.Histogram(
            x=detections["confidence"],
            nbinsx=20,
            marker=dict(color=tokens["accent"], line=dict(width=0)),
            hovertemplate="Score %{x:.2f}<br>%{y} observations<extra></extra>",
        )
    )
    fig.update_xaxes(title="Model confidence score", range=[0, 1])
    fig.update_yaxes(title="Observations")
    return _base_layout(fig, theme_name, height=320, title=title)


def metric_bar_chart(metrics: dict[str, float], theme_name: str = "dark", title: str = "Validation Metrics") -> go.Figure:
    """Bar chart of real validation metrics read from a training run."""
    if not metrics:
        return empty_figure("No training metrics found on disk.", theme_name, height=320)

    names = list(metrics.keys())
    values = [float(metrics[n]) for n in names]
    tokens = theme(theme_name)
    fig = go.Figure(
        go.Bar(
            x=names,
            y=values,
            marker=dict(color=tokens["accent"], line=dict(width=0)),
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_yaxes(title="Score", range=[0, 1.05])
    return _base_layout(fig, theme_name, height=320, title=title)
