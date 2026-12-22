"""Corporate Plotly visualizations styled for the NEXORA enterprise theme.

Layout standards across all charts:
- Title sits cleanly in a dedicated top band (container y=0.95) with generous top margin.
- Legends are positioned BELOW the plot area (never colliding with titles or data).
- Donut charts display crisp percentage labels inside slices, show a centered total in the
  hole, expose full counts/labels on hover, and place wrapped legends safely underneath.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import ANOMALY_COLORS, COLORS, RISK_COLORS


def _apply_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 360,
    show_legend: bool = True,
    bottom_margin: int | None = None,
    top_margin: int | None = None,
) -> go.Figure:
    """Apply consistent NEXORA corporate layout with collision-free title & legend spacing."""
    t_margin = top_margin if top_margin is not None else (56 if title else 24)
    b_margin = bottom_margin if bottom_margin is not None else (72 if show_legend else 42)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=COLORS["primary"], family="Inter, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
            yanchor="top",
            yref="container",
            pad=dict(b=10),
        )
        if title
        else None,
        height=height,
        autosize=True,
        margin=dict(l=20, r=20, t=t_margin, b=b_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=COLORS["text"]),
            bgcolor="rgba(0,0,0,0)",
            entrywidthmode="fraction",
            itemsizing="constant",
            tracegroupgap=6,
        ),
        xaxis=dict(showgrid=False, linecolor=COLORS["border"], automargin=True),
        yaxis=dict(gridcolor="#E7EEF7", zerolinecolor=COLORS["border"], automargin=True),
    )
    return fig


def plot_atc_distribution(feeder_df: pd.DataFrame, height: int = 350) -> go.Figure:
    valid = feeder_df.dropna(subset=["atc_loss_pct"])
    fig = px.histogram(
        valid,
        x="atc_loss_pct",
        nbins=min(30, max(8, len(valid) // 3)),
        color_discrete_sequence=[COLORS["secondary"]],
        labels={"atc_loss_pct": "AT&C Loss (%)"},
    )
    fig.update_traces(marker_line_color="#FFFFFF", marker_line_width=0.8)
    avg_val = float(valid["atc_loss_pct"].mean()) if not valid.empty else 0.0
    if not valid.empty:
        fig.add_vline(
            x=avg_val,
            line_dash="dash",
            line_color=COLORS["danger"],
            annotation_text=f"Avg: {avg_val:.1f}%",
            annotation_position="top right",
            annotation_font=dict(size=11, color=COLORS["danger"]),
            annotation_yshift=4,
        )
    fig.update_yaxes(title_text="Feeders")
    return _apply_layout(
        fig,
        "Feeder-wise AT&C Loss Distribution",
        height=height,
        show_legend=False,
        top_margin=60,
        bottom_margin=48,
    )


def plot_input_vs_billed(feeder_df: pd.DataFrame, height: int = 350) -> go.Figure:
    valid = feeder_df.dropna(subset=["input_energy", "billed_energy"]).head(1500)
    has_atc = "atc_loss_pct" in valid.columns and valid["atc_loss_pct"].notna().any()
    fig = px.scatter(
        valid,
        x="input_energy",
        y="billed_energy",
        color="atc_loss_pct" if has_atc else None,
        color_continuous_scale=["#16A36A", "#F4A62A", "#DC4545"],
        hover_data=["feeder_id"],
        labels={"input_energy": "Input Energy", "billed_energy": "Billed Energy", "atc_loss_pct": "AT&C %"},
    )
    if not valid.empty:
        lim = float(max(valid["input_energy"].max(), valid["billed_energy"].max()))
        fig.add_trace(
            go.Scatter(
                x=[0, lim],
                y=[0, lim],
                mode="lines",
                line=dict(dash="dash", color=COLORS["muted"], width=1.4),
                name="Ideal 100% Billed",
            )
        )
    fig.update_layout(
        coloraxis_colorbar=dict(
            title="AT&C %",
            thickness=12,
            len=0.82,
            y=0.5,
            outlinewidth=0,
        )
    )
    return _apply_layout(
        fig,
        "Input Energy vs. Billed Energy",
        height=height,
        show_legend=True,
        top_margin=58,
        bottom_margin=72,
    )


def plot_efficiency_quadrant(feeder_df: pd.DataFrame, height: int = 360) -> go.Figure:
    valid = feeder_df.dropna(subset=["billing_efficiency_pct", "collection_efficiency_pct"]).head(1500)
    color_col = "risk_level" if "risk_level" in valid.columns else None
    fig = px.scatter(
        valid,
        x="billing_efficiency_pct",
        y="collection_efficiency_pct",
        color=color_col,
        color_discrete_map=RISK_COLORS if color_col else None,
        hover_data=["feeder_id", "atc_loss_pct"] if "atc_loss_pct" in valid.columns else ["feeder_id"],
        labels={"billing_efficiency_pct": "Billing Efficiency (%)", "collection_efficiency_pct": "Collection Efficiency (%)"},
    )
    fig.add_hline(y=85, line_dash="dot", line_color=COLORS["muted"], opacity=0.6)
    fig.add_vline(x=85, line_dash="dot", line_color=COLORS["muted"], opacity=0.6)
    return _apply_layout(
        fig,
        "Billing Efficiency vs. Collection Efficiency",
        height=height,
        show_legend=bool(color_col),
        top_margin=58,
        bottom_margin=76 if color_col else 48,
    )


def plot_donut_counts(
    counts: dict[str, int],
    color_map: dict[str, str],
    title: str,
    height: int = 360,
) -> go.Figure:
    """Clean, collision-free donut chart with inside % labels, centered total, and bottom legend."""
    labels = [str(k) for k, v in counts.items() if v > 0]
    values = [int(counts[k]) for k in counts if counts[k] > 0]
    total = sum(values)
    colors = [color_map.get(k, COLORS["secondary"]) for k in labels]

    # Show percentage text only when slice is large enough to stay crisp and readable
    text_labels = [
        f"{(v / total * 100):.0f}%" if (total > 0 and (v / total) >= 0.05) else ""
        for v in values
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.60,
                domain=dict(x=[0.04, 0.96], y=[0.06, 0.96]),
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                text=text_labels,
                textinfo="text",
                textposition="inside",
                insidetextorientation="horizontal",
                textfont=dict(size=12, color="#FFFFFF", family="Inter, sans-serif"),
                sort=False,
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )

    # Centered total indicator inside donut hole
    fig.add_annotation(
        text=f"<b style='font-size:20px;color:{COLORS['primary']}'>{total:,}</b><br><span style='font-size:11px;color:{COLORS['muted']}'>Total</span>",
        x=0.5,
        y=0.51,
        xref="paper",
        yref="paper",
        showarrow=False,
        align="center",
    )

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=COLORS["primary"], family="Inter, sans-serif"),
            x=0.5,
            xanchor="center",
            y=0.96,
            yanchor="top",
            yref="container",
        ),
        height=height,
        autosize=True,
        margin=dict(l=14, r=14, t=54, b=82),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=COLORS["text"]),
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
            itemwidth=30,
        ),
        uniformtext=dict(minsize=10, mode="hide"),
    )
    return fig


def plot_top_risk_feeders(risk_df: pd.DataFrame, top_n: int = 15, height: int = 400) -> go.Figure:
    top = risk_df.head(top_n).sort_values("risk_score", ascending=True)
    fig = px.bar(
        top,
        x="risk_score",
        y="feeder_id",
        orientation="h",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        text="risk_score",
        labels={"risk_score": "Risk Score (0–100)", "feeder_id": "Feeder ID", "risk_level": "Risk Tier"},
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 114])
    return _apply_layout(
        fig,
        f"Top {len(top)} Feeders by Explainable Risk Score",
        height=height,
        show_legend=True,
        top_margin=58,
        bottom_margin=72,
    )


def plot_anomaly_scatter(
    enriched_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    height: int = 380,
) -> go.Figure:
    merged = pd.DataFrame(
        {
            "feeder_id": anomaly_df["feeder_id"].values,
            "x": pd.to_numeric(enriched_df[x_col], errors="coerce").values,
            "y": pd.to_numeric(enriched_df[y_col], errors="coerce").values,
            "anomaly_status": anomaly_df["anomaly_status"].values,
            "anomaly_score": anomaly_df["anomaly_score"].values,
        }
    ).dropna(subset=["x", "y"]).head(2500)
    fig = px.scatter(
        merged,
        x="x",
        y="y",
        color="anomaly_status",
        color_discrete_map=ANOMALY_COLORS,
        size=np.clip(merged["anomaly_score"] / 15.0, 4, 14),
        hover_data=["feeder_id", "anomaly_score"],
        labels={
            "x": x_col.replace("nx_", "").replace("_", " ").title(),
            "y": y_col.replace("nx_", "").replace("_", " ").title(),
            "anomaly_status": "Status",
        },
    )
    return _apply_layout(
        fig,
        "Normal vs. Suspicious Pattern Distribution",
        height=height,
        show_legend=True,
        top_margin=58,
        bottom_margin=76,
    )


def plot_monthly_trends(trends_df: pd.DataFrame, height: int = 360) -> go.Figure:
    fig = go.Figure()
    if "atc_loss_pct" in trends_df.columns and trends_df["atc_loss_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=trends_df["period"],
                y=trends_df["atc_loss_pct"],
                mode="lines+markers",
                name="AT&C Loss (%)",
                line=dict(color=COLORS["danger"], width=2.5),
            )
        )
    if "billing_efficiency_pct" in trends_df.columns and trends_df["billing_efficiency_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=trends_df["period"],
                y=trends_df["billing_efficiency_pct"],
                mode="lines+markers",
                name="Billing Eff. (%)",
                line=dict(color=COLORS["accent"], width=2),
            )
        )
    if "collection_efficiency_pct" in trends_df.columns and trends_df["collection_efficiency_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=trends_df["period"],
                y=trends_df["collection_efficiency_pct"],
                mode="lines+markers",
                name="Collection Eff. (%)",
                line=dict(color=COLORS["success"], width=2),
            )
        )
    fig.update_yaxes(title_text="Percentage (%)")
    return _apply_layout(
        fig,
        "Historical AT&C Loss & Efficiency Trends",
        height=height,
        show_legend=True,
        top_margin=58,
        bottom_margin=76,
    )


def plot_feature_importance(fi_df: pd.DataFrame, title: str = "Top Contributing Features", height: int = 360) -> go.Figure:
    if fi_df.empty:
        return go.Figure()
    show = fi_df.copy().sort_values("importance", ascending=True)
    show["label"] = show["feature"].str.replace("nx_", "", regex=False).str.replace("_", " ").str.title()
    fig = px.bar(
        show,
        x="importance",
        y="label",
        orientation="h",
        color_discrete_sequence=[COLORS["accent"]],
        labels={"importance": "Importance Weight", "label": "Feature"},
    )
    return _apply_layout(fig, title, height=height, show_legend=False, top_margin=56, bottom_margin=46)


def plot_confusion_matrix(cm: list[list[int]], classes: list[str], height: int = 340) -> go.Figure:
    arr = np.asarray(cm)
    fig = px.imshow(
        arr,
        x=[f"Pred: {c}" for c in classes],
        y=[f"Actual: {c}" for c in classes],
        text_auto=True,
        color_continuous_scale=[[0, "#EBF1F8"], [1, COLORS["primary"]]],
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_layout(fig, "Confusion Matrix", height=height, show_legend=False, top_margin=56, bottom_margin=48)


def plot_roc_curve(fpr: list[float], tpr: list[float], auc_val: float, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Model (AUC = {auc_val:.3f})",
            line=dict(color=COLORS["accent"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(0,184,217,0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(color=COLORS["muted"], dash="dash", width=1.2),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return _apply_layout(fig, "ROC Curve", height=height, show_legend=True, top_margin=56, bottom_margin=72)


def plot_baseline_comparison(comp_df: pd.DataFrame, height: int = 360) -> go.Figure:
    if comp_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=comp_df["inspection_budget"],
            y=comp_df["ai_capture_rate_pct"],
            name="NEXORA AI Prioritization",
            marker_color=COLORS["primary"],
            text=comp_df["ai_capture_rate_pct"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            x=comp_df["inspection_budget"],
            y=comp_df["baseline_capture_rate_pct"],
            name=comp_df["baseline_name"].iloc[0],
            marker_color="#94A8C4",
            text=comp_df["baseline_capture_rate_pct"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Irregularity Capture Rate (%)", range=[0, 120])
    return _apply_layout(
        fig,
        "AI Prioritization vs. Manual Baseline (Recall@K)",
        height=height,
        show_legend=True,
        top_margin=58,
        bottom_margin=78,
    )


def plot_risk_breakdown_bar(components: dict[str, float], height: int = 260) -> go.Figure:
    df_c = pd.DataFrame([{"Indicator": k, "Normalized Score": v} for k, v in components.items()])
    fig = px.bar(
        df_c,
        x="Normalized Score",
        y="Indicator",
        orientation="h",
        color="Normalized Score",
        color_continuous_scale=["#16A36A", "#F4A62A", "#DC4545"],
        range_color=[0, 100],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(range=[0, 105])
    return _apply_layout(
        fig,
        "Indicator Score Breakdown (0–100)",
        height=height,
        show_legend=False,
        top_margin=52,
        bottom_margin=40,
    )
