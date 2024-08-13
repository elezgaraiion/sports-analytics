"""
visualization.py
----------------
All plotting functions used in notebooks and the Streamlit app.
Every function returns a matplotlib Figure so it can be embedded anywhere.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

# ─── Style defaults ───────────────────────────────────────────────────────────
COLORS = {
    "undervalued":          "#2ecc71",
    "slightly undervalued": "#82e0aa",
    "fair":                 "#95a5a6",
    "slightly overvalued":  "#f0b27a",
    "overvalued":           "#e74c3c",
    "primary":              "#2c3e50",
    "accent":               "#3498db",
    "highlight":            "#e74c3c",
    "bg":                   "#f8f9fa",
}

LABEL_COLORS = {k: v for k, v in COLORS.items()
                if k in ("undervalued", "slightly undervalued", "fair",
                         "slightly overvalued", "overvalued")}


def _style_ax(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(COLORS["bg"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=9)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color=COLORS["primary"])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color="#555555")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color="#555555")


# ─── 1. Value gap scatter ─────────────────────────────────────────────────────

def plot_value_gap(df: pd.DataFrame, highlight_n: int = 10) -> plt.Figure:
    """
    Scatter plot: actual vs predicted market value.
    Points are coloured by value_label; top undervalued players are annotated.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("white")

    label_order = ["overvalued", "slightly overvalued", "fair",
                   "slightly undervalued", "undervalued"]

    for label in label_order:
        mask = df["value_label"] == label
        ax.scatter(
            df.loc[mask, "market_value"] / 1e6,
            df.loc[mask, "predicted_value"] / 1e6,
            c=LABEL_COLORS[label],
            alpha=0.7,
            s=55,
            label=label.capitalize(),
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    # Perfect prediction line
    lim = max(df["market_value"].max(), df["predicted_value"].max()) / 1e6
    ax.plot([0, lim], [0, lim], "--", color="#aaaaaa", lw=1.2, label="Perfect prediction", zorder=2)

    # Annotate top undervalued players
    top = df.nlargest(highlight_n, "value_gap")
    for _, row in top.iterrows():
        ax.annotate(
            row.get("player", ""),
            xy=(row["market_value"] / 1e6, row["predicted_value"] / 1e6),
            xytext=(8, 4),
            textcoords="offset points",
            fontsize=7,
            color=COLORS["undervalued"],
            arrowprops=dict(arrowstyle="-", color=COLORS["undervalued"], lw=0.6),
        )

    _style_ax(ax,
              title="Actual vs Predicted Market Value",
              xlabel="Actual Market Value (€M)",
              ylabel="Predicted Fair Value (€M)")

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"€{x:.0f}M"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"€{x:.0f}M"))
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    fig.tight_layout()
    return fig


# ─── 2. Radar chart ───────────────────────────────────────────────────────────

def plot_radar(
    df: pd.DataFrame,
    players: list[str],
    metrics: list[str] | None = None,
) -> plt.Figure:
    """
    Radar / spider chart comparing up to 4 players across key metrics.
    Values are percentile-normalised within the dataset.
    """
    if metrics is None:
        metrics = [
            "goals_p90", "assists_p90", "xg_p90",
            "key_passes_p90", "progressive_passes_p90",
            "tackles_p90", "interceptions_p90",
        ]
    metrics = [m for m in metrics if m in df.columns]
    n = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    fig.patch.set_facecolor("white")

    # Percentile normalise
    pct = df[metrics].rank(pct=True)

    palette = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]

    for i, player_name in enumerate(players[:4]):
        rows = df[df["player"] == player_name]
        if rows.empty:
            continue
        idx = rows.index[0]
        values = pct.loc[idx, metrics].tolist()
        values += values[:1]

        color = palette[i % len(palette)]
        ax.plot(angles, values, color=color, linewidth=2, label=player_name)
        ax.fill(angles, values, color=color, alpha=0.15)

    # Axis labels
    label_names = [m.replace("_p90", "").replace("_", " ").title() for m in metrics]
    ax.set_thetagrids(np.degrees(angles[:-1]), label_names, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(["25th", "50th", "75th"], fontsize=7, color="#888888")
    ax.yaxis.grid(color="#dddddd", linestyle="--", linewidth=0.6)
    ax.xaxis.grid(color="#dddddd", linestyle="--", linewidth=0.4)
    ax.set_title("Player Comparison (percentile ranks)", fontsize=12,
                 fontweight="bold", pad=20, color=COLORS["primary"])
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=9)

    fig.tight_layout()
    return fig


# ─── 3. Top undervalued bar chart ────────────────────────────────────────────

def plot_top_undervalued(df_scored: pd.DataFrame, n: int = 15,
                          position: str | None = None) -> plt.Figure:
    """Horizontal bar chart of top-N undervalued players by value gap %."""
    data = df_scored[df_scored["value_gap"] > 0].copy()
    if position:
        data = data[data["position_group"] == position]
    data = data.nlargest(n, "value_gap")
    data["gap_pct"] = (data["value_gap"] * 100).round(1)

    fig, ax = plt.subplots(figsize=(10, max(5, n * 0.45)))
    fig.patch.set_facecolor("white")

    colors = [
        COLORS["undervalued"] if v > 0.5 else COLORS["slightly undervalued"]
        for v in data["value_gap"]
    ]
    bars = ax.barh(
        data["player"], data["gap_pct"],
        color=colors, edgecolor="white", linewidth=0.5, height=0.7,
    )

    # Value annotations
    for bar, (_, row) in zip(bars, data.iterrows()):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"+{row['gap_pct']:.0f}%  €{row['market_value']/1e6:.1f}M → €{row['predicted_value']/1e6:.1f}M",
            va="center", ha="left", fontsize=8, color="#444444",
        )

    _style_ax(ax,
              title=f"Top {n} Most Undervalued Players" + (f" — {position.title()}" if position else ""),
              xlabel="Value Gap (%)")
    ax.set_xlim(0, data["gap_pct"].max() * 1.55)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ─── 4. Feature importance ───────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    """Horizontal bar chart of feature importances."""
    data = fi_df.head(top_n).iloc[::-1]  # reverse for bottom-up display

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("white")

    ax.barh(data["feature"], data["importance"],
            color=COLORS["accent"], edgecolor="white", linewidth=0.4, height=0.65)
    _style_ax(ax, title="Feature Importances (best model)", xlabel="Importance")
    ax.set_xlim(0, data["importance"].max() * 1.15)
    fig.tight_layout()
    return fig


# ─── 5. Distribution plots ───────────────────────────────────────────────────

def plot_value_distribution(df: pd.DataFrame) -> plt.Figure:
    """Side-by-side: raw market value distribution + log-transformed."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("white")

    axes[0].hist(df["market_value"] / 1e6, bins=40, color=COLORS["accent"],
                 edgecolor="white", linewidth=0.4)
    _style_ax(axes[0], title="Market Value Distribution (raw)", xlabel="€M")

    import numpy as np
    axes[1].hist(np.log1p(df["market_value"]), bins=40, color=COLORS["primary"],
                 edgecolor="white", linewidth=0.4)
    _style_ax(axes[1], title="Market Value Distribution (log)", xlabel="log(1 + €)")

    fig.tight_layout()
    return fig


def plot_stats_by_position(df: pd.DataFrame, metric: str = "goals_p90") -> plt.Figure:
    """Box plot of a stat broken down by position group."""
    positions = ["forward", "midfielder", "defender", "goalkeeper"]
    positions = [p for p in positions if p in df.get("position_group", pd.Series()).unique()]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("white")

    data_by_pos = [
        df.loc[df["position_group"] == p, metric].dropna().values
        for p in positions
    ]
    bp = ax.boxplot(data_by_pos, labels=[p.title() for p in positions],
                    patch_artist=True, widths=0.5,
                    medianprops=dict(color=COLORS["highlight"], linewidth=2))

    palette = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    _style_ax(ax, title=f"{metric.replace('_', ' ').title()} by Position",
              ylabel=metric.replace("_", " ").title())
    fig.tight_layout()
    return fig


# ─── 6. Correlation heatmap ──────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap of correlations between engineered features and market value."""
    import seaborn as sns

    cols = [
        "attacking_index", "creativity_index", "defensive_index",
        "overall_score", "age", "minutes_90", "goals_vs_xg",
        "peak_years_remaining", "market_value",
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("white")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=13,
                 fontweight="bold", pad=12, color=COLORS["primary"])
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from src.data_loader import generate_synthetic_data
    from src.feature_engineering import engineer_features
    from src.models import train_pipeline

    df = engineer_features(generate_synthetic_data())
    pipeline, df_scored = train_pipeline(df)

    fig = plot_value_gap(df_scored)
    fig.savefig("../images/value_gap.png", dpi=150, bbox_inches="tight")
    print("Saved value_gap.png")

    fig2 = plot_top_undervalued(df_scored, n=15)
    fig2.savefig("../images/top_undervalued.png", dpi=150, bbox_inches="tight")
    print("Saved top_undervalued.png")
