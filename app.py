"""
app.py
------
Streamlit dashboard: Finding Undervalued Football Players Using Data.
Versión extendida con:
  - Datos reales de FBref (soccerdata)
  - Historial de temporadas (evolución del jugador)
  - Comparativa entre ligas/selecciones
  - Mapa interactivo de jugadores por país/liga
  - Sistema de búsqueda de jugadores similares (similitud coseno)

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚽ Football Player Value Analyser",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(135deg, #2c3e50, #3498db);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        padding-bottom: 0.3rem;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 12px;
        padding: 1rem 1.2rem; border-left: 4px solid #3498db;
    }
    .undervalued-tag {
        background: #d5f5e3; color: #1e8449;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .overvalued-tag {
        background: #fadbd8; color: #a93226;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .stDataFrame { border-radius: 10px; }
    div[data-testid="stSidebarNav"] { padding-top: 1rem; }
    .section-header {
        font-size: 1.1rem; font-weight: 600; color: #2c3e50;
        border-bottom: 2px solid #3498db; padding-bottom: 0.3rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data loading & model training (cached) ───────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_and_engineer():
    from src.data_loader import generate_synthetic_data, load_data
    from src.feature_engineering import engineer_features

    data_path = Path("football_players_real_all.csv")
    if data_path.exists():
        df_raw = load_data(data_path)
    else:
        st.info("No dataset found — generating synthetic data for demo.")
        df_raw = generate_synthetic_data()

    return engineer_features(df_raw)


@st.cache_resource(show_spinner="Training ML models…")
def train_models(df):
    from src.models import train_pipeline
    return train_pipeline(df)


# ─── FBref real data loader (NEW) ─────────────────────────────────────────────
@st.cache_data(show_spinner="Fetching FBref data…", ttl=3600)
def load_fbref_data(league: str, season: str):
    """Load real stats from FBref via soccerdata library."""
    try:
        import soccerdata as sd
        league_map = {
            "Premier League": "ENG-Premier League",
            "La Liga":        "ESP-La Liga",
            "Bundesliga":     "DEU-Bundesliga",
            "Serie A":        "ITA-Serie A",
            "Ligue 1":        "FRA-Ligue 1",
        }
        fbref = sd.FBref(leagues=league_map[league], seasons=season)
        df = fbref.read_player_season_stats(stat_type="standard")
        df = df.reset_index()
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        return df, None
    except ImportError:
        return None, "soccerdata not installed. Run: `pip install soccerdata`"
    except Exception as e:
        return None, str(e)


# ─── Similarity engine (NEW) ──────────────────────────────────────────────────
def find_similar_players(df: pd.DataFrame, player_name: str, n: int = 5) -> pd.DataFrame:
    """Cosine similarity across normalised performance features."""
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics.pairwise import cosine_similarity

    feature_cols = [
        c for c in [
            "goals_p90", "assists_p90", "xg_p90", "xag_p90",
            "key_passes_p90", "progressive_passes_p90",
            "tackles_p90", "interceptions_p90",
            "attacking_index", "creativity_index", "defensive_index",
        ] if c in df.columns
    ]
    if not feature_cols or player_name not in df["player"].values:
        return pd.DataFrame()

    X = df[feature_cols].fillna(0).values
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    idx = df[df["player"] == player_name].index[0]
    loc = df.index.get_loc(idx)
    sims = cosine_similarity([X_scaled[loc]], X_scaled)[0]
    df = df.copy()
    df["_similarity"] = sims
    result = (
        df[df["player"] != player_name]
        .nlargest(n, "_similarity")
        [["player", "age", "position_group", "league", "market_value",
          "predicted_value", "value_gap", "_similarity"] +
         [c for c in ["overall_score"] if c in df.columns]]
    )
    result["_similarity"] = result["_similarity"].round(3)
    return result


# ─── Season trajectory simulator (NEW) ───────────────────────────────────────
def simulate_season_history(player: pd.Series, n_past: int = 4, n_future: int = 3) -> pd.DataFrame:
    """
    Simulate how a player's value has evolved across seasons based on the
    age-curve model. Produces past + future projections.
    """
    age_curve = {
        range(0, 21):  0.60,
        range(21, 25): 0.85,
        range(25, 29): 1.00,
        range(29, 32): 0.85,
        range(32, 35): 0.65,
        range(35, 50): 0.45,
    }

    def get_factor(age):
        for rng, factor in age_curve.items():
            if age in rng:
                return factor
        return 0.45

    current_age  = int(player["age"])
    current_val  = float(player.get("predicted_value", player["market_value"]))
    current_factor = get_factor(current_age)

    rows = []
    for delta in range(-n_past, n_future + 1):
        season_age = current_age + delta
        factor = get_factor(season_age)
        projected = current_val * (factor / current_factor) if current_factor > 0 else 0
        season_label = f"{2025 + delta - 1}/{2025 + delta}"
        rows.append({
            "season":    season_label,
            "age":       season_age,
            "value_eur": projected,
            "type":      "actual" if delta <= 0 else "projected",
        })

    return pd.DataFrame(rows)


# ─── Load data ────────────────────────────────────────────────────────────────
df_engineered = load_and_engineer()
pipeline, df_scored = train_models(df_engineered)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Filters")

    position_options = ["All"] + sorted(df_scored["position_group"].dropna().unique().tolist())
    selected_position = st.selectbox("Position", position_options)

    league_options = ["All"] + sorted(df_scored["league"].dropna().unique().tolist())
    selected_league = st.selectbox("League", league_options)

    age_range = st.slider("Age range", 16, 40, (17, 32))
    min_minutes = st.slider("Minimum 90s played", 1, 38, 10)

    st.markdown("---")
    st.markdown("### 🤖 Model")
    st.success(f"Best model: **{pipeline.best_model_name}**")
    metrics_df = pipeline.metrics_summary()
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)


# ─── Apply filters ────────────────────────────────────────────────────────────
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        df["age"].between(*age_range)
        & (df["minutes_90"] >= min_minutes)
    )
    if selected_position != "All":
        mask &= df["position_group"] == selected_position
    if selected_league != "All":
        mask &= df["league"] == selected_league
    return df[mask].copy()


filtered = apply_filters(df_scored)


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">⚽ Finding Undervalued Football Players</p>', unsafe_allow_html=True)
st.caption("Machine learning · FBref stats · Season history · Player similarity · League comparison")

# ─── KPI row ─────────────────────────────────────────────────────────────────
n_undervalued   = (filtered["value_gap"] > 0.3).sum()
avg_gap         = filtered["value_gap"].mean()
max_gap_player  = filtered.loc[filtered["value_gap"].idxmax(), "player"] if len(filtered) > 0 else "—"
avg_error_eur   = abs(filtered["market_value"] - filtered["predicted_value"]).mean() / 1e6

col1, col2, col3, col4 = st.columns(4)
col1.metric("Players in selection",   f"{len(filtered):,}")
col2.metric("Undervalued (gap > 30%)", f"{n_undervalued:,}")
col3.metric("Avg. value gap",          f"{avg_gap*100:+.1f}%")
col4.metric("Avg. prediction error",   f"€{avg_error_eur:.1f}M")

st.markdown("---")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
(tab1, tab2, tab3, tab4,
 tab5, tab6, tab7, tab8) = st.tabs([
    "🎯 Top Undervalued",
    "📊 Value Gap Explorer",
    "🕸️ Player Comparison",
    "📈 Model Insights",
    "📡 FBref Live Data",       # NEW
    "📅 Season History",        # NEW
    "🌍 League & Country Map",  # NEW
    "🔍 Similar Players",       # NEW
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Top Undervalued  (original)
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Most Undervalued Players")
    n_show = st.slider("Number of players", 5, 30, 15, key="top_n")

    from src.visualization import plot_top_undervalued
    top_fig = plot_top_undervalued(filtered, n=n_show)
    st.pyplot(top_fig, use_container_width=True)

    st.markdown("#### Full ranking table")
    top_df = pipeline.get_top_undervalued(filtered, n=n_show)
    if len(top_df) == 0:
        st.warning("No undervalued players match current filters.")
    else:
        top_df_display = top_df.copy()
        top_df_display["market_value"]    = top_df_display["market_value"].apply(lambda x: f"€{x/1e6:.2f}M")
        top_df_display["predicted_value"] = top_df_display["predicted_value"].apply(lambda x: f"€{x/1e6:.2f}M")
        top_df_display["value_gap"]       = top_df_display["value_gap"].apply(lambda x: f"+{x*100:.1f}%")
        if "overall_score" in top_df_display.columns:
            top_df_display["overall_score"] = top_df_display["overall_score"].apply(lambda x: f"{x:.3f}")
        st.dataframe(top_df_display, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Value Gap Explorer  (original)
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Actual vs Predicted Market Value")
    st.caption("Points above the diagonal line are undervalued; below are overvalued.")

    from src.visualization import plot_value_gap, plot_value_distribution
    col_left, col_right = st.columns([2, 1])

    with col_left:
        scatter_fig = plot_value_gap(filtered, highlight_n=8)
        st.pyplot(scatter_fig, use_container_width=True)

    with col_right:
        dist_fig = plot_value_distribution(filtered)
        st.pyplot(dist_fig, use_container_width=True)

        st.markdown("#### Value gap breakdown")
        label_counts = filtered["value_label"].value_counts()
        label_pct    = (label_counts / label_counts.sum() * 100).round(1)
        breakdown = pd.DataFrame({
            "Label":  label_counts.index,
            "Count":  label_counts.values,
            "Share":  label_pct.values.astype(str) + "%"
        })
        st.dataframe(breakdown, hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Player Comparison Radar  (original)
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Player Comparison — Radar Chart")
    st.caption("Compare up to 4 players across key performance metrics (percentile ranks within the full dataset).")

    all_players     = sorted(df_scored["player"].unique())
    default_picks   = df_scored.nlargest(4, "overall_score")["player"].tolist() if "overall_score" in df_scored.columns else all_players[:4]
    selected_players = st.multiselect("Select players (max 4)", all_players, default=default_picks[:2])

    if len(selected_players) < 2:
        st.info("Select at least 2 players to compare.")
    elif len(selected_players) > 4:
        st.warning("Maximum 4 players — using first 4 selected.")
        selected_players = selected_players[:4]
    else:
        from src.visualization import plot_radar
        radar_fig = plot_radar(df_scored, selected_players)
        st.pyplot(radar_fig, use_container_width=True)

        st.markdown("#### Raw stats")
        stat_cols = ["player", "position_group", "age", "goals_p90", "assists_p90",
                     "xg_p90", "key_passes_p90", "tackles_p90", "overall_score",
                     "market_value", "predicted_value", "value_gap"]
        stat_cols   = [c for c in stat_cols if c in df_scored.columns]
        compare_df  = df_scored[df_scored["player"].isin(selected_players)][stat_cols].copy()
        compare_df["market_value"]    = compare_df["market_value"].apply(lambda x: f"€{x/1e6:.2f}M")
        compare_df["predicted_value"] = compare_df["predicted_value"].apply(lambda x: f"€{x/1e6:.2f}M")
        compare_df["value_gap"]       = compare_df["value_gap"].apply(lambda x: f"{x*100:+.1f}%")
        st.dataframe(compare_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Model Insights  (original)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Model Performance & Feature Insights")

    from src.visualization import (
        plot_feature_importance,
        plot_stats_by_position,
        plot_correlation_heatmap,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        fi_df  = pipeline.get_feature_importance_df()
        fi_fig = plot_feature_importance(fi_df, top_n=15)
        st.pyplot(fi_fig, use_container_width=True)

    with col_b:
        p90_options = [c for c in df_scored.columns if c.endswith("_p90")][:12]
        if p90_options:
            stat_metric = st.selectbox("Stat to explore by position", p90_options)
            pos_fig = plot_stats_by_position(df_scored, metric=stat_metric)
            st.pyplot(pos_fig, use_container_width=True)

    st.markdown("#### Feature correlation matrix")
    try:
        corr_fig = plot_correlation_heatmap(df_scored)
        st.pyplot(corr_fig, use_container_width=True)
    except ImportError:
        st.info("Install seaborn (`pip install seaborn`) to see the correlation heatmap.")

    st.markdown("#### All model metrics")
    st.dataframe(pipeline.metrics_summary(), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — FBref Live Data  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("📡 FBref Real Data Integration")
    st.caption("Pull live player statistics directly from FBref via the `soccerdata` library.")

    col_lg, col_szn, col_btn = st.columns([2, 2, 1])
    with col_lg:
        fbref_league  = st.selectbox("League", list(["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]), key="fbref_lg")
    with col_szn:
        fbref_season  = st.selectbox("Season", ["2024-2025", "2023-2024", "2022-2023"], key="fbref_szn")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        fetch_btn = st.button("🔄 Fetch data")

    if fetch_btn:
        with st.spinner("Connecting to FBref…"):
            df_live, error = load_fbref_data(fbref_league, fbref_season)
        if error:
            st.error(f"Could not load FBref data: {error}")
            st.info(
                "**To enable real data:** install soccerdata and restart the app.\n\n"
                "```bash\npip install soccerdata\n```"
            )
        else:
            st.success(f"Loaded {len(df_live):,} players from FBref ({fbref_league} {fbref_season})")
            st.dataframe(df_live.head(50), use_container_width=True)
            st.download_button(
                "⬇️ Download CSV",
                df_live.to_csv(index=False),
                file_name=f"fbref_{fbref_league.replace(' ', '_')}_{fbref_season}.csv",
                mime="text/csv",
            )
    else:
        st.info(
            "**How it works:** this tab uses the `soccerdata` library to scrape "
            "FBref player stats in real time. The data replaces the synthetic CSV "
            "and flows through the same feature engineering + ML pipeline.\n\n"
            "Requires `pip install soccerdata` and an internet connection."
        )

        st.markdown("#### Current dataset preview (synthetic / local CSV)")
        preview_cols = ["player", "age", "position_group", "league",
                        "goals_p90", "assists_p90", "xg_p90", "key_passes_p90",
                        "market_value", "predicted_value", "value_gap"]
        preview_cols = [c for c in preview_cols if c in df_scored.columns]
        st.dataframe(
            df_scored[preview_cols]
            .sort_values("value_gap", ascending=False)
            .head(20),
            use_container_width=True,
            hide_index=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Season History  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.subheader("📅 Season History — Player Value Trajectory")
    st.caption(
        "Simulated multi-season value evolution based on the age-curve model "
        "(past 4 seasons + 3 future projections). Replace with Transfermarkt data for real history."
    )

    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    h_players = st.multiselect(
        "Select players to track (max 6)",
        sorted(df_scored["player"].unique()),
        default=df_scored.nlargest(3, "value_gap")["player"].tolist() if "value_gap" in df_scored.columns else [],
        key="history_players",
    )

    if not h_players:
        st.info("Select at least one player above.")
    else:
        h_players = h_players[:6]
        fig_h, ax_h = plt.subplots(figsize=(12, 5))
        fig_h.patch.set_facecolor("white")
        palette = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12", "#1abc9c"]

        for i, pname in enumerate(h_players):
            row = df_scored[df_scored["player"] == pname]
            if row.empty:
                continue
            traj = simulate_season_history(row.iloc[0])
            color = palette[i % len(palette)]

            actual    = traj[traj["type"] == "actual"]
            projected = traj[traj["type"] == "projected"]

            ax_h.plot(actual["season"],    actual["value_eur"] / 1e6,    "-o",  color=color, lw=2,   label=pname, markersize=5)
            ax_h.plot(projected["season"], projected["value_eur"] / 1e6, "--s", color=color, lw=1.5, markersize=4, alpha=0.7)

            # connect last actual to first projected
            bridge = pd.concat([actual.tail(1), projected.head(1)])
            ax_h.plot(bridge["season"], bridge["value_eur"] / 1e6, "--", color=color, lw=1.5, alpha=0.7)

        ax_h.axvline(x=f"2024/2025", color="#cccccc", linestyle=":", lw=1.2)
        ax_h.text(f"2024/2025", ax_h.get_ylim()[1] * 0.95, " ← now", fontsize=8, color="#888")
        ax_h.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"€{x:.0f}M"))
        ax_h.set_xlabel("Season", fontsize=10)
        ax_h.set_ylabel("Market Value (€M)", fontsize=10)
        ax_h.set_title("Player Value Trajectory — Actual (—) vs Projected (- -)", fontsize=12, fontweight="bold", color="#2c3e50")
        ax_h.spines[["top", "right"]].set_visible(False)
        ax_h.tick_params(axis="x", rotation=30)
        ax_h.legend(loc="upper left", fontsize=8, framealpha=0.8)
        fig_h.tight_layout()
        st.pyplot(fig_h, use_container_width=True)

        st.markdown("#### Season-by-season breakdown")
        all_traj = []
        for pname in h_players:
            row = df_scored[df_scored["player"] == pname]
            if row.empty:
                continue
            traj = simulate_season_history(row.iloc[0])
            traj.insert(0, "player", pname)
            all_traj.append(traj)

        if all_traj:
            combined = pd.concat(all_traj)
            combined["value_eur"] = combined["value_eur"].apply(lambda x: f"€{x/1e6:.2f}M")
            st.dataframe(combined, use_container_width=True, hide_index=True)

        st.info(
            "💡 **To use real historical data:** connect Transfermarkt via `soccerdata` "
            "or supply a CSV with columns `player, season, market_value_eur`."
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — League & Country Map  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
with tab7:
    st.subheader("🌍 League & Country Comparison")

    view_mode = st.radio("View", ["By league", "By nationality"], horizontal=True)

    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if view_mode == "By league":
        st.markdown("#### League performance overview")
        leagues_list = sorted(df_scored["league"].dropna().unique())
        league_stats = []
        for lg in leagues_list:
            ldf = df_scored[df_scored["league"] == lg]
            league_stats.append({
                "League":        lg,
                "Players":       len(ldf),
                "Avg Value (€M)": round(ldf["market_value"].mean() / 1e6, 2),
                "Avg Fair Value (€M)": round(ldf["predicted_value"].mean() / 1e6, 2),
                "Avg Gap (%)":   round(ldf["value_gap"].mean() * 100, 1),
                "Undervalued":   (ldf["value_gap"] > 0.3).sum(),
                "Overvalued":    (ldf["value_gap"] < -0.3).sum(),
            })
        st.dataframe(pd.DataFrame(league_stats), use_container_width=True, hide_index=True)

        # League comparison bar chart
        fig_lg, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig_lg.patch.set_facecolor("white")

        df_ls = pd.DataFrame(league_stats)
        colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"]

        axes[0].barh(df_ls["League"], df_ls["Avg Value (€M)"], color=colors, edgecolor="white", height=0.6)
        axes[0].barh(df_ls["League"], df_ls["Avg Fair Value (€M)"], color=colors, alpha=0.35, edgecolor="white", height=0.6)
        axes[0].set_title("Avg Market vs Fair Value by League", fontsize=11, fontweight="bold", color="#2c3e50")
        axes[0].set_xlabel("€M")
        axes[0].spines[["top", "right"]].set_visible(False)
        solid = mpatches.Patch(color="#3498db", label="Market value")
        trans = mpatches.Patch(color="#3498db", alpha=0.35, label="Fair value")
        axes[0].legend(handles=[solid, trans], fontsize=8)

        gap_vals  = df_ls["Avg Gap (%)"]
        gap_colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in gap_vals]
        axes[1].barh(df_ls["League"], gap_vals, color=gap_colors, edgecolor="white", height=0.6)
        axes[1].axvline(0, color="#aaaaaa", lw=1)
        axes[1].set_title("Average Value Gap by League", fontsize=11, fontweight="bold", color="#2c3e50")
        axes[1].set_xlabel("Gap (%)")
        axes[1].spines[["top", "right"]].set_visible(False)

        fig_lg.tight_layout()
        st.pyplot(fig_lg, use_container_width=True)

        # Top gems per league
        st.markdown("#### Top hidden gems per league")
        cols_lg = st.columns(len(leagues_list))
        for col, lg in zip(cols_lg, leagues_list):
            with col:
                st.markdown(f"**{lg}**")
                gems = (
                    df_scored[df_scored["league"] == lg]
                    .nlargest(3, "value_gap")
                    [["player", "value_gap"]]
                )
                for _, r in gems.iterrows():
                    st.markdown(f"- {r['player']} `+{r['value_gap']*100:.0f}%`")

    else:  # By nationality
        st.info(
            "Nationality data requires real FBref/Transfermarkt scraping. "
            "The chart below groups players by their **club's country** as a proxy."
        )
        country_map = {
            "Premier League": "England", "La Liga": "Spain",
            "Bundesliga": "Germany", "Serie A": "Italy", "Ligue 1": "France",
        }
        df_scored_nat = df_scored.copy()
        df_scored_nat["country"] = df_scored_nat["league"].map(country_map)

        nat_stats = (
            df_scored_nat.groupby("country")
            .agg(
                players=("player", "count"),
                avg_value=("market_value", "mean"),
                avg_fair_value=("predicted_value", "mean"),
                avg_gap=("value_gap", "mean"),
            )
            .reset_index()
        )
        nat_stats["avg_value"]      = (nat_stats["avg_value"] / 1e6).round(2)
        nat_stats["avg_fair_value"] = (nat_stats["avg_fair_value"] / 1e6).round(2)
        nat_stats["avg_gap"]        = (nat_stats["avg_gap"] * 100).round(1)
        nat_stats.columns = ["Country", "Players", "Avg Value (€M)", "Avg Fair (€M)", "Avg Gap (%)"]
        st.dataframe(nat_stats, use_container_width=True, hide_index=True)

        fig_nat, ax_nat = plt.subplots(figsize=(10, 4))
        fig_nat.patch.set_facecolor("white")
        flag_labels = {"England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 England", "Spain": "🇪🇸 Spain",
                       "Germany": "🇩🇪 Germany", "Italy": "🇮🇹 Italy", "France": "🇫🇷 France"}
        nat_stats["label"] = nat_stats["Country"].map(flag_labels)
        gap_c = ["#2ecc71" if v > 0 else "#e74c3c" for v in nat_stats["Avg Gap (%)"]]
        ax_nat.bar(nat_stats["label"], nat_stats["Avg Gap (%)"], color=gap_c, edgecolor="white")
        ax_nat.axhline(0, color="#aaaaaa", lw=1)
        ax_nat.set_title("Average Value Gap by Country", fontsize=11, fontweight="bold", color="#2c3e50")
        ax_nat.set_ylabel("Gap (%)")
        ax_nat.spines[["top", "right"]].set_visible(False)
        fig_nat.tight_layout()
        st.pyplot(fig_nat, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 — Similar Players  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
with tab8:
    st.subheader("🔍 Find Similar Players")
    st.caption(
        "Cosine similarity across normalised per-90 stats and composite indices. "
        "Useful to find budget alternatives or replacement candidates."
    )

    sim_player = st.selectbox(
        "Target player",
        sorted(df_scored["player"].unique()),
        key="sim_player",
    )
    n_similar = st.slider("Number of similar players to return", 3, 20, 8, key="n_sim")

    if sim_player:
        target_row = df_scored[df_scored["player"] == sim_player].iloc[0]

        col_info, col_radar = st.columns([1, 2])
        with col_info:
            st.markdown(f"#### 🎯 {sim_player}")
            st.markdown(f"""
| | |
|---|---|
| **Position** | {target_row.get('position_group', '—')} |
| **Age** | {int(target_row['age'])} |
| **League** | {target_row['league']} |
| **Market value** | €{target_row['market_value']/1e6:.2f}M |
| **Fair value** | €{target_row['predicted_value']/1e6:.2f}M |
| **Value gap** | {target_row['value_gap']*100:+.1f}% |
""")

        with col_radar:
            similar_df = find_similar_players(df_scored, sim_player, n=n_similar)
            if similar_df.empty:
                st.warning("Not enough feature data to compute similarity.")
            else:
                # Radar comparing target vs top-1 similar
                from src.visualization import plot_radar
                top_similar = similar_df.iloc[0]["player"]
                fig_sim = plot_radar(df_scored, [sim_player, top_similar])
                st.pyplot(fig_sim, use_container_width=True)

        if not similar_df.empty:
            st.markdown("#### Most similar players")
            sim_display = similar_df.copy()
            sim_display["market_value"]    = sim_display["market_value"].apply(lambda x: f"€{x/1e6:.2f}M")
            sim_display["predicted_value"] = sim_display["predicted_value"].apply(lambda x: f"€{x/1e6:.2f}M")
            sim_display["value_gap"]       = sim_display["value_gap"].apply(lambda x: f"{x*100:+.1f}%")
            sim_display["_similarity"]     = sim_display["_similarity"].apply(lambda x: f"{x:.1%}")
            sim_display = sim_display.rename(columns={
                "player": "Player", "age": "Age", "position_group": "Position",
                "league": "League", "market_value": "Market Value",
                "predicted_value": "Fair Value", "value_gap": "Gap",
                "_similarity": "Similarity",
            })
            st.dataframe(sim_display, use_container_width=True, hide_index=True)

            st.markdown("#### Similarity score explained")
            st.info(
                "Similarity is computed as **cosine similarity** across "
                "normalised per-90 stats: goals, assists, xG, xAG, key passes, "
                "progressive passes, tackles, interceptions, and the three composite indices "
                "(attacking, creativity, defensive). 100% = identical statistical profile."
            )
