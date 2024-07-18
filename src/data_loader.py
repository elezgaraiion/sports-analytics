"""
data_loader.py
--------------
Handles loading, cleaning and merging of player statistics datasets.
Supports: local CSV, FBref-style exports, and synthetic data generation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─── Column name normalisation map ───────────────────────────────────────────
RENAME_MAP = {
    "Player": "player",
    "Squad": "team",
    "Comp": "league",
    "Age": "age",
    "Pos": "position",
    "90s": "minutes_90",
    "Gls": "goals",
    "Ast": "assists",
    "xG": "xg",
    "xAG": "xag",
    "npxG": "npxg",
    "SCA": "shot_creating_actions",
    "GCA": "goal_creating_actions",
    "Tkl": "tackles",
    "Int": "interceptions",
    "Blocks": "blocks",
    "Clr": "clearances",
    "KP": "key_passes",
    "PPA": "passes_penalty_area",
    "Prog": "progressive_passes",
    "PrgC": "progressive_carries",
    "Att 3rd": "touches_att_third",
    "market_value_eur": "market_value",
}

POSITION_GROUPS = {
    "GK": "goalkeeper",
    "DF": "defender",
    "MF": "midfielder",
    "FW": "forward",
    "MF,DF": "midfielder",
    "DF,MF": "defender",
    "MF,FW": "midfielder",
    "FW,MF": "forward",
}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV, clean column names and apply base filters."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows from {path.name}")

    df = _rename_columns(df)
    df = _clean_types(df)
    df = _filter_min_minutes(df, min_90s=5)
    df = _add_position_group(df)

    logger.info(f"After cleaning: {len(df):,} players remain")
    return df


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names to snake_case."""
    df = df.rename(columns=RENAME_MAP)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns and handle missing values."""
    numeric_cols = [
        "age", "minutes_90", "goals", "assists", "xg", "xag", "npxg",
        "shot_creating_actions", "goal_creating_actions", "tackles",
        "interceptions", "blocks", "clearances", "key_passes",
        "passes_penalty_area", "progressive_passes", "progressive_carries",
        "touches_att_third", "market_value",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no market value (target variable)
    if "market_value" in df.columns:
        before = len(df)
        df = df[df["market_value"] > 0].dropna(subset=["market_value"])
        logger.info(f"Dropped {before - len(df)} rows with missing or zero market value")

    # Fill remaining stat NaN with 0 (player didn't attempt that action)
    stat_cols = [c for c in numeric_cols if c != "market_value"]
    df[stat_cols] = df[[c for c in stat_cols if c in df.columns]].fillna(0)

    return df


def _filter_min_minutes(df: pd.DataFrame, min_90s: float = 5) -> pd.DataFrame:
    """Remove players with very few minutes (unreliable stats)."""
    if "minutes_90" in df.columns:
        return df[df["minutes_90"] >= min_90s].copy()
    return df


def _add_position_group(df: pd.DataFrame) -> pd.DataFrame:
    """Map detailed positions to four broad groups."""
    if "position" in df.columns:
        df["position_group"] = df["position"].map(POSITION_GROUPS).fillna("unknown")
    return df


def generate_synthetic_data(n_players: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic dataset for development & testing.
    Market value correlates with performance (with noise) so the ML task
    is non-trivial but solvable.
    """
    rng = np.random.default_rng(seed)

    positions = rng.choice(["FW", "MF", "DF", "GK"], n_players, p=[0.25, 0.35, 0.3, 0.1])
    ages = rng.integers(17, 38, n_players)
    minutes_90 = rng.uniform(5, 38, n_players)
    leagues = rng.choice(
        ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"],
        n_players,
    )

    # Performance stats vary by position
    is_fw = positions == "FW"
    is_mf = positions == "MF"
    is_df = positions == "DF"
    is_gk = positions == "GK"

    goals = np.where(is_fw, rng.poisson(8, n_players),
            np.where(is_mf, rng.poisson(4, n_players),
            np.where(is_df, rng.poisson(1, n_players),
                     rng.poisson(0, n_players))))

    assists = np.where(is_fw, rng.poisson(5, n_players),
              np.where(is_mf, rng.poisson(7, n_players),
              np.where(is_df, rng.poisson(2, n_players),
                       rng.poisson(0, n_players))))

    xg = goals * rng.uniform(0.8, 1.2, n_players) + rng.normal(0, 0.5, n_players)
    xg = np.clip(xg, 0, None)
    xag = assists * rng.uniform(0.8, 1.2, n_players) + rng.normal(0, 0.5, n_players)
    xag = np.clip(xag, 0, None)

    progressive_passes = np.where(is_mf, rng.poisson(80, n_players),
                         np.where(is_df, rng.poisson(50, n_players),
                                  rng.poisson(30, n_players)))

    tackles = np.where(is_df, rng.poisson(60, n_players),
              np.where(is_mf, rng.poisson(40, n_players),
                       rng.poisson(20, n_players)))

    interceptions = np.where(is_df, rng.poisson(40, n_players),
                    np.where(is_mf, rng.poisson(25, n_players),
                             rng.poisson(15, n_players)))

    key_passes = np.where(is_mf, rng.poisson(50, n_players),
                 np.where(is_fw, rng.poisson(30, n_players),
                          rng.poisson(20, n_players)))

    shot_creating_actions = (goals + assists) * rng.uniform(3, 6, n_players)

    # Market value: performance signal + age penalty + noise
    age_curve = np.where(ages < 23, 0.7,
                np.where(ages < 28, 1.0,
                np.where(ages < 32, 0.85,
                         0.6)))

    performance_score = (
        goals * 2.5 + assists * 1.8 + xg * 1.5 + xag * 1.2
        + progressive_passes * 0.03 + key_passes * 0.04
        + tackles * 0.02 + interceptions * 0.02
    )

    league_multiplier = {
        "Premier League": 1.4,
        "La Liga": 1.2,
        "Bundesliga": 1.1,
        "Serie A": 1.0,
        "Ligue 1": 0.9,
    }
    league_mult = np.array([league_multiplier[lg] for lg in leagues])

    base_value = performance_score * age_curve * league_mult
    noise = rng.lognormal(0, 0.4, n_players)
    market_value = np.clip(base_value * noise * 1_000_000, 200_000, 150_000_000)

    # Generate player names
    first_names = ["Luca", "Marco", "James", "Carlos", "Ahmed", "Luis", "Kai",
                   "Antoine", "Erling", "Bukayo", "Jude", "Pedri", "Vinícius",
                   "Gavi", "Rodri", "Phil", "Marcus", "Rasmus", "Victor", "Harry"]
    last_names = ["Silva", "Costa", "Smith", "Müller", "Diallo", "García", "Jones",
                  "Martinez", "Berg", "Hernández", "Wilson", "López", "Fernández",
                  "Saka", "Bellingham", "Foden", "Rashford", "Haaland", "Osimhen"]
    player_names = [
        f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(n_players)
    ]

    df = pd.DataFrame({
        "player": player_names,
        "age": ages,
        "position": positions,
        "league": leagues,
        "minutes_90": minutes_90.round(1),
        "goals": goals,
        "assists": assists,
        "xg": xg.round(2),
        "xag": xag.round(2),
        "npxg": np.clip(xg - rng.uniform(0, 2, n_players), 0, None).round(2),
        "shot_creating_actions": shot_creating_actions.astype(int),
        "goal_creating_actions": (shot_creating_actions / 5).astype(int),
        "tackles": tackles,
        "interceptions": interceptions,
        "blocks": (tackles * 0.3).astype(int),
        "clearances": np.where(is_df, rng.poisson(70, n_players), rng.poisson(10, n_players)),
        "key_passes": key_passes,
        "passes_penalty_area": (key_passes * 0.6).astype(int),
        "progressive_passes": progressive_passes,
        "progressive_carries": np.where(is_fw, rng.poisson(80, n_players), rng.poisson(40, n_players)),
        "touches_att_third": np.where(is_fw, rng.poisson(200, n_players), rng.poisson(80, n_players)),
        "market_value": market_value.round(-4),
    })

    # Save for reuse
    out = Path(__file__).parent.parent / "data" / "players_stats.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    logger.info(f"Synthetic dataset saved to {out}")

    return df


if __name__ == "__main__":
    df = generate_synthetic_data()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Market value range: €{df.market_value.min():,.0f} – €{df.market_value.max():,.0f}")
