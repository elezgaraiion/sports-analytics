"""
feature_engineering.py
-----------------------
Creates all derived features used by the ML models:
  - Per-90 minute normalised stats
  - Composite performance indices (attacking, defensive, creativity)
  - Age curve features
  - Value ratio (target enrichment)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

# ─── Raw stat columns used in per-90 normalisation ───────────────────────────
PER90_COLS = [
    "goals", "assists", "xg", "xag", "npxg",
    "shot_creating_actions", "goal_creating_actions",
    "tackles", "interceptions", "blocks", "clearances",
    "key_passes", "passes_penalty_area",
    "progressive_passes", "progressive_carries", "touches_att_third",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master function: applies all feature engineering steps in order.
    Returns an enriched DataFrame ready for modelling.
    """
    df = df.copy()
    df = _per_90_stats(df)
    df = _composite_indices(df)
    df = _age_features(df)
    df = _overperformance_ratio(df)
    df = _log_target(df)
    logger.info(f"Feature engineering complete. Total columns: {len(df.columns)}")
    return df


# ─── Per-90 normalisation ─────────────────────────────────────────────────────

def _per_90_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise counting stats to per-90-minute equivalents."""
    mins = df["minutes_90"].replace(0, np.nan)
    for col in PER90_COLS:
        if col in df.columns:
            df[f"{col}_p90"] = (df[col] / mins).round(4)
    df[PER90_COLS] = df[[c for c in PER90_COLS if c in df.columns]].fillna(0)
    p90_cols = [f"{c}_p90" for c in PER90_COLS if c in df.columns]
    df[p90_cols] = df[p90_cols].fillna(0)
    return df


# ─── Composite performance indices ──────────────────────────────────────────

def _composite_indices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build four composite indices that summarise player quality.
    All built from per-90 features so minutes-played doesn't inflate scores.
    """
    # 1. Attacking index  — goals + assists + xG contribution
    df["attacking_index"] = (
        df.get("goals_p90", 0) * 3.0
        + df.get("assists_p90", 0) * 2.0
        + df.get("xg_p90", 0) * 1.5
        + df.get("xag_p90", 0) * 1.2
        + df.get("npxg_p90", 0) * 1.0
    ).round(4)

    # 2. Creativity index — chance creation & ball progression
    df["creativity_index"] = (
        df.get("shot_creating_actions_p90", 0) * 1.0
        + df.get("key_passes_p90", 0) * 1.5
        + df.get("passes_penalty_area_p90", 0) * 2.0
        + df.get("progressive_passes_p90", 0) * 0.5
        + df.get("progressive_carries_p90", 0) * 0.4
    ).round(4)

    # 3. Defensive index — duels won, disruption
    df["defensive_index"] = (
        df.get("tackles_p90", 0) * 1.0
        + df.get("interceptions_p90", 0) * 1.2
        + df.get("blocks_p90", 0) * 0.8
        + df.get("clearances_p90", 0) * 0.4
    ).round(4)

    # 4. Overall performance score (weighted by position relevance)
    pos = df.get("position_group", pd.Series(["unknown"] * len(df)))
    weights = {
        "forward":    {"att": 0.55, "cre": 0.30, "def": 0.15},
        "midfielder": {"att": 0.30, "cre": 0.45, "def": 0.25},
        "defender":   {"att": 0.15, "cre": 0.20, "def": 0.65},
        "goalkeeper": {"att": 0.05, "cre": 0.10, "def": 0.85},
        "unknown":    {"att": 0.33, "cre": 0.34, "def": 0.33},
    }
    w_att = pos.map(lambda p: weights.get(p, weights["unknown"])["att"])
    w_cre = pos.map(lambda p: weights.get(p, weights["unknown"])["cre"])
    w_def = pos.map(lambda p: weights.get(p, weights["unknown"])["def"])

    df["overall_score"] = (
        df["attacking_index"] * w_att
        + df["creativity_index"] * w_cre
        + df["defensive_index"] * w_def
    ).round(4)

    return df


# ─── Age features ─────────────────────────────────────────────────────────────

def _age_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode age non-linearly: the market rewards potential AND prime years.
    """
    age = df["age"]
    # Prime age window: 24-28
    df["age_prime_distance"] = np.abs(age - 26)

    # Residual years of prime career
    df["peak_years_remaining"] = np.clip(30 - age, 0, 10)

    # Age-value curve (empirical football market shape)
    df["age_curve"] = np.where(
        age < 21, 0.60,
        np.where(age < 24, 0.85,
        np.where(age < 28, 1.00,
        np.where(age < 31, 0.85,
        np.where(age < 34, 0.65,
                 0.45)))))
    return df


# ─── Over/under-performance ratio ─────────────────────────────────────────────

def _overperformance_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Goals vs xG ratio: identifies clinical finishers and lucky strikers.
    Useful signal for value modelling.
    """
    xg = df.get("xg", pd.Series(np.zeros(len(df))))
    goals = df.get("goals", pd.Series(np.zeros(len(df))))
    # Avoid divide-by-zero; cap extreme ratios
    df["goals_vs_xg"] = np.where(xg > 0.5, (goals / xg).clip(0, 3), 1.0).round(3)
    return df


# ─── Log-transform the target ─────────────────────────────────────────────────

def _log_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Market values are right-skewed. Log-transform improves model fit
    and makes RMSE interpretable as percentage error.
    """
    if "market_value" in df.columns:
        df["log_market_value"] = np.log1p(df["market_value"]).round(6)
    return df


# ─── Feature selection helpers ────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame, include_raw: bool = False) -> list[str]:
    """
    Return the final list of feature columns to pass to the model.
    By default uses only engineered + composite features.
    """
    base = [
        "age", "age_curve", "age_prime_distance", "peak_years_remaining",
        "minutes_90",
        "attacking_index", "creativity_index", "defensive_index", "overall_score",
        "goals_vs_xg",
    ]
    p90_cols = [c for c in df.columns if c.endswith("_p90")]

    all_features = base + p90_cols
    if include_raw:
        raw = [c for c in PER90_COLS if c in df.columns]
        all_features = list(dict.fromkeys(all_features + raw))  # deduplicate

    return [c for c in all_features if c in df.columns]


def get_feature_matrix(
    df: pd.DataFrame, scale: bool = False
) -> tuple[pd.DataFrame, StandardScaler | None]:
    """
    Return (X, scaler). If scale=True, StandardScaler is fitted and returned.
    """
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()

    scaler = None
    if scale:
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=df.index)

    return X, scaler


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from src.data_loader import generate_synthetic_data, load_data

    df_raw = generate_synthetic_data()
    df = engineer_features(df_raw)
    print(df[["player", "position", "attacking_index", "creativity_index",
              "defensive_index", "overall_score", "market_value"]].head(10))
    print(f"\nNew columns: {[c for c in df.columns if c not in df_raw.columns]}")
