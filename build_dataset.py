import pandas as pd
import numpy as np
import subprocess
from pathlib import Path
import zipfile

BASE_DIR = Path("football_data")
BASE_DIR.mkdir(exist_ok=True)

# ==========================================
# DOWNLOAD DATASETS
# ==========================================

DATASETS = [
    "hubertsidorowicz/football-players-stats-2024-2025",
    "davidcariboo/player-scores"
]

from kaggle.api.kaggle_api_extended import KaggleApi

try:
    api = KaggleApi()
    api.authenticate()
except OSError as e:
    print("\n[ERROR] No se encontró kaggle.json.")
    print("Asegúrate de colocarlo en: C:\\Users\\TU_USUARIO\\.kaggle\\kaggle.json")
    exit(1)

for dataset in DATASETS:
    print(f"Downloading {dataset}...")
    api.dataset_download_files(dataset, path=str(BASE_DIR), force=True)

# ==========================================
# UNZIP FILES
# ==========================================

for zip_path in BASE_DIR.glob("*.zip"):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(BASE_DIR)

print("Datasets extracted")

# ==========================================
# FIND CSV FILES
# ==========================================

csv_files = list(BASE_DIR.rglob("*.csv"))

for f in csv_files:
    print(f)

# ==========================================
# LOAD MAIN STATS FILE
# ==========================================

stats_file = None

for f in csv_files:
    name = f.name.lower()

    if "players_data" in name and "light" not in name:
        stats_file = f
        break

if stats_file is None:
    for f in csv_files:
        name = f.name.lower()
        if "player" in name or "stats" in name:
            if "clean" not in name: # Avoid players_clean.csv which is missing stats
                stats_file = f
                break

if stats_file is None:
    raise Exception("Could not find stats CSV")

print(f"Using stats file: {stats_file}")

stats = pd.read_csv(stats_file)

print(stats.columns.tolist())

# ==========================================
# COLUMN MAPPING
# ==========================================

COLUMN_CANDIDATES = {
    "player": ["player", "Player", "name"],
    "age": ["age", "Age"],
    "position": ["position", "Pos", "player_positions"],
    "league": ["league", "Comp", "competition_name"],
    "minutes_90": ["90s", "minutes_90", "Minutes90"],
    "goals": ["goals", "Gls"],
    "assists": ["assists", "Ast"],
    "xg": ["xg", "xG"],
    "xag": ["xag", "xAG"],
    "npxg": ["npxg", "npxG"],
    "shot_creating_actions": ["sca", "SCA"],
    "goal_creating_actions": ["gca", "GCA"],
    "tackles": ["tackles", "Tkl"],
    "interceptions": ["interceptions", "Int"],
    "blocks": ["blocks", "Blocks"],
    "clearances": ["clearances", "Clr"],
    "key_passes": ["key_passes", "KP"],
    "passes_penalty_area": ["ppa", "PPA"],
    "progressive_passes": ["prgp", "PrgP"],
    "progressive_carries": ["prgc", "PrgC"],
    "touches_att_third": ["att_3rd", "Touches_Att_3rd", "Att 3rd_stats_possession"],
    "market_value": ["market_value", "value_eur"]
}

mapped = {}

for target, candidates in COLUMN_CANDIDATES.items():
    for c in candidates:
        if c in stats.columns:
            mapped[target] = c
            break

print("Mapped columns:")
print(mapped)

# ==========================================
# BUILD FINAL DATAFRAME
# ==========================================

final = pd.DataFrame()

for target_col in COLUMN_CANDIDATES.keys():
    source_col = mapped.get(target_col)

    if source_col:
        final[target_col] = stats[source_col]
    else:
        final[target_col] = np.nan

# ==========================================
# CLEAN DATA
# ==========================================

final = final.dropna(subset=["player"])
final = final.drop_duplicates(subset=["player"])

# numeric cleanup
numeric_cols = [
    "age","minutes_90","goals","assists","xg","xag",
    "npxg","shot_creating_actions","goal_creating_actions",
    "tackles","interceptions","blocks","clearances",
    "key_passes","passes_penalty_area","progressive_passes",
    "progressive_carries","touches_att_third","market_value"
]

for col in numeric_cols:
    final[col] = pd.to_numeric(final[col], errors="coerce")

final = final.fillna(0)

# ==========================================
# POSITION CLEANUP
# ==========================================

final["position"] = final["position"].astype(str)

final["position"] = (
    final["position"]
    .str.extract(r'(GK|DF|MF|FW)', expand=False)
    .fillna("MF")
)

# ==========================================
# MERGE MARKET VALUES
# ==========================================

try:
    mv_df = pd.read_csv(BASE_DIR / "players.csv", encoding='utf-8')
    
    # Normalize names for better matching across datasets
    import re
    
    def normalize_name(name):
        if pd.isna(name): return ""
        # Remove accents and special chars
        name = str(name).encode('ascii', 'ignore').decode('ascii').lower()
        # Remove spaces and punctuation
        return re.sub(r'[^a-z0-9]', '', name)
        
    mv_df['player_norm'] = mv_df['name'].apply(normalize_name)
    final['player_norm'] = final['player'].apply(normalize_name)
    
    # Remove duplicates in market value dataset to avoid multiplying rows
    mv_df = mv_df.drop_duplicates('player_norm')
    
    # Merge into final
    final = final.merge(mv_df[['player_norm', 'market_value_in_eur']], on='player_norm', how='left')
    
    # Overwrite market_value with merged data
    final['market_value'] = final['market_value_in_eur'].fillna(0)
    final = final.drop(columns=['player_norm', 'market_value_in_eur'])
    
except Exception as e:
    print(f"Could not merge market values: {e}")

# ==========================================
# FILTER ONLY REAL PLAYERS
# ==========================================

final = final[
    (final["minutes_90"] > 3)
]

# (Removed 500 players limit to keep all data)

# ==========================================
# EXPORT
# ==========================================

OUTPUT = "football_players_real_all.csv"

final.to_csv(OUTPUT, index=False)

print(final.head())
print(f"Saved to {OUTPUT}")
print(f"Rows: {len(final)}")
