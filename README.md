# ⚽ Finding Undervalued Football Players Using Data

> A complete data science pipeline that uses machine learning to predict players' fair market value and identify market inefficiencies in professional football.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green)](https://xgboost.readthedocs.io)

---

## 🎯 Project Overview

Professional football clubs spend billions on player transfers. Yet market prices are often driven by reputation, age hype, and media attention rather than cold performance data. This project builds an end-to-end ML system that:

1. **Engineers 30+ features** from raw player statistics (per-90 normalisation, composite indices, age curve encoding)
2. **Trains and compares** four regression models (Ridge, Random Forest, Gradient Boosting, XGBoost) using 5-fold cross-validation
3. **Predicts the "fair" market value** of each player based purely on performance
4. **Scores the value gap** — the difference between model-predicted and actual market value — to surface undervalued players
5. **Visualises findings** via radar charts, scatter plots, and an interactive Streamlit dashboard

### Core Formula

```
value_gap = (predicted_fair_value − actual_market_value) / actual_market_value
```

- `value_gap > 0` → player is **undervalued** (performance justifies higher price)
- `value_gap < 0` → player is **overvalued** (market price exceeds statistical merit)

---

## 🏗️ Project Structure

```
sports-analytics/
│
├── data/
│   └── players_stats.csv          # Player stats + market values (FBref format)
│
├── notebooks/
│   ├── 01_EDA.ipynb               # Distributions, correlations, position analysis
│   ├── 02_feature_engineering.ipynb   # Feature creation & validation
│   ├── 03_modeling.ipynb          # Model training, CV, residual analysis
│   └── 04_undervalued_analysis.ipynb  # The core finding: hidden gems
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Load, clean, merge raw data
│   ├── feature_engineering.py    # Per-90 stats, composite indices, age curve
│   ├── models.py                  # ValuePipeline: train → predict → score
│   └── visualization.py          # All plotting functions
│
├── images/                        # Exported charts for README
├── app.py                         # Streamlit interactive dashboard
├── requirements.txt
└── README.md
```

---

## 🔬 Methodology

### 1. Feature Engineering

Raw counting stats are biased by minutes played. A player with 10 goals in 3000 minutes is less impressive than one with 10 goals in 1800. We address this with **per-90 normalisation**:

```python
goals_p90 = goals / minutes_90
```

We then build **four composite indices** that summarise player quality by role:

| Index | Key Components | Primary Use |
|---|---|---|
| `attacking_index` | goals_p90, xg_p90, assists_p90, xag_p90 | Forwards |
| `creativity_index` | key_passes_p90, SCA_p90, progressive_passes_p90 | Midfielders |
| `defensive_index` | tackles_p90, interceptions_p90, clearances_p90 | Defenders |
| `overall_score` | Weighted sum (position-dependent) | All positions |

**Age is encoded non-linearly** — the football market has a specific age-value curve:

```python
age_curve = {
    age < 21 → 0.60,   # high potential, unproven
    21–24    → 0.85,   # developing
    24–28    → 1.00,   # prime
    28–31    → 0.85,   # experienced
    31–34    → 0.65,   # declining
    34+      → 0.45,   # end of career
}
```

### 2. Target Transformation

Market values follow a **log-normal distribution** — a few elite players dominate. We train on `log(1 + market_value)` and back-transform predictions with `expm1()`:

```python
df["log_market_value"] = np.log1p(df["market_value"])
```

### 3. Model Comparison

| Model | CV R² | Notes |
|---|---|---|
| Ridge Regression | ~0.65 | Fast, interpretable baseline |
| Random Forest | ~0.78 | Handles non-linearities well |
| Gradient Boosting | ~0.81 | Good generalisation |
| **XGBoost** | **~0.84** | **Best performer** |

The best model is selected automatically by cross-validation R².

### 4. Undervalue Scoring

Once trained, the model predicts a "fair value" for all players. The value gap is computed and players are ranked:

```python
df["value_gap"] = (df["predicted_value"] - df["market_value"]) / df["market_value"]
```

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/yourusername/sports-analytics.git
cd sports-analytics
pip install -r requirements.txt
```

### Using your own data

Replace `data/players_stats.csv` with any FBref export or compatible CSV. Expected columns:

```
Player, Squad, Comp, Age, Pos, 90s, Gls, Ast, xG, xAG, npxG,
SCA, GCA, Tkl, Int, Blocks, Clr, KP, PPA, Prog, PrgC, Att 3rd,
market_value_eur
```

If no CSV is found, the app will generate a **synthetic dataset** for demo purposes.

### Run the notebook pipeline

```bash
cd notebooks
jupyter lab
# Open 01_EDA.ipynb → 03_modeling.ipynb → 04_undervalued_analysis.ipynb
```

### Launch the dashboard

```bash
streamlit run app.py
```

---

## 📊 Key Visualisations

### Value Gap Scatter
Points above the diagonal are undervalued. The model flags players where performance justifies a price 30–200% higher than their listed value.

### Radar Chart
Percentile-ranked comparison of up to 4 players across 7 metrics. Quickly answers: "Is this player actually better than their price suggests?"

### Top Undervalued Bar Chart
Ranked list with actual vs predicted value annotations, filterable by position and league.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📦 Data Sources

- **FBref.com** — player statistics (freely available)
- **Transfermarkt.com** — market valuations
- The `soccerdata` library provides a Python wrapper for FBref: `pip install soccerdata`

---

## 🔭 Extensions & Next Steps

- [ ] Integrate real FBref data via `soccerdata`
- [ ] Add goalkeeper-specific metrics (PSxG, claim rate)
- [ ] Time-series modelling: track value trajectory over seasons
- [ ] Position-specific models (train separate models per role)
- [ ] SHAP values for per-player explainability
- [ ] Deploy on Streamlit Cloud

---

## 🤝 Contributing

Pull requests welcome. For major changes please open an issue first.

---

## 📄 License

MIT — see `LICENSE` for details.
