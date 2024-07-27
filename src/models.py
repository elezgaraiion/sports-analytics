"""
models.py
---------
Trains and evaluates three regression models to predict player market value.
Exposes a unified ModelPipeline class that:
  1. Trains all models + selects best via cross-validation
  2. Predicts "fair market value" for each player
  3. Computes value gap → undervalued / overvalued classification
  4. Persists / loads trained artifacts
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from dataclasses import dataclass, field

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import logging
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ─── Model definitions ────────────────────────────────────────────────────────

def _build_candidate_models() -> dict:
    candidates = {
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
    }
    if HAS_XGB:
        candidates["xgboost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
        )
    return candidates


# ─── Evaluation metrics ───────────────────────────────────────────────────────

@dataclass
class ModelMetrics:
    name: str
    cv_r2_mean: float
    cv_r2_std: float
    test_r2: float
    test_mae_eur: float   # in Euros (back-transformed from log)
    test_rmse_eur: float
    feature_importances: dict = field(default_factory=dict)

    def __repr__(self):
        return (
            f"[{self.name}] CV R²={self.cv_r2_mean:.3f}±{self.cv_r2_std:.3f} | "
            f"Test R²={self.test_r2:.3f} | MAE=€{self.test_mae_eur/1e6:.2f}M"
        )


# ─── Main pipeline ────────────────────────────────────────────────────────────

class ValuePipeline:
    """
    End-to-end pipeline: feature selection → CV → best model selection
    → undervalue scoring.
    """

    def __init__(self, cv_folds: int = 5):
        self.cv_folds = cv_folds
        self.best_model = None
        self.best_model_name = None
        self.all_metrics: list[ModelMetrics] = []
        self.feature_cols: list[str] = []
        self._is_fitted = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame | None = None,
        y_test: pd.Series | None = None,
    ) -> "ValuePipeline":
        """Train all candidates and select the best by CV R²."""
        self.feature_cols = list(X_train.columns)
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        candidates = _build_candidate_models()

        best_score = -np.inf
        logger.info(f"Training {len(candidates)} models with {self.cv_folds}-fold CV…")

        for name, model in candidates.items():
            scores = cross_val_score(
                model, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1
            )
            model.fit(X_train, y_train)

            metrics = self._evaluate(
                name, model, X_test, y_test, y_train,
                scores.mean(), scores.std()
            )
            self.all_metrics.append(metrics)
            logger.info(str(metrics))

            if scores.mean() > best_score:
                best_score = scores.mean()
                self.best_model = model
                self.best_model_name = name

        logger.info(f"\n✓ Best model: {self.best_model_name} (CV R²={best_score:.3f})")
        self._is_fitted = True
        return self

    def _evaluate(
        self,
        name: str,
        model,
        X_test: pd.DataFrame | None,
        y_test: pd.Series | None,
        y_train: pd.Series,
        cv_mean: float,
        cv_std: float,
    ) -> ModelMetrics:
        if X_test is not None and y_test is not None:
            y_pred_log = model.predict(X_test)
        else:
            y_pred_log = model.predict(
                pd.DataFrame(np.zeros((1, len(self.feature_cols))), columns=self.feature_cols)
            )
            y_test = y_train[:1]
            y_pred_log = model.predict(X_test if X_test is not None else pd.DataFrame(np.zeros((1, len(self.feature_cols))), columns=self.feature_cols))

        if X_test is not None and y_test is not None:
            y_pred = np.expm1(y_pred_log)
            y_true = np.expm1(y_test)
            test_r2 = r2_score(y_test, y_pred_log)
            test_mae = mean_absolute_error(y_true, y_pred)
            test_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        else:
            test_r2, test_mae, test_rmse = cv_mean, 0.0, 0.0

        # Feature importances
        importances = {}
        if hasattr(model, "feature_importances_"):
            importances = dict(zip(self.feature_cols, model.feature_importances_))
        elif hasattr(model, "coef_"):
            importances = dict(zip(self.feature_cols, np.abs(model.coef_)))

        return ModelMetrics(
            name=name,
            cv_r2_mean=cv_mean,
            cv_r2_std=cv_std,
            test_r2=test_r2,
            test_mae_eur=test_mae,
            test_rmse_eur=test_rmse,
            feature_importances=importances,
        )

    # ── Prediction & undervalue scoring ───────────────────────────────────────

    def predict_fair_value(self, X: pd.DataFrame) -> np.ndarray:
        """Predict fair market value (in EUR, back-transformed from log)."""
        self._check_fitted()
        log_pred = self.best_model.predict(X[self.feature_cols])
        return np.expm1(log_pred)

    def score_players(self, df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
        """
        Attach model predictions and undervalue metrics to the player DataFrame.

        Value gap = (fair_value - actual_value) / actual_value
          > 0  → undervalued (fair > actual)
          < 0  → overvalued  (actual > fair)
        """
        self._check_fitted()
        df = df.copy()
        df["predicted_value"] = self.predict_fair_value(X)
        df["value_gap"] = (
            (df["predicted_value"] - df["market_value"]) / df["market_value"]
        ).round(4)
        df["value_gap_eur"] = (df["predicted_value"] - df["market_value"]).round(-3)

        df["value_label"] = pd.cut(
            df["value_gap"],
            bins=[-np.inf, -0.20, -0.05, 0.05, 0.20, np.inf],
            labels=["overvalued", "slightly overvalued", "fair", "slightly undervalued", "undervalued"],
        )
        return df

    def get_top_undervalued(
        self,
        df_scored: pd.DataFrame,
        n: int = 20,
        position_filter: str | None = None,
    ) -> pd.DataFrame:
        """Return top-N undervalued players, optionally filtered by position."""
        mask = df_scored["value_gap"] > 0
        if position_filter:
            mask &= df_scored["position_group"] == position_filter
        desired_cols = ["player", "age", "position_group", "league", "team",
                        "market_value", "predicted_value", "value_gap", "overall_score"]
        available_cols = [c for c in desired_cols if c in df_scored.columns]
        return (
            df_scored[mask]
            .sort_values("value_gap", ascending=False)
            .head(n)
            [available_cols]
        )

    def get_feature_importance_df(self) -> pd.DataFrame:
        """Return feature importances as a tidy DataFrame."""
        self._check_fitted()
        best_metrics = next(
            m for m in self.all_metrics if m.name == self.best_model_name
        )
        fi = pd.DataFrame(
            list(best_metrics.feature_importances.items()),
            columns=["feature", "importance"]
        ).sort_values("importance", ascending=False).reset_index(drop=True)
        return fi

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or MODELS_DIR / f"{self.best_model_name}_pipeline.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Pipeline saved to {path}")
        return path

    @staticmethod
    def load(path: str | Path) -> "ValuePipeline":
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        logger.info(f"Pipeline loaded from {path}")
        return pipeline

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Pipeline has not been fitted yet. Call .fit() first.")

    # ── Metrics summary ───────────────────────────────────────────────────────

    def metrics_summary(self) -> pd.DataFrame:
        """Pretty DataFrame of all model metrics for comparison."""
        return pd.DataFrame([
            {
                "model": m.name,
                "cv_r2": f"{m.cv_r2_mean:.3f} ± {m.cv_r2_std:.3f}",
                "test_r2": f"{m.test_r2:.3f}",
                "mae_eur": f"€{m.test_mae_eur/1e6:.2f}M",
                "rmse_eur": f"€{m.test_rmse_eur/1e6:.2f}M",
            }
            for m in self.all_metrics
        ])


# ─── Convenience wrapper ──────────────────────────────────────────────────────

def train_pipeline(df_engineered: pd.DataFrame) -> tuple[ValuePipeline, pd.DataFrame]:
    """
    Full train/test split → fit → score all players.
    Returns (fitted_pipeline, scored_df).
    """
    from sklearn.model_selection import train_test_split
    from src.feature_engineering import get_feature_columns

    feature_cols = get_feature_columns(df_engineered)
    X = df_engineered[feature_cols]
    y = df_engineered["log_market_value"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = ValuePipeline(cv_folds=5)
    pipeline.fit(X_train, y_train, X_test, y_test)

    df_scored = pipeline.score_players(df_engineered, X)
    return pipeline, df_scored


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from src.data_loader import generate_synthetic_data
    from src.feature_engineering import engineer_features, get_feature_columns

    df = engineer_features(generate_synthetic_data())
    pipeline, df_scored = train_pipeline(df)

    print("\n── Model Comparison ──────────────────────────────────────")
    print(pipeline.metrics_summary().to_string(index=False))

    print("\n── Top 10 Undervalued Players ────────────────────────────")
    top = pipeline.get_top_undervalued(df_scored, n=10)
    print(top.to_string(index=False))

    print("\n── Top 10 Feature Importances ────────────────────────────")
    print(pipeline.get_feature_importance_df().head(10).to_string(index=False))
