"""Experimental ML option-pricing module.

Trains Random Forest and Gradient Boosting regressors to predict the option
premium from contract/market features, then compares them against the
closed-form Black-Scholes price on a held-out test set.

Guardrails baked in (from the project brief):
  * CHRONOLOGICAL train/test split for time-ordered data (no shuffling), so
    the model is never trained on the future and evaluated on the past.
  * NO LEAKAGE: the target (market_price) and any quantity derived from it
    (e.g. true_iv / implied vol) are excluded from the feature matrix.
  * Train/test observation counts are reported.
  * On synthetic data, results are explicitly demonstration-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from . import pricing


# Features the models are allowed to see. market_price and true_iv are NEVER
# here — including them would leak the answer.
FEATURE_COLUMNS: List[str] = [
    "spot",
    "strike",
    "time_to_expiry",
    "risk_free_rate",
    "dividend_yield",
    "moneyness",          # log(S/K) -- engineered, leakage-free
    "option_type_code",   # call=1, put=0
]

TARGET_COLUMN = "market_price"


@dataclass
class TrainedModels:
    """Container for fitted models, the test frame, and bookkeeping."""
    models: Dict[str, object]
    test_df: pd.DataFrame
    n_train: int
    n_test: int
    feature_columns: List[str]
    split_kind: str                 # 'chronological' or 'random'
    is_synthetic: bool
    messages: List[str] = field(default_factory=list)


def engineer_features(df: pd.DataFrame, sigma_for_bs: Optional[float] = None) -> pd.DataFrame:
    """Add leakage-free engineered features and a flat-vol Black-Scholes price.

    ``sigma_for_bs`` is the volatility used for the Black-Scholes benchmark
    column only (not a model feature). If None, a realised-vol proxy is
    estimated per underlying from day-to-day spot changes in the data.
    """
    df = df.copy()
    df["moneyness"] = np.log(df["spot"].astype(float) / df["strike"].astype(float))
    df["option_type_code"] = (df["option_type"].astype(str).str.lower() == "call").astype(int)

    # Volatility for the Black-Scholes benchmark.
    if sigma_for_bs is None:
        sigma_for_bs = _realised_vol_proxy(df)
        if not np.isfinite(sigma_for_bs) or sigma_for_bs <= 0:
            sigma_for_bs = 0.16  # sensible fallback for Indian index options
    df["bs_sigma_used"] = sigma_for_bs

    bs = []
    for _, row in df.iterrows():
        try:
            bs.append(pricing.price(
                row["option_type"], float(row["spot"]), float(row["strike"]),
                float(row["time_to_expiry"]), float(row["risk_free_rate"]),
                float(sigma_for_bs), float(row["dividend_yield"]),
            ))
        except (ValueError, TypeError):
            bs.append(np.nan)
    df["bs_price"] = bs
    return df


def _realised_vol_proxy(df: pd.DataFrame) -> float:
    """Annualised realised volatility from unique daily spot levels."""
    try:
        s = (df.sort_values("date")
               .drop_duplicates("date")["spot"].astype(float).reset_index(drop=True))
        if len(s) < 6:
            return float("nan")
        rets = np.log(s / s.shift(1)).dropna()
        return float(rets.std() * np.sqrt(252))
    except Exception:
        return float("nan")


def train_models(
    df: pd.DataFrame,
    test_fraction: float = 0.25,
    sigma_for_bs: Optional[float] = None,
    random_state: int = 42,
    rf_params: Optional[dict] = None,
    gb_params: Optional[dict] = None,
) -> TrainedModels:
    """Fit RF + Gradient Boosting with a chronological hold-out.

    If a usable 'date' column exists the split is chronological (train on the
    earliest rows, test on the most recent). Otherwise it falls back to a
    random split and says so in ``messages``.
    """
    messages: List[str] = []
    data = engineer_features(df, sigma_for_bs=sigma_for_bs)
    data = data.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)

    if len(data) < 30:
        raise ValueError(
            f"Only {len(data)} usable rows after cleaning; need >= 30 to train/test meaningfully."
        )

    is_synthetic = bool((data.get("data_source") == "synthetic").any()) \
        if "data_source" in data.columns else False

    # ---- Split ----------------------------------------------------------
    has_dates = "date" in data.columns and pd.to_datetime(
        data["date"], errors="coerce").notna().mean() > 0.9
    if has_dates:
        data = data.sort_values("date").reset_index(drop=True)
        cut = int(round(len(data) * (1 - test_fraction)))
        cut = min(max(cut, 10), len(data) - 5)
        train_df, test_df = data.iloc[:cut].copy(), data.iloc[cut:].copy()
        split_kind = "chronological"
        messages.append(
            f"Chronological split on 'date': train through "
            f"{train_df['date'].max()}, test from {test_df['date'].min()}."
        )
    else:
        shuffled = data.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
        cut = int(round(len(shuffled) * (1 - test_fraction)))
        train_df, test_df = shuffled.iloc[:cut].copy(), shuffled.iloc[cut:].copy()
        split_kind = "random"
        messages.append("No usable 'date' column; used a random split instead of chronological.")

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test = test_df[FEATURE_COLUMNS]

    # ---- Fit ------------------------------------------------------------
    rf_kwargs = dict(n_estimators=300, max_depth=None, min_samples_leaf=2,
                     n_jobs=-1, random_state=random_state)
    rf_kwargs.update(rf_params or {})
    gb_kwargs = dict(n_estimators=300, max_depth=3, learning_rate=0.05,
                     subsample=0.9, random_state=random_state)
    gb_kwargs.update(gb_params or {})

    rf = RandomForestRegressor(**rf_kwargs).fit(X_train, y_train)
    gb = GradientBoostingRegressor(**gb_kwargs).fit(X_train, y_train)

    # ---- Predict on the held-out test set -------------------------------
    test_df = test_df.copy()
    test_df["rf_price"] = rf.predict(X_test)
    test_df["gb_price"] = gb.predict(X_test)
    # bs_price already present from engineer_features().

    if is_synthetic:
        messages.append(
            "NOTE: data is SYNTHETIC — these metrics are for demonstration only "
            "and do NOT represent real-market pricing accuracy."
        )

    return TrainedModels(
        models={"Random Forest": rf, "Gradient Boosting": gb},
        test_df=test_df,
        n_train=len(train_df),
        n_test=len(test_df),
        feature_columns=list(FEATURE_COLUMNS),
        split_kind=split_kind,
        is_synthetic=is_synthetic,
        messages=messages,
    )


def feature_importance(trained: TrainedModels) -> pd.DataFrame:
    """Return a tidy feature-importance table for each fitted model."""
    rows = []
    for name, model in trained.models.items():
        if hasattr(model, "feature_importances_"):
            for feat, imp in zip(trained.feature_columns, model.feature_importances_):
                rows.append({"Model": name, "Feature": feat, "Importance": float(imp)})
    return pd.DataFrame(rows)


def add_moneyness_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each row ITM / ATM / OTM from log-moneyness of a CALL-equivalent.

    Uses |log(S/K)| bands: ATM within 2%, else ITM/OTM by option type.
    """
    df = df.copy()
    lm = np.log(df["spot"].astype(float) / df["strike"].astype(float))
    is_call = df["option_type"].astype(str).str.lower().eq("call")

    def bucket(row_lm, call):
        if abs(row_lm) <= 0.02:
            return "ATM"
        if call:
            return "ITM" if row_lm > 0 else "OTM"
        return "ITM" if row_lm < 0 else "OTM"

    df["moneyness_bucket"] = [bucket(x, c) for x, c in zip(lm, is_call)]
    return df
