"""Data handling: CSV ingestion, validation, a clearly-labelled synthetic
option-data generator, and an OPTIONAL live underlying fetch via yfinance.

Design principle (from the project brief): never fabricate real NSE option
prices. Every row this module produces that is not loaded from a user CSV is
tagged ``data_source = 'synthetic'`` so it can never be mistaken for the market.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from . import pricing


# The canonical schema every downstream module expects.
REQUIRED_COLUMNS: List[str] = [
    "date",            # observation date (YYYY-MM-DD)
    "underlying",      # index name, e.g. NIFTY 50 / BANK NIFTY
    "spot",            # underlying index level S
    "strike",          # K
    "expiry",          # expiry date (YYYY-MM-DD)
    "option_type",     # 'call' or 'put'
    "market_price",    # observed/market premium (the test target)
]

OPTIONAL_COLUMNS: List[str] = [
    "risk_free_rate",  # r (decimal). Defaults applied if missing.
    "dividend_yield",  # q (decimal). Defaults applied if missing.
    "data_source",     # 'market' | 'manual' | 'synthetic'
]

DEFAULT_RISK_FREE = 0.0665   # ~6.65%, typical recent Indian short-rate ballpark
DEFAULT_DIV_YIELD = 0.0130   # ~1.3%, typical NIFTY dividend yield ballpark


@dataclass
class LoadResult:
    """Outcome of a CSV load/validation pass."""
    df: pd.DataFrame
    ok: bool
    messages: List[str]


# ---------------------------------------------------------------------------
# CSV ingestion + validation
# ---------------------------------------------------------------------------
def validate_and_normalise(df: pd.DataFrame) -> LoadResult:
    """Validate a user-supplied options dataframe against the schema.

    Coerces types, computes ``time_to_expiry`` in years from date/expiry, and
    fills optional columns with documented defaults. Returns a LoadResult whose
    ``ok`` flag is False if required columns are missing or no rows survive.
    """
    messages: List[str] = []
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return LoadResult(
            df=pd.DataFrame(),
            ok=False,
            messages=[f"Missing required column(s): {', '.join(missing)}. "
                      f"Required schema: {', '.join(REQUIRED_COLUMNS)}."],
        )

    # Type coercion with error tracking.
    for col in ("spot", "strike", "market_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce")
    df["option_type"] = (
        df["option_type"].astype(str).str.strip().str.lower()
        .replace({"c": "call", "ce": "call", "p": "put", "pe": "put"})
    )

    # Optional columns with defaults.
    if "risk_free_rate" not in df.columns:
        df["risk_free_rate"] = DEFAULT_RISK_FREE
        messages.append(f"'risk_free_rate' not supplied; defaulted to {DEFAULT_RISK_FREE:.4f}.")
    else:
        df["risk_free_rate"] = pd.to_numeric(df["risk_free_rate"], errors="coerce").fillna(DEFAULT_RISK_FREE)

    if "dividend_yield" not in df.columns:
        df["dividend_yield"] = DEFAULT_DIV_YIELD
        messages.append(f"'dividend_yield' not supplied; defaulted to {DEFAULT_DIV_YIELD:.4f}.")
    else:
        df["dividend_yield"] = pd.to_numeric(df["dividend_yield"], errors="coerce").fillna(DEFAULT_DIV_YIELD)

    if "data_source" not in df.columns:
        df["data_source"] = "market"
        messages.append("'data_source' not supplied; assumed 'market' for uploaded rows.")

    # Time to expiry in years (ACT/365).
    df["time_to_expiry"] = (df["expiry"] - df["date"]).dt.days / 365.0

    # Drop structurally invalid rows and report how many.
    before = len(df)
    valid = (
        df["spot"].gt(0)
        & df["strike"].gt(0)
        & df["market_price"].ge(0)
        & df["option_type"].isin(["call", "put"])
        & df["time_to_expiry"].gt(0)
        & df["date"].notna()
        & df["expiry"].notna()
    )
    df = df[valid].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        messages.append(f"Dropped {dropped} invalid row(s) (bad numbers, type, or expiry <= date).")

    if df.empty:
        return LoadResult(df=df, ok=False,
                          messages=messages + ["No valid rows remain after validation."])

    messages.append(f"Loaded {len(df)} valid option observation(s).")
    return LoadResult(df=df, ok=True, messages=messages)


def add_black_scholes_column(df: pd.DataFrame, sigma_col: Optional[str] = None,
                             flat_sigma: Optional[float] = None) -> pd.DataFrame:
    """Append a ``bs_price`` column computed row-by-row.

    Volatility source priority:
      1. ``sigma_col`` if provided and present (per-row volatility).
      2. ``flat_sigma`` if provided (single volatility for all rows).
      3. a per-underlying realised-vol proxy derived from the data is NOT
         assumed here; caller must pass one of the above.
    """
    df = df.copy()
    if sigma_col and sigma_col in df.columns:
        sig = pd.to_numeric(df[sigma_col], errors="coerce")
    elif flat_sigma is not None:
        sig = pd.Series(flat_sigma, index=df.index)
    else:
        raise ValueError("Provide either sigma_col or flat_sigma to price the book.")

    prices = []
    for i, row in df.iterrows():
        try:
            prices.append(pricing.price(
                row["option_type"], float(row["spot"]), float(row["strike"]),
                float(row["time_to_expiry"]), float(row["risk_free_rate"]),
                float(sig.iloc[i]), float(row["dividend_yield"]),
            ))
        except (ValueError, TypeError):
            prices.append(np.nan)
    df["bs_price"] = prices
    return df


# ---------------------------------------------------------------------------
# Synthetic generator (CLEARLY LABELLED — never passed off as market data)
# ---------------------------------------------------------------------------
def generate_synthetic_options(
    underlying: str = "NIFTY 50",
    spot: float = 24000.0,
    n_days: int = 60,
    strikes_around_atm: int = 16,
    strike_step: Optional[float] = None,
    base_vol: float = 0.16,
    smile_strength: float = 0.25,
    risk_free: float = DEFAULT_RISK_FREE,
    div_yield: float = DEFAULT_DIV_YIELD,
    noise_pct: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible SYNTHETIC option book for demonstration/testing.

    The 'market_price' is built as a Black-Scholes price under a *moneyness-
    dependent* implied volatility (a deliberate volatility smile) plus small
    multiplicative noise. This gives ML a genuine structure to learn that a
    flat-vol Black-Scholes price does NOT capture — so the model comparison is
    meaningful — while every row is tagged data_source='synthetic'.

    IMPORTANT: this is demonstration data. It is NOT real NSE data and its
    error metrics do NOT represent real-market model accuracy.
    """
    rng = np.random.default_rng(seed)
    underlying = str(underlying)
    if strike_step is None:
        strike_step = 100.0 if "BANK" in underlying.upper() else 50.0

    # A gentle random-walk for the underlying spot across the window.
    daily_ret = rng.normal(0.0002, base_vol / np.sqrt(252), size=n_days)
    spots = spot * np.exp(np.cumsum(daily_ret))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    # One monthly expiry ~30 calendar days after the last observation date.
    expiry = dates[-1] + pd.Timedelta(days=30)

    rows = []
    offsets = range(-strikes_around_atm, strikes_around_atm + 1)
    for d, s in zip(dates, spots):
        t_years = max((expiry - d).days / 365.0, 1e-6)
        atm = round(s / strike_step) * strike_step
        for k_off in offsets:
            K = atm + k_off * strike_step
            if K <= 0:
                continue
            moneyness = np.log(K / s)
            # Smile: implied vol rises with |log-moneyness|.
            iv = base_vol * (1.0 + smile_strength * (moneyness ** 2) / (base_vol ** 2))
            iv = float(np.clip(iv, 0.03, 2.0))
            for ot in ("call", "put"):
                fair = pricing.price(ot, s, K, t_years, risk_free, iv, div_yield)
                noisy = fair * (1.0 + rng.normal(0.0, noise_pct))
                market = max(noisy, 0.05)  # keep strictly positive
                rows.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "underlying": underlying,
                    "spot": round(float(s), 2),
                    "strike": float(K),
                    "expiry": expiry.strftime("%Y-%m-%d"),
                    "option_type": ot,
                    "market_price": round(float(market), 2),
                    "risk_free_rate": risk_free,
                    "dividend_yield": div_yield,
                    "true_iv": round(iv, 4),      # the hidden vol that made the price
                    "data_source": "synthetic",
                })
    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# OPTIONAL live underlying fetch (guarded; never required)
# ---------------------------------------------------------------------------
INDEX_TICKERS = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK"}


def fetch_live_spot(underlying: str = "NIFTY 50"):
    """Best-effort live spot + recent realised vol via yfinance.

    Returns (spot, realised_vol_annual, message). On any failure (no network,
    package missing, empty response) returns (None, None, reason). This is a
    REAL fetch — it is not simulated — so if it fails it says so plainly rather
    than inventing a number.
    """
    ticker = INDEX_TICKERS.get(str(underlying).upper().strip(), None) \
        or INDEX_TICKERS.get(str(underlying), "^NSEI")
    try:
        import yfinance as yf  # imported lazily so the app runs without it
    except Exception:
        return None, None, "yfinance not installed — use manual input or CSV upload."
    try:
        hist = yf.Ticker(ticker).history(period="3mo", interval="1d")
        if hist is None or hist.empty or "Close" not in hist:
            return None, None, f"No data returned for {ticker}. Use manual input or CSV."
        close = hist["Close"].dropna()
        spot = float(close.iloc[-1])
        rets = np.log(close / close.shift(1)).dropna()
        realised_vol = float(rets.std() * np.sqrt(252)) if len(rets) > 5 else None
        return spot, realised_vol, f"Live {ticker}: spot {spot:,.2f}."
    except Exception as exc:  # pragma: no cover - network dependent
        return None, None, f"Live fetch failed ({type(exc).__name__}). Use manual input or CSV."
