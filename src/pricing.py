"""Black-Scholes-Merton pricing engine (dividend-adjusted).

Implements the mathematically correct closed-form price of European call and
put options on an underlying that pays a *continuous* dividend yield q
(appropriate for an equity index such as NIFTY 50 or BANK NIFTY).

Conventions
-----------
S : spot / underlying index level
K : strike price
T : time to expiry in YEARS (e.g. 7 days -> 7/365)
r : continuously-compounded risk-free rate (annual, decimal; 6.5% -> 0.065)
q : continuous dividend yield (annual, decimal)
sigma : volatility (annual, decimal; 16% -> 0.16)

All rates are continuously compounded. The dividend-adjusted (Merton 1973)
form is used throughout:

    d1 = [ ln(S/K) + (r - q + sigma^2 / 2) * T ] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    Call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    Put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

Edge cases (T <= 0 or sigma <= 0) collapse to the discounted intrinsic value,
so the functions never raise on a degenerate but economically meaningful input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------
def _validate(S: float, K: float, T: float, r: float, sigma: float, q: float) -> None:
    """Raise ValueError on structurally invalid inputs.

    Note: T <= 0 and sigma <= 0 are *allowed* here and handled as the
    intrinsic-value limit by the pricing functions; they are not errors.
    """
    for name, val in (("S", S), ("K", K)):
        if val is None or not np.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    for name, val in (("T", T), ("r", r), ("sigma", sigma), ("q", q)):
        if val is None or not np.isfinite(val):
            raise ValueError(f"{name} must be a finite number, got {val!r}")


def d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0):
    """Return the Black-Scholes d1 and d2 terms (dividend-adjusted)."""
    _validate(S, K, T, r, sigma, q)
    if T <= 0 or sigma <= 0:
        return math.nan, math.nan
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def call_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """European call price (dividend-adjusted Black-Scholes)."""
    _validate(S, K, T, r, sigma, q)
    if T <= 0 or sigma <= 0:
        # Discounted intrinsic value in the degenerate limit.
        return max(S * math.exp(-q * max(T, 0.0)) - K * math.exp(-r * max(T, 0.0)), 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def put_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """European put price (dividend-adjusted Black-Scholes)."""
    _validate(S, K, T, r, sigma, q)
    if T <= 0 or sigma <= 0:
        return max(K * math.exp(-r * max(T, 0.0)) - S * math.exp(-q * max(T, 0.0)), 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def price(option_type: str, S: float, K: float, T: float, r: float,
          sigma: float, q: float = 0.0) -> float:
    """Dispatch to call/put by option_type ('call'/'c' or 'put'/'p')."""
    ot = str(option_type).strip().lower()
    if ot in ("c", "call"):
        return call_price(S, K, T, r, sigma, q)
    if ot in ("p", "put"):
        return put_price(S, K, T, r, sigma, q)
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


# ---------------------------------------------------------------------------
# Greeks (dividend-adjusted)
# ---------------------------------------------------------------------------
@dataclass
class Greeks:
    """First- and second-order sensitivities.

    delta : d(price)/d(S)
    gamma : d2(price)/d(S)^2
    vega  : d(price)/d(sigma), per 1.00 (100 vol points); divide by 100 for 1 pt
    theta : d(price)/d(t), per YEAR; divide by 365 for per-calendar-day
    rho   : d(price)/d(r), per 1.00 (100 bps*100); divide by 100 for 1 pct pt
    """
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def greeks(option_type: str, S: float, K: float, T: float, r: float,
           sigma: float, q: float = 0.0) -> Greeks:
    """Return the dividend-adjusted Greeks for a European option."""
    _validate(S, K, T, r, sigma, q)
    ot = str(option_type).strip().lower()
    is_call = ot in ("c", "call")
    if not is_call and ot not in ("p", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    if T <= 0 or sigma <= 0:
        return Greeks(math.nan, math.nan, math.nan, math.nan, math.nan)

    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    sqrt_t = math.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)

    gamma = disc_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * disc_q * pdf_d1 * sqrt_t  # per 1.00 change in sigma

    if is_call:
        delta = disc_q * norm.cdf(d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -S * disc_q * pdf_d1 * sigma / (2 * sqrt_t)
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


# ---------------------------------------------------------------------------
# Implied volatility (inverse problem) — used for diagnostics / the IV smile
# ---------------------------------------------------------------------------
def implied_volatility(option_type: str, market_price: float, S: float, K: float,
                       T: float, r: float, q: float = 0.0,
                       lo: float = 1e-4, hi: float = 5.0) -> float:
    """Back out Black-Scholes implied volatility from an observed price.

    Returns NaN if the price is outside no-arbitrage bounds or the root
    solver cannot bracket a solution. Uses Brent's method on [lo, hi].
    """
    _validate(S, K, T, r, 0.2, q)  # sigma placeholder just to validate the rest
    if market_price is None or not np.isfinite(market_price) or market_price <= 0:
        return math.nan
    if T <= 0:
        return math.nan

    intrinsic = (max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
                 if str(option_type).lower().startswith("c")
                 else max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0))
    if market_price < intrinsic - 1e-8:
        return math.nan  # below intrinsic => no valid IV

    def objective(sig):
        return price(option_type, S, K, T, r, sig, q) - market_price

    try:
        f_lo, f_hi = objective(lo), objective(hi)
        if f_lo * f_hi > 0:
            return math.nan  # not bracketed
        return brentq(objective, lo, hi, maxiter=200, xtol=1e-8)
    except (ValueError, RuntimeError):
        return math.nan


# ---------------------------------------------------------------------------
# Put-call parity check (model-free diagnostic)
# ---------------------------------------------------------------------------
def parity_gap(call: float, put: float, S: float, K: float, T: float,
               r: float, q: float = 0.0) -> float:
    """Return C - P - (S e^{-qT} - K e^{-rT}).

    Should be ~0 for consistent European prices. A non-trivial value flags
    either model misspecification or inconsistent inputs.
    """
    return call - put - (S * math.exp(-q * T) - K * math.exp(-r * T))
