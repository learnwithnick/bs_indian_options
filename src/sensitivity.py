"""Sensitivity analysis: how option price responds to each input, holding the
others fixed. Returns tidy dataframes the UI can plot directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import pricing


def _sweep(param_name: str, values, base: dict) -> pd.DataFrame:
    """Price calls and puts across a sweep of one parameter."""
    rows = []
    for v in values:
        kwargs = dict(base)
        kwargs[param_name] = float(v)
        try:
            c = pricing.call_price(kwargs["S"], kwargs["K"], kwargs["T"],
                                   kwargs["r"], kwargs["sigma"], kwargs["q"])
            p = pricing.put_price(kwargs["S"], kwargs["K"], kwargs["T"],
                                  kwargs["r"], kwargs["sigma"], kwargs["q"])
        except ValueError:
            c, p = np.nan, np.nan
        rows.append({param_name: float(v), "Call": c, "Put": p})
    return pd.DataFrame(rows)


def vs_volatility(S, K, T, r, q, lo=0.01, hi=0.80, n=80) -> pd.DataFrame:
    base = dict(S=S, K=K, T=T, r=r, sigma=0.2, q=q)
    return _sweep("sigma", np.linspace(lo, hi, n), base)


def vs_time(S, K, r, sigma, q, lo=1 / 365, hi=1.0, n=80) -> pd.DataFrame:
    base = dict(S=S, K=K, T=0.25, r=r, sigma=sigma, q=q)
    return _sweep("T", np.linspace(lo, hi, n), base)


def vs_spot(K, T, r, sigma, q, lo_frac=0.7, hi_frac=1.3, n=80) -> pd.DataFrame:
    base = dict(S=K, K=K, T=T, r=r, sigma=sigma, q=q)
    return _sweep("S", np.linspace(K * lo_frac, K * hi_frac, n), base)


def vs_strike(S, T, r, sigma, q, lo_frac=0.7, hi_frac=1.3, n=80) -> pd.DataFrame:
    base = dict(S=S, K=S, T=T, r=r, sigma=sigma, q=q)
    return _sweep("K", np.linspace(S * lo_frac, S * hi_frac, n), base)
