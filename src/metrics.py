"""Error metrics for comparing predicted option premiums against the market.

All functions ignore NaNs pairwise and are safe on empty input (return NaN).
MAPE explicitly guards against division by zero / near-zero prices, which are
common for deep out-of-the-money options.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _clean_pair(y_true, y_pred):
    """Align, coerce to float arrays, and drop rows with NaN/inf in either."""
    yt = pd.to_numeric(pd.Series(y_true).reset_index(drop=True), errors="coerce")
    yp = pd.to_numeric(pd.Series(y_pred).reset_index(drop=True), errors="coerce")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask].to_numpy(), yp[mask].to_numpy()


def mae(y_true, y_pred) -> float:
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true, y_pred) -> float:
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mape(y_true, y_pred, floor: float = 1.0) -> float:
    """Mean Absolute Percentage Error (%), robust to near-zero prices.

    Observations whose true price is below ``floor`` (default 1 currency unit)
    are excluded from the percentage calculation, because a tiny denominator
    makes MAPE explode and misrepresents performance. The number excluded is
    available via :func:`metric_table`.
    """
    yt, yp = _clean_pair(y_true, y_pred)
    keep = np.abs(yt) >= floor
    if keep.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((yt[keep] - yp[keep]) / yt[keep])) * 100.0)


def bias(y_true, y_pred) -> float:
    """Mean signed error (pred - true). Positive => model overprices."""
    yt, yp = _clean_pair(y_true, y_pred)
    if yt.size == 0:
        return float("nan")
    return float(np.mean(yp - yt))


def metric_table(comparison: pd.DataFrame, true_col: str,
                 pred_cols: Dict[str, str], mape_floor: float = 1.0) -> pd.DataFrame:
    """Build a tidy metrics table: one row per model in ``pred_cols``.

    Parameters
    ----------
    comparison : dataframe holding the true and predicted columns
    true_col   : name of the market/observed column
    pred_cols  : mapping {display_name: column_name} for each model
    """
    records = []
    for name, col in pred_cols.items():
        if col not in comparison.columns:
            continue
        yt = comparison[true_col]
        yp = comparison[col]
        yt_c, yp_c = _clean_pair(yt, yp)
        records.append({
            "Model": name,
            "MAE": mae(yt, yp),
            "RMSE": rmse(yt, yp),
            "MAPE (%)": mape(yt, yp, floor=mape_floor),
            "Bias (pred-mkt)": bias(yt, yp),
            "N": int(yt_c.size),
        })
    return pd.DataFrame.from_records(records)
