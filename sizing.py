"""
sizing.py — how much money goes into each picked stock.

A strategy decides WHICH stocks to hold. Sizing decides HOW MUCH of each.

  * "equal": split evenly. Simple and hard to beat.
  * "inverse_vol": calmer stocks get more money, jumpy stocks get less.
    Why: with equal amounts, one wild stock can dominate your account's ups and
    downs. Sizing by 1/volatility makes each stock contribute roughly the same
    amount of "bumpiness". Real funds use versions of this all the time.

Volatility here = how much the price typically moves per day (the standard
deviation of daily % changes over the last 63 trading days, about 3 months).
It's computed with .rolling(), so it only uses the past.

------------------------------------------------------------------ TRY THIS
  1. Change VOL_WINDOW to 21 (1 month) or 126 (6 months). Does the backtest change much?
  2. Set MAX_WEIGHT to 0.5 so no single stock can get more than half the money.
  3. Add your own method: write a function below, then add it to METHODS.
     For example "inverse_vol_squared" (1/vol**2) leans even harder toward calm stocks.
  Then run:  python -m unittest tests.test_sizing   to check the weights still add up to 1.
------------------------------------------------------------------
"""
from __future__ import annotations

import pandas as pd

VOL_WINDOW = 63      # trading days used to measure volatility
MAX_WEIGHT = 1.0     # cap on any single stock's share (1.0 = no cap)


def volatility(closes: pd.DataFrame, window: int = VOL_WINDOW) -> pd.DataFrame:
    """Daily volatility of every stock on every day (backward-looking)."""
    return closes.pct_change(fill_method=None).rolling(window, min_periods=window // 2).std()


def equal(picks, vol_row=None) -> dict:
    return {t: 1 / len(picks) for t in picks}


def inverse_vol(picks, vol_row=None) -> dict:
    if vol_row is None:
        return equal(picks)
    vols = pd.Series({t: vol_row.get(t) for t in picks}, dtype=float)
    vols = vols.fillna(vols.median() if vols.notna().any() else 1.0).clip(lower=1e-4)
    raw = 1 / vols
    return (raw / raw.sum()).to_dict()


METHODS = {
    "equal": ("Evenly", equal),
    "inverse_vol": ("Less in jumpy stocks (volatility-based)", inverse_vol),
}


def weights(picks, vol_row=None, method: str = "equal") -> dict:
    """Shares of the money for each pick. They add up to 1 (or 0 if there are no picks)."""
    picks = list(picks)
    if not picks:
        return {}
    w = METHODS[method][1](picks, vol_row)
    return _cap(w, MAX_WEIGHT)


def _cap(w: dict, cap: float) -> dict:
    """Limit any single weight to `cap`, handing the excess to the others proportionally."""
    if cap >= 1.0 or len(w) * cap < 1.0:
        return w
    w = dict(w)
    for _ in range(len(w)):
        over = {t: v for t, v in w.items() if v > cap + 1e-12}
        if not over:
            break
        excess = sum(v - cap for v in over.values())
        for t in over:
            w[t] = cap
        under = {t: v for t, v in w.items() if v < cap - 1e-12}
        total_under = sum(under.values())
        for t, v in under.items():
            w[t] = v + excess * v / total_under
    return w
