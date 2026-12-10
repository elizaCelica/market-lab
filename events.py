"""
events.py — turning earnings dates and market data into daily signal tables.

All functions here are plain math on pandas tables (no downloading), so they're easy
to test. Each one follows the golden rule: the value on day T uses only information
available by the close of day T.

  market_trend_ok()    is your stock list, as a whole, above its long-term average?
  earnings_reaction()  how much did each stock jump on its latest earnings news,
                       compared with the market?
  days_to_earnings()   how many days until each company's NEXT expected earnings release,
                       estimated from its PAST release dates only
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def market_index(closes: pd.DataFrame) -> pd.Series:
    """Your list as one number: the average daily % change of all stocks, compounded."""
    daily = closes.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    return (1 + daily).cumprod()


def market_trend_ok(closes: pd.DataFrame, trend_days: int = 200) -> pd.Series:
    """True on days when the market index is above its `trend_days` average. False (or not enough
    history yet) means "downtrend": a market-trend filter would hold cash."""
    idx = market_index(closes)
    avg = idx.rolling(trend_days, min_periods=trend_days).mean()
    return (idx > avg) | avg.isna()   # before there's enough history, don't block anything


def earnings_reaction(closes: pd.DataFrame, releases: dict, hold_days: int) -> pd.DataFrame:
    """Each stock's 2-day jump around its latest earnings release, minus the market's move.

    The jump is measured from the close the day BEFORE the filing to the close the day AFTER,
    which captures both "before the open" and "after the close" announcements. It becomes
    known at that second close and stays in the table for `hold_days` trading days. NaN = no
    recent release.
    """
    out = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
    mkt = market_index(closes).to_numpy()
    days = closes.index
    for t in closes.columns:
        prices = closes[t].to_numpy()
        col = out.columns.get_loc(t)
        for d in releases.get(t, []):
            p = days.searchsorted(pd.Timestamp(d))      # first trading day on/after the filing date
            if p < 1 or p + 1 >= len(days):
                continue
            before, after = prices[p - 1], prices[p + 1]
            if np.isnan(before) or np.isnan(after):
                continue
            jump = after / before - 1 - (mkt[p + 1] / mkt[p - 1] - 1)
            out.iloc[p + 1: p + 1 + hold_days, col] = jump
    return out


def days_to_earnings(index: pd.DatetimeIndex, releases: dict, columns) -> pd.DataFrame:
    """Calendar days until each company's next EXPECTED earnings release (NaN if unknown).

    Expected next date = last release + the typical gap between its recent releases (about 91
    days). Only releases on or before each day are used, so no future knowledge sneaks in.
    """
    out = pd.DataFrame(np.nan, index=index, columns=list(columns))
    day_values = index.to_numpy()
    for t in out.columns:
        dates = np.array(sorted(pd.Timestamp(d) for d in releases.get(t, [])), dtype="datetime64[ns]")
        if len(dates) == 0:
            continue
        expected = []
        for i in range(len(dates)):
            gaps = np.diff(dates[max(0, i - 4): i + 1]).astype("timedelta64[D]").astype(float)
            gap = float(np.median(gaps)) if len(gaps) else 91.0
            expected.append(dates[i] + np.timedelta64(int(round(gap)), "D"))
        expected = np.array(expected, dtype="datetime64[ns]")
        last_idx = np.searchsorted(dates, day_values, side="right") - 1   # latest release <= each day
        known = last_idx >= 0
        until = np.full(len(index), np.nan)
        until[known] = (expected[last_idx[known]] - day_values[known]).astype("timedelta64[D]").astype(float)
        until[until < -20] = np.nan          # long overdue: the estimate is stale, so treat as unknown
        out[t] = until
    return out
