"""
data.py — getting price data.

The rest of the app only ever sees two tables (pandas DataFrames):
    opens  : rows = trading days, columns = tickers, values = opening price
    closes : rows = trading days, columns = tickers, values = closing price

Why both? The strategy makes its decision using the CLOSE of a day, and the
backtest then "buys" at the OPEN of the NEXT day. That mirrors real life:
you can't know today's closing price and also buy at it — the moment has passed.

Real data comes from Yahoo Finance via the `yfinance` library and is cached
on disk for a few hours so you don't re-download every run.
Demo data (--demo) is made-up random prices, so you can try everything offline.
"""
from __future__ import annotations

import hashlib
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "data_cache"
CACHE_MAX_AGE_HOURS = 12
DEMO_FIRST_DAY = "2015-01-01"  # demo prices always start here so they stay consistent between runs


def load_prices(tickers, start, demo=False):
    """Return (opens, closes) DataFrames for `tickers` from `start` until today."""
    import sec_data  # practice prices go with practice SEC data, real with real
    sec_data.set_demo(demo)
    tickers = sorted(set(tickers))
    if demo:
        opens, closes = _demo_prices(tickers)
    else:
        opens, closes = _yahoo_prices(tickers, start)
    start = pd.Timestamp(start)
    return _clean(opens[opens.index >= start], closes[closes.index >= start])


def history_start(start, warmup_trading_days):
    """How far back to fetch so the long-term average already exists on `start`.
    (There are ~252 trading days in a year, so convert trading days to calendar days.)"""
    return pd.Timestamp(start) - pd.Timedelta(days=int((warmup_trading_days + 10) * 365 / 252) + 7)


# ---------------------------------------------------------------- real data
DOWNLOAD_TIMEOUT_SECONDS = 90


def _log(msg):
    """Progress messages in the Terminal, so you can see where things are if it's slow."""
    print(f"[market-lab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _download_with_timeout(tickers, start):
    """Run the Yahoo download in a background thread and give up after a time limit.

    Why: yfinance talks to Yahoo's website, not an official API, so occasionally it hangs
    (blocked connection, rate limit, VPN...). Without a time limit the app would wait forever.
    A daemon thread is one Python won't wait for when it exits, so a stuck download can't
    keep the program alive either.
    """
    result = {}

    def work():
        try:
            _log("Loading the yfinance library...")
            import yfinance as yf
            _log(f"Downloading prices for {len(tickers)} tickers from Yahoo Finance...")
            # auto_adjust=True adjusts old prices for splits and dividends, so a 2-for-1
            # split doesn't look like the stock crashed 50% overnight.
            # Small lists: one ticker at a time (slower, but more reliable).
            # Big lists like the S&P 500: several at once, or it would take many minutes.
            # A plain YYYY-MM-DD date: newer yfinance versions reject "2025-01-02 00:00:00"
            day = pd.Timestamp(start).strftime("%Y-%m-%d")
            result["raw"] = yf.download(tickers, start=day, auto_adjust=True, progress=False,
                                        threads=len(tickers) > 40, timeout=20)
            _log("Download finished.")
        except ImportError:
            result["error"] = RuntimeError("yfinance isn't installed. Run:  pip install -r requirements.txt")
        except Exception as e:  # pass the problem back to the main thread
            result["error"] = e

    limit = DOWNLOAD_TIMEOUT_SECONDS + len(tickers)   # about 1 extra second per ticker for big lists
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(limit)
    if thread.is_alive():
        _log("Gave up waiting for Yahoo Finance.")
        raise RuntimeError(f"Yahoo Finance didn't respond within {limit} seconds. "
                           "Try again in a few minutes, check your internet/VPN, or turn on Practice data.")
    if "error" in result:
        raise RuntimeError(f"Downloading from Yahoo Finance failed: {result['error']}")
    return result.get("raw")


def _yahoo_prices(tickers, start):
    CACHE_DIR.mkdir(exist_ok=True)
    key = hashlib.md5(f"{start}|{','.join(tickers)}".encode()).hexdigest()[:12]
    open_path = CACHE_DIR / f"open_{key}.csv"
    close_path = CACHE_DIR / f"close_{key}.csv"

    fresh = (
        open_path.exists()
        and close_path.exists()
        and (time.time() - close_path.stat().st_mtime) < CACHE_MAX_AGE_HOURS * 3600
    )
    if fresh:
        _log("Using prices saved earlier today.")
        opens = pd.read_csv(open_path, index_col=0, parse_dates=True)
        closes = pd.read_csv(close_path, index_col=0, parse_dates=True)
        return opens, closes

    raw = _download_with_timeout(tickers, start)
    if raw is None or raw.empty:
        raise RuntimeError("No data came back from Yahoo Finance. Check your internet connection "
                           "(and VPN), or turn on Practice data.")

    opens, closes = raw["Open"], raw["Close"]
    if isinstance(opens, pd.Series):  # happens when only one ticker is requested
        opens, closes = opens.to_frame(tickers[0]), closes.to_frame(tickers[0])

    opens.to_csv(open_path)
    closes.to_csv(close_path)
    return opens, closes


# ---------------------------------------------------------------- demo data
def _demo_prices(tickers):
    """Random-walk prices. Each ticker gets its own fixed random seed so results repeat."""
    dates = pd.bdate_range(DEMO_FIRST_DAY, pd.Timestamp.today().normalize())
    n = len(dates)
    opens, closes = {}, {}
    for t in tickers:
        rng = np.random.default_rng(zlib.crc32(t.encode()))
        daily_drift = rng.normal(0.00025, 0.0002)    # slight average up or down trend
        daily_vol = rng.uniform(0.008, 0.022)        # how jumpy the stock is
        log_returns = rng.normal(daily_drift, daily_vol, n)
        close = rng.uniform(30, 400) * np.exp(np.cumsum(log_returns))
        overnight_gap = rng.normal(0, daily_vol / 3, n)
        open_ = np.empty(n)
        open_[0] = close[0]
        open_[1:] = close[:-1] * np.exp(overnight_gap[1:])
        opens[t], closes[t] = open_, close
    return pd.DataFrame(opens, index=dates), pd.DataFrame(closes, index=dates)


# ---------------------------------------------------------------- cleanup
def _clean(opens, closes):
    for df in (opens, closes):
        df.index = pd.to_datetime(df.index).tz_localize(None) if df.index.tz is not None else pd.to_datetime(df.index)
    opens, closes = opens.sort_index(), closes.sort_index()

    empty = [c for c in closes.columns if closes[c].isna().all()]
    if empty:
        print(f"Warning: no data for {', '.join(empty)} — skipping them.")
        opens, closes = opens.drop(columns=empty), closes.drop(columns=empty)

    # Drop days where nothing traded, then fill tiny gaps (e.g. one missing day)
    keep = closes.notna().any(axis=1)
    opens, closes = opens[keep].ffill(limit=3), closes[keep].ffill(limit=3)
    return remove_glitches(opens, closes)


SPIKE_UP, SPIKE_BACK = 0.60, 0.35   # +60% then back down 35%+ the next day (or the mirror image)


def remove_glitches(opens, closes):
    """Remove one-day price spikes that reverse the next day: almost always bad data, not real trading.

    Why it matters: a bogus +80% print looks like a huge rally to a momentum strategy. Real big
    moves (a buyout, a drug approval) don't usually reverse the very next day, so they're kept.
    """
    r = closes.pct_change(fill_method=None)
    nxt = r.shift(-1)
    spike = ((r > SPIKE_UP) & (nxt < -SPIKE_BACK)) | ((r < -SPIKE_BACK) & (nxt > SPIKE_UP))
    count = int(spike.sum().sum())
    if count:
        _log(f"Removed {count} one-day price glitch(es) from the data.")
        closes = closes.mask(spike).ffill(limit=1)
        opens = opens.mask(spike.shift(-0).fillna(False)).ffill(limit=1)
    return opens, closes
