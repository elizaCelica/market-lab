"""
universe.py — which stocks the strategies choose from.

Two choices (set in the sidebar, or [stocks] universe in my_settings.toml):
  * "custom": your own list ([stocks] list in my_settings.toml)
  * "sp500":  every company in the S&P 500, about 500 large US companies

Why the S&P 500? Momentum, dip-buying and quality were all researched on hundreds
of stocks. With ~17 to choose from, "the top 3" is often just "the least bad of a small
group", and the luck test has little room to separate skill from chance.

Where the list comes from: Wikipedia's "List of S&P 500 companies" page, which also
gives each company's industry (GICS sub-industry). That lets the exclusion screen catch
every "Aerospace & Defense" company without looking each one up. The list is saved for
a week. Offline (or in Practice data mode), a built-in list of ~100 big names is used.

SURVIVORSHIP BIAS, AND WHAT'S DONE ABOUT IT
This is TODAY's list, which flatters backtests in two ways:
  1. Companies that joined recently, often BECAUSE their stock had soared, could be "picked"
     in a backtest before they were in the index. Momentum strategies love exactly those.
     FIXED: Wikipedia lists the date each company was added, so a stock only becomes
     available to the strategies (and to the luck test's monkeys) from that date.
  2. Companies that were in the index but later shrank, were bought or went bankrupt are
     missing entirely. NOT fixed: there's no free, reliable list of past members with prices.
     This bias is usually smaller, but it still makes backtests look a bit better than reality.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CACHE = Path(__file__).parent / "data_cache" / "sp500.json"
CACHE_MAX_AGE_DAYS = 7

# Used offline and with practice data. All are (or recently were) large S&P 500 companies.
FALLBACK = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM",
    "TSLA", "UNH", "XOM", "V", "MA", "JNJ", "PG", "HD", "COST", "ABBV",
    "MRK", "ORCL", "CVX", "KO", "PEP", "ADBE", "WMT", "BAC", "CRM", "NFLX",
    "TMO", "MCD", "ACN", "CSCO", "ABT", "LIN", "AMD", "DHR", "DIS", "WFC",
    "TXN", "INTU", "PM", "VZ", "CAT", "IBM", "QCOM", "AMGN", "NOW", "UNP",
    "SPGI", "GS", "LOW", "ISRG", "PFE", "AMAT", "HON", "BKNG", "T", "NKE",
    "SBUX", "ELV", "MDT", "BLK", "SYK", "DE", "ADP", "GILD", "TJX", "VRTX",
    "MMC", "ADI", "LRCX", "CB", "SCHW", "C", "MO", "ZTS", "CI", "SO",
    "DUK", "BDX", "PLD", "CME", "EOG", "SLB", "ICE", "CL", "APD", "MCO",
    "LMT", "RTX", "NOC", "GD", "BA", "GE", "LHX", "TDG", "HII", "TXT",
]


def _to_yahoo(symbol: str) -> str:
    """Wikipedia writes share classes with a dot (BRK.B); Yahoo uses a dash (BRK-B)."""
    return symbol.strip().replace(".", "-")


def sp500(demo: bool = False, timeout: int = 20) -> tuple[list[str], dict, str]:
    """Return (tickers, profiles, note). `profiles` maps ticker -> {"industry", "name", "kind"}."""
    if demo:
        return list(FALLBACK), {}, "Practice data: using the built-in list of ~100 large companies."

    if CACHE.exists() and time.time() - CACHE.stat().st_mtime < CACHE_MAX_AGE_DAYS * 86400:
        saved = json.loads(CACHE.read_text())
        if any("added" in p for p in saved["profiles"].values()):   # older saves lack join dates: refresh
            return saved["tickers"], saved["profiles"], f"S&P 500 list from Wikipedia (saved {saved['fetched']})."

    try:
        import requests

        resp = requests.get(WIKI_URL, timeout=timeout, headers={"User-Agent": "MarketLab/1.0 (learning project)"})
        resp.raise_for_status()
        table = pd.read_html(io.StringIO(resp.text))[0]
        tickers, profiles = [], {}
        has_dates = "Date added" in table.columns
        for _, row in table.iterrows():
            t = _to_yahoo(str(row["Symbol"]))
            tickers.append(t)
            profiles[t] = {"industry": str(row["GICS Sub-Industry"]), "sector": str(row["GICS Sector"]),
                           "name": str(row["Security"]), "kind": "EQUITY"}
            if has_dates:
                added = pd.to_datetime(str(row["Date added"])[:10], errors="coerce")
                if pd.notna(added):
                    profiles[t]["added"] = str(added.date())
        if len(tickers) < 400:
            raise ValueError(f"only {len(tickers)} rows found; the page layout may have changed")
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps({"tickers": tickers, "profiles": profiles,
                                     "fetched": time.strftime("%Y-%m-%d")}))
        return tickers, profiles, f"S&P 500 list from Wikipedia ({len(tickers)} companies)."
    except Exception as e:
        if CACHE.exists():  # an old saved copy is better than nothing
            saved = json.loads(CACHE.read_text())
            return saved["tickers"], saved["profiles"], (
                f"Couldn't refresh the S&P 500 list ({e}); using the copy saved {saved['fetched']}.")
        return list(FALLBACK), {}, f"Couldn't download the S&P 500 list ({e}); using the built-in ~100 companies."


# ---------------------------------------------------------------- point-in-time membership
_membership: dict[str, pd.Timestamp] = {}      # ticker -> date it joined the index (only when active)


def set_membership(profiles: dict | None):
    """Turn point-in-time membership on (with S&P 500 profiles that have "added" dates) or off (None)."""
    _membership.clear()
    for t, p in (profiles or {}).items():
        if p.get("added"):
            _membership[t] = pd.Timestamp(p["added"])


def membership_active() -> bool:
    return bool(_membership)


def membership_mask(closes) -> "pd.DataFrame | None":
    """True where a stock was in the index on that day (or where we don't know). None when off."""
    if not _membership:
        return None
    mask = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    for t in closes.columns:
        added = _membership.get(t)
        if added is not None:
            mask[t] = closes.index >= added
    return mask


def members_on(tickers, day) -> list[str]:
    day = pd.Timestamp(day)
    return [t for t in tickers if _membership.get(t, pd.Timestamp.min) <= day]


def get_universe(kind: str, custom_list, demo: bool = False) -> tuple[list[str], dict, str]:
    """(tickers, known profiles, note) for the chosen universe."""
    if kind == "sp500":
        return sp500(demo)
    return [t.upper() for t in custom_list], {}, ""
