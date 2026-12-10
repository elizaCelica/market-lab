"""
sec_data.py — free, official company data from the SEC (EDGAR).

Every US public company files its financial statements and important news with the
SEC, and the SEC publishes all of it for free at data.sec.gov. We use two parts:

  1. FINANCIALS ("XBRL frames"): one request returns a number (say, net income for
     2023) for EVERY company at once. We get net income, total assets, liabilities
     and shareholders' equity for each year. They feed the Quality signal:
       - return on assets (ROA) = net income / assets: how profitable the company is
       - leverage = liabilities / assets: how much of the company is owed to others
       - stability = how much ROA jumps around from year to year
  2. EARNINGS RELEASE DATES: when a company announces results, it files a form 8-K
     with "Item 2.02, Results of Operations". The filing date ≈ the announcement date.

POINT-IN-TIME (no peeking): a company's 2023 numbers aren't public on Dec 31, 2023.
Annual reports are due 60-90 days after the year ends, so each number is treated as
known only 90 days after its period ends. (One simplification: the SEC serves the
latest version of each number, so rare later corrections are included early.)

THE SEC'S RULES: every request must say who you are (a name and email) in its
"User-Agent". Put yours in my_settings.toml:   [sec]  contact = "Your Name you@example.com"
The SEC also allows at most 10 requests per second; going over gets you blocked for about
10 minutes ("Request Rate Threshold Exceeded"). So this file is deliberately polite:
  * one request at a time, at most 4 per second, even if several app pages run at once
  * only one bulk download at a time (a second one waits, then reuses what the first saved)
  * if the SEC ever says "slow down", it pauses ALL SEC requests for 15 minutes and keeps
    using saved data meanwhile
  * saved data is reused for as long as it can't have changed (see _releases_for)

Everything is saved in data_cache/sec/, so only the first run is slow. To do that first
download in one go, outside the app:   python main.py sec-download
With Practice data on, made-up but realistic-looking data is used instead.
"""
from __future__ import annotations

import json
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from data import _log

CACHE_DIR = Path(__file__).parent / "data_cache" / "sec"
REPORTING_LAG_DAYS = 90       # treat annual numbers as public this long after the period ends
FIRST_YEAR = 2009             # financial data in this format starts around then

_settings = {"contact": "", "demo": False}
_memory = {}                  # results kept for the life of the program, to avoid repeat work


class SecDataError(ValueError):
    """Something about SEC data the user can fix (missing contact, no connection...)."""


def configure(contact: str = "", demo: bool = False):
    """Call once before using SEC data: your contact info, and whether to use practice data."""
    _settings["contact"] = (contact or "").strip()
    _settings["demo"] = bool(demo)


def set_demo(demo: bool):
    _settings["demo"] = bool(demo)


def set_contact(contact: str):
    _settings["contact"] = (contact or "").strip()


def is_demo() -> bool:
    return _settings["demo"]


# ---------------------------------------------------------------- downloading
MIN_SECONDS_BETWEEN_REQUESTS = 0.25          # at most 4 per second (the SEC's limit is 10)
COOLDOWN_MINUTES = 15                         # pause after the SEC says "too many requests"
COOLDOWN_FILE = CACHE_DIR / "cooldown_until.txt"
_last_request = [0.0]
_request_lock = threading.Lock()              # one request at a time, across every page run
_bulk_lock = threading.Lock()                 # one bulk download at a time
_warnings: list[str] = []


def clear_warnings():
    _warnings.clear()


def warnings() -> list[str]:
    """Messages for the app to show (e.g. 'using saved data because the SEC asked us to wait')."""
    return list(dict.fromkeys(_warnings))


def _cooldown_until() -> float:
    try:
        return float(COOLDOWN_FILE.read_text())
    except (OSError, ValueError):
        return 0.0


def cooling_down() -> bool:
    return time.time() < _cooldown_until()


def _start_cooldown():
    COOLDOWN_FILE.parent.mkdir(parents=True, exist_ok=True)
    COOLDOWN_FILE.write_text(str(time.time() + COOLDOWN_MINUTES * 60))


def _cooldown_message() -> str:
    until = time.strftime("%I:%M %p", time.localtime(_cooldown_until()))
    return (f"The SEC asked Market Lab to slow down, so SEC downloads are paused until about {until}. "
            "Saved data is used meanwhile; anything not saved yet will fill in after that.")


def _fresh(path: Path, max_age_days: float) -> bool:
    return path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400


def _get_json(url: str, cache_file: Path | None = None, max_age_days: float = 0, missing_ok: bool = False):
    """Download JSON from the SEC (or reuse a saved copy). cache_file=None means don't save it."""
    if cache_file is not None and _fresh(cache_file, max_age_days):
        return json.loads(cache_file.read_text())
    contact = _settings["contact"]
    if not contact or "@" not in contact:
        raise SecDataError('SEC data needs your contact info. In my_settings.toml, under [sec], set '
                           'contact = "Your Name you@example.com" (the SEC requires it), then Rerun.')
    if cooling_down():
        raise SecDataError(_cooldown_message())
    import requests

    with _request_lock:   # even if two page runs overlap, requests go out one at a time
        wait = MIN_SECONDS_BETWEEN_REQUESTS - (time.time() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(url, timeout=30, headers={"User-Agent": f"MarketLab learning project {contact}"})
        except Exception as e:
            raise SecDataError(f"Couldn't reach the SEC ({e}). Check your internet connection.")
        finally:
            _last_request[0] = time.time()
    if resp.status_code == 404 and missing_ok:
        return None
    if resp.status_code in (403, 429) or "Request Rate Threshold" in getattr(resp, "text", "")[:2000]:
        _start_cooldown()
        raise SecDataError(_cooldown_message())
    if resp.status_code != 200:
        raise SecDataError(f"The SEC returned an error ({resp.status_code}) for {url}.")
    data = resp.json()
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
    return data


def cik_map() -> dict[str, int]:
    """Ticker -> the SEC's company number (CIK)."""
    if "cik_map" not in _memory:
        path = CACHE_DIR / "company_tickers.json"
        try:
            raw = _get_json("https://www.sec.gov/files/company_tickers.json", path, 30)
        except SecDataError:
            if not path.exists():
                raise
            raw = json.loads(path.read_text())   # an older saved copy is fine: tickers rarely change
        _memory["cik_map"] = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in raw.values()}
    return _memory["cik_map"]


# ---------------------------------------------------------------- financials (Quality)
FRAMES = {  # our name: (SEC tag, period suffix). "Q4I" = value on the last day of the year.
    "net_income": ("NetIncomeLoss", ""),
    "assets": ("Assets", "Q4I"),
    "liabilities": ("Liabilities", "Q4I"),
    "equity": ("StockholdersEquity", "Q4I"),
}


def _annual_facts() -> pd.DataFrame:
    """One row per company per year: cik, year, end (period end date), and the four numbers."""
    with _bulk_lock:   # if another page run is already downloading, wait for it and reuse its work
        return _annual_facts_locked()


def _annual_facts_locked() -> pd.DataFrame:
    if "facts" in _memory:
        return _memory["facts"]
    this_year = pd.Timestamp.today().year
    rows = {}
    for year in range(FIRST_YEAR, this_year + 1):
        for name, (tag, suffix) in FRAMES.items():
            age = 30 if year < this_year - 1 else 7       # recent years change as companies file
            slim = CACHE_DIR / "frames" / f"{tag}_CY{year}{suffix}.json"
            if _fresh(slim, age) or (slim.exists() and cooling_down()):
                items = json.loads(slim.read_text())
            else:
                try:
                    data = _get_json(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/CY{year}{suffix}.json",
                                     missing_ok=True)
                except SecDataError as e:
                    if not slim.exists():
                        raise
                    _warnings.append(str(e))
                    items = json.loads(slim.read_text())
                    for cik, end, val in items:
                        row = rows.setdefault((cik, year), {"cik": cik, "year": year, "end": end})
                        row[name] = val
                        row["end"] = max(row["end"], end)
                    continue
                # keep only what we use: ~100x smaller than the full file
                items = [[d["cik"], d["end"], d["val"]] for d in (data or {}).get("data", [])]
                slim.parent.mkdir(parents=True, exist_ok=True)
                slim.write_text(json.dumps(items))
            for cik, end, val in items:
                row = rows.setdefault((cik, year), {"cik": cik, "year": year, "end": end})
                row[name] = val
                row["end"] = max(row["end"], end)
        _log(f"SEC financials: {year} done")
    facts = pd.DataFrame(list(rows.values()), columns=["cik", "year", "end", *FRAMES])
    facts["end"] = pd.to_datetime(facts["end"])
    _memory["facts"] = facts
    return facts


def _demo_facts(tickers) -> pd.DataFrame:
    """Made-up yearly numbers: each company gets its own typical profitability and debt level."""
    rows = []
    for i, t in enumerate(tickers):
        rng = np.random.default_rng(zlib.crc32(t.encode()) + 7)
        base_roa, lev = rng.normal(0.06, 0.05), rng.uniform(0.25, 0.85)
        wobble = rng.uniform(0.005, 0.05)
        for year in range(2012, pd.Timestamp.today().year):
            assets = 1e9 * rng.uniform(1, 50)
            rows.append({"cik": i, "ticker": t, "year": year, "end": pd.Timestamp(f"{year}-12-31"),
                         "net_income": assets * (base_roa + rng.normal(0, wobble)), "assets": assets,
                         "liabilities": assets * lev, "equity": assets * (1 - lev)})
    return pd.DataFrame(rows)


def fundamentals(tickers, index: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Daily, point-in-time tables (rows = trading days, columns = tickers):
    "roa", "leverage" and "roa_stability" (lower = steadier). NaN where unknown."""
    key = ("fund", tuple(tickers), index[0], index[-1], len(index), _settings["demo"])
    if key in _memory:
        return _memory[key]
    if _settings["demo"]:
        facts = _demo_facts(tickers)
    else:
        ciks = cik_map()
        facts = _annual_facts()
        by_cik = {c: t for t, c in ciks.items() if t in set(tickers)}
        facts = facts[facts["cik"].isin(by_cik)].copy()
        facts["ticker"] = facts["cik"].map(by_cik)

    facts = facts.copy()
    for col in FRAMES:                      # a number the SEC had nothing for counts as missing
        if col not in facts:
            facts[col] = np.nan
    facts["known_from"] = facts["end"] + pd.Timedelta(days=REPORTING_LAG_DAYS)
    facts["roa"] = facts["net_income"] / facts["assets"]
    liabilities = facts["liabilities"].fillna(facts["assets"] - facts["equity"])
    facts["leverage"] = liabilities / facts["assets"]

    out = {name: pd.DataFrame(index=index, columns=list(tickers), dtype=float)
           for name in ("roa", "leverage", "roa_stability")}
    for t, g in facts.groupby("ticker"):
        g = g.sort_values("year")
        g["roa_stability"] = g["roa"].rolling(5, min_periods=3).std()
        for name in out:
            s = g.set_index("known_from")[name].dropna()
            s = s[~s.index.duplicated(keep="last")]
            if s.empty:
                continue
            # Step function: each value applies from the day it became known, until the next one.
            # limit: forget numbers more than ~2 years old (the company may have stopped reporting)
            out[name][t] = s.reindex(index.union(s.index)).ffill().reindex(index).ffill(limit=500)
    _memory[key] = out
    return out


# ---------------------------------------------------------------- latest balance sheet (credit model)
LATEST_FIELDS = {   # our name: (taxonomy, tag, unit)
    "shares": ("us-gaap", "CommonStockSharesOutstanding", "shares"),
    "shares_cover": ("dei", "EntityCommonStockSharesOutstanding", "shares"),
    "liabilities": ("us-gaap", "Liabilities", "USD"),
    "liabilities_current": ("us-gaap", "LiabilitiesCurrent", "USD"),
    "assets": ("us-gaap", "Assets", "USD"),
    "equity": ("us-gaap", "StockholdersEquity", "USD"),
}


def _recent_quarters(today: pd.Timestamp, count: int) -> list[str]:
    """Frame names for the last `count` calendar quarters, newest first: CY2026Q3I, CY2026Q2I..."""
    q = pd.Period(today, "Q")
    return [f"CY{p.year}Q{p.quarter}I" for p in (q - i for i in range(count))]


def _frame(taxonomy: str, tag: str, unit: str, period: str, max_age_days: float) -> list:
    """One SEC "frame": every company's value for one tag on one date, slimmed to
    [cik, end, value] rows and saved. [] if the SEC has no such frame (yet)."""
    slim = CACHE_DIR / "frames" / f"{taxonomy}_{tag}_{unit}_{period}.json"
    if _fresh(slim, max_age_days) or (slim.exists() and cooling_down()):
        return json.loads(slim.read_text())
    try:
        data = _get_json(f"https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json",
                         missing_ok=True)
    except SecDataError as e:
        if not slim.exists():
            raise
        _warnings.append(str(e))
        return json.loads(slim.read_text())
    items = [[d["cik"], d["end"], d["val"]] for d in (data or {}).get("data", [])]
    slim.parent.mkdir(parents=True, exist_ok=True)
    slim.write_text(json.dumps(items))
    return items


def latest_balance_sheet(tickers, quarters: int = 6) -> pd.DataFrame:
    """For each ticker, the most recent reported value of each LATEST_FIELDS item (looking back
    `quarters` calendar quarters), with the date it refers to. Columns: shares, liabilities,
    liabilities_current, assets, equity, and <field>_date. NaN where a company didn't report it."""
    key = ("latest", tuple(tickers), quarters, _settings["demo"])
    if key in _memory:
        return _memory[key]
    if _settings["demo"]:
        facts = _demo_facts(tickers)
        last = facts.sort_values("year").groupby("ticker").tail(1).set_index("ticker")
        out = last[["liabilities", "assets", "equity"]].copy()
        out["liabilities_current"] = out["liabilities"] * 0.4
        out["shares"] = np.nan          # credit.py derives a made-up share count in demo mode
        for c in ("liabilities", "assets", "equity", "shares", "liabilities_current"):
            out[f"{c}_date"] = last["end"]
        _memory[key] = out.reindex(list(tickers))
        return _memory[key]

    ciks = cik_map()
    wanted = {ciks[t]: t for t in tickers if t in ciks}
    periods = _recent_quarters(pd.Timestamp.today(), quarters)
    best: dict[tuple[str, str], tuple[str, float]] = {}
    for name, (taxonomy, tag, unit) in LATEST_FIELDS.items():
        for i, period in enumerate(periods):
            for cik, end, val in _frame(taxonomy, tag, unit, period, 7 if i < 2 else 30):
                t = wanted.get(cik)
                if t is not None and ((t, name) not in best or end > best[(t, name)][0]):
                    best[(t, name)] = (end, val)
        _log(f"SEC balance sheets: {name} done")
    rows = {}
    for (t, name), (end, val) in best.items():
        rows.setdefault(t, {})[name] = val
        rows[t][f"{name}_date"] = pd.Timestamp(end)
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(list(tickers))
    for name in LATEST_FIELDS:
        if name not in out:
            out[name] = np.nan
            out[f"{name}_date"] = pd.NaT
    # Prefer the balance-sheet share count. The cover-page count is the fallback: it's newer,
    # but companies with several share classes (GOOGL, BRK-B...) report each class separately.
    use_cover = out["shares"].isna()
    out.loc[use_cover, "shares"] = out.loc[use_cover, "shares_cover"]
    out.loc[use_cover, "shares_date"] = out.loc[use_cover, "shares_cover_date"]
    out = out.drop(columns=["shares_cover", "shares_cover_date"])
    _memory[key] = out
    return out


# ---------------------------------------------------------------- earnings release dates
def _releases_for(cik: int, need_from: pd.Timestamp) -> list[str]:
    """Filing dates of a company's 8-K earnings releases (Item 2.02), going back to at least `need_from`.

    Saved copies are reused unless something could actually have changed:
      * younger than 7 days: always reused
      * older, but the company's last release was under ~80 days ago: reused for up to 30 days,
        because companies report about every 91 days, so nothing new can have appeared yet
    This spreads refreshes out over the quarter instead of all companies expiring at once.
    """
    cache = CACHE_DIR / "releases" / f"{cik}.json"
    saved = None
    if cache.exists():
        saved = json.loads(cache.read_text())
        if isinstance(saved, list):   # format from an earlier version: just the dates
            saved = {"dates": saved, "covered_from": "2000-01-01"}
        age_days = (time.time() - cache.stat().st_mtime) / 86400
        last = pd.Timestamp(saved["dates"][-1]) if saved["dates"] else None
        nothing_new_yet = last is not None and (pd.Timestamp.today() - last).days < 80
        covers = pd.Timestamp(saved["covered_from"]) <= need_from
        if covers and (age_days < 7 or (nothing_new_yet and age_days < 30)):
            return saved["dates"]
        if cooling_down():
            _warnings.append(_cooldown_message())
            return saved["dates"]

    try:
        sub = _get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        pages = [sub["filings"]["recent"]]
        recent_dates = pages[0].get("filingDate", [])
        covered_from = min(recent_dates) if recent_dates else "2000-01-01"
        older = sub["filings"].get("files", [])
        # Fetch one older page ONLY if the test period starts before what "recent" covers
        if older and recent_dates and pd.Timestamp(covered_from) > need_from:
            extra = _get_json(f"https://data.sec.gov/submissions/{older[0]['name']}")
            if extra:
                pages.append(extra)
                covered_from = min(extra.get("filingDate", [covered_from]) + [covered_from])
    except SecDataError as e:
        if saved is not None:          # use what we have rather than failing
            _warnings.append(str(e))
            return saved["dates"]
        raise
    dates = set()
    for page in pages:
        for form, items, date in zip(page.get("form", []), page.get("items", []), page.get("filingDate", [])):
            if form in ("8-K", "8-K/A") and "2.02" in str(items):
                dates.add(date)
    dates = sorted(dates)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"dates": dates, "covered_from": covered_from}))
    return dates


def _demo_releases(tickers, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    out = {}
    for t in tickers:
        rng = np.random.default_rng(zlib.crc32(t.encode()) + 11)
        d = start + pd.Timedelta(days=int(rng.integers(0, 91)))
        dates = []
        while d <= end:
            dates.append(d)
            d += pd.Timedelta(days=int(rng.integers(84, 98)))   # roughly every quarter
        out[t] = dates
    return out


def release_dates(tickers, start=None, end=None) -> dict[str, list[pd.Timestamp]]:
    """{ticker: sorted list of earnings-release dates}. Tickers without SEC filings (funds) get []."""
    start = pd.Timestamp(start or "2010-01-01")
    end = pd.Timestamp(end or pd.Timestamp.today())
    key = ("rel", tuple(tickers), start, end, _settings["demo"])
    if key in _memory:
        return _memory[key]
    if _settings["demo"]:
        out = _demo_releases(tickers, start, end)
    else:
        with _bulk_lock:   # one bulk download at a time; a second page run waits, then reuses the saved files
            if key in _memory:
                return _memory[key]
            ciks = cik_map()
            out = {}
            todo = [t for t in tickers if t in ciks]
            missing = []
            for i, t in enumerate(todo):
                try:
                    out[t] = [pd.Timestamp(d) for d in _releases_for(ciks[t], start)]
                except SecDataError as e:   # e.g. paused by the SEC and nothing saved for this company yet
                    _warnings.append(str(e))
                    missing.append(t)
                    out[t] = []
                if (i + 1) % 50 == 0:
                    _log(f"SEC earnings dates: {i + 1} of {len(todo)} companies")
            if missing:
                _warnings.append(f"No earnings dates yet for {len(missing)} companies; they'll fill in on a later run.")
                return out           # don't keep a partial answer in memory, so the next run retries
            for t in tickers:
                out.setdefault(t, [])
    _memory[key] = out
    return out
