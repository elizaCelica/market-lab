"""
reddit.py — what r/wallstreetbets was talking about, day by day.

WHERE THE DATA COMES FROM
Tradestie (tradestie.com) publishes, for each trading day, the 50 tickers most discussed on
r/wallstreetbets, with:
    no_of_comments   how many comments mentioned it that day
    sentiment        "Bullish" or "Bearish"
    sentiment_score  how positive the wording was (above 0 = bullish)
Free, no key needed (20 requests a minute). An optional free key raises that to 200 a minute:
put  TRADESTIE_API_KEY=your_key  in the .env file. Tradestie asks to be credited:
data from tradestie.com.

TWO TRAPS THIS FILE GUARDS AGAINST
1. Asking for a date the service doesn't have can quietly return TODAY's list instead.
   Using that in a backtest would leak the future. So every historical day is compared
   with today's list; an exact copy is thrown out as "not really that day".
2. A day's numbers include chatter after the market closes, so they're used from the NEXT
   trading day (same rule as the news data).

    python main.py reddit-download
Saved in data_cache/reddit/, one file per month. Past months never change.
"""
from __future__ import annotations

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import sec_data   # shares the Practice-data switch

API = "https://tradestie.com/api/v1/apps/reddit"
CACHE_DIR = Path(__file__).parent / "data_cache" / "reddit"
FIRST_YEAR_TO_TRY = 2018
SECONDS_BETWEEN_REQUESTS = 3.2       # anonymous limit: 20 a minute
SECONDS_WITH_KEY = 0.4               # free key: 200 a minute
HEADERS = {"User-Agent": "MarketLab learning project (personal research; polite, cached downloads)"}

_memory: dict = {}
_last = [0.0]


class RedditDataError(ValueError):
    """Something about the Reddit data the user can fix (not downloaded yet, no connection...)."""


def _key() -> str:
    key = os.environ.get("TRADESTIE_API_KEY", "")
    env = Path(__file__).parent / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("TRADESTIE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


# ---------------------------------------------------------------- downloading
def _fetch(day: pd.Timestamp | None) -> list[dict]:
    """The top-50 list for one day (or the latest, if day is None)."""
    import requests

    key = _key()
    gap = SECONDS_WITH_KEY if key else SECONDS_BETWEEN_REQUESTS
    params = {"date": day.strftime("%Y-%m-%d")} if day is not None else {}
    headers = dict(HEADERS, **({"X-Api-Key": key} if key else {}))
    for attempt in range(4):
        wait = gap - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(API, params=params, headers=headers, timeout=60)
        except Exception as e:
            raise RedditDataError(f"Couldn't reach tradestie.com ({e}). Check your internet connection.")
        finally:
            _last[0] = time.time()
        if resp.status_code == 429:
            time.sleep(30 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise RedditDataError(f"tradestie.com returned an error ({resp.status_code}).")
        data = resp.json()
        if not isinstance(data, list):
            raise RedditDataError(f"tradestie.com answered in an unexpected format: {str(data)[:200]}")
        return [{"ticker": str(r.get("ticker", "")).upper().replace(".", "-"),
                 "comments": int(r.get("no_of_comments") or 0),
                 "score": float(r.get("sentiment_score") or 0.0),
                 "bullish": str(r.get("sentiment", "")).lower().startswith("bull")}
                for r in data if r.get("ticker")]
    raise RedditDataError("tradestie.com kept saying 'too many requests'. Try again in a while; saved days are kept.")


def _signature(rows: list[dict]) -> tuple:
    return tuple(sorted((r["ticker"], r["comments"]) for r in rows))


def _month_file(day: pd.Timestamp) -> Path:
    return CACHE_DIR / f"{day:%Y-%m}.json"


def _load_month(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _earliest_start(latest_sig: tuple, progress) -> pd.Timestamp | None:
    """Roughly where real history begins: check one day per quarter, oldest first, and start a
    quarter before the first one with real (not defaulted-to-today) data."""
    today = pd.Timestamp.today().normalize()
    for year in range(FIRST_YEAR_TO_TRY, today.year + 1):
        found = False
        for month in (2, 5, 8, 11):
            probe = pd.Timestamp(year=year, month=month, day=15) + pd.offsets.BDay(0)   # a weekday
            if probe >= today - pd.Timedelta(days=7):
                break
            rows = _fetch(probe)
            if rows and _signature(rows) != latest_sig:
                found = True
                break
        progress(f"  checking {year}: {'data found' if found else 'no data'}")
        if found:
            return (probe - pd.Timedelta(days=92)).normalize()
    return None


def update(progress=print) -> dict:
    """Download every trading day not saved yet. Safe to stop and re-run."""
    if sec_data.is_demo():
        return {"days": 0}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    latest = _fetch(None)
    latest_sig = _signature(latest)
    if "start" not in meta:
        progress("Finding how far back the history goes (a few checks per year)...")
        start = _earliest_start(latest_sig, progress)
        if start is None:
            raise RedditDataError("tradestie.com didn't return any history. Try again later.")
        meta["start"] = str(start.date())
        meta_path.write_text(json.dumps(meta))
    today = pd.Timestamp.today().normalize()
    days = pd.bdate_range(meta["start"], today - pd.Timedelta(days=1))
    todo = [d for d in days if str(d.date()) not in _load_month(_month_file(d))]
    key = _key()
    per = SECONDS_WITH_KEY if key else SECONDS_BETWEEN_REQUESTS
    progress(f"{len(todo)} days to download (about {len(todo) * per / 60:.0f} minutes"
             f"{'' if key else '; a free tradestie.com key in .env makes it ~8x faster'}).")
    by_month: dict[Path, dict] = {}
    added = 0

    def save():
        for path, content in by_month.items():
            merged = {**_load_month(path), **content}
            path.write_text(json.dumps(merged))
        by_month.clear()
        _memory.clear()

    try:
        for i, day in enumerate(todo, 1):
            rows = _fetch(day)
            recent = (today - day).days <= 4
            if rows and _signature(rows) == latest_sig and not recent:
                rows = None                      # today's list handed back for an old date: not real
            by_month.setdefault(_month_file(day), {})[str(day.date())] = rows
            added += rows is not None and len(rows) > 0
            if i % 50 == 0:
                save()
                progress(f"  {i} of {len(todo)} days done ({day.date()})")
    finally:
        save()
    return {"days": added}


# ---------------------------------------------------------------- using the data
def history() -> pd.DataFrame:
    """Every saved day: columns date, ticker, comments, score, bullish (one row per ticker per day)."""
    if sec_data.is_demo():
        return _demo_history()
    files = sorted(CACHE_DIR.glob("????-??.json")) if CACHE_DIR.exists() else []
    stamp = tuple((f.name, f.stat().st_mtime) for f in files)
    if _memory.get("stamp") == stamp:
        return _memory["history"]
    rows = []
    for f in files:
        for day, items in json.loads(f.read_text()).items():
            for r in items or []:
                rows.append({"date": day, **r})
    if not rows:
        raise RedditDataError("No Reddit data yet. In Terminal, in your market-lab folder, run:  "
                              "python main.py reddit-download")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    _memory.update(stamp=stamp, history=df)
    return df


def has_data() -> bool:
    return sec_data.is_demo() or any(CACHE_DIR.glob("????-??.json"))


def coverage() -> dict:
    try:
        df = history()
    except RedditDataError:
        return {}
    return {"first": df["date"].min(), "last": df["date"].max(), "days": df["date"].nunique(),
            "tickers": df["ticker"].nunique()}


def tables(index: pd.DatetimeIndex, columns) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(comments, score) on each trading day for each stock, using only what was known by then:
    a day's numbers count from the next trading day. Missing = 0 comments, unknown score."""
    df = history()
    df = df[df["ticker"].isin(list(columns))]
    comments = df.pivot_table(index="date", columns="ticker", values="comments", aggfunc="sum")
    score = df.pivot_table(index="date", columns="ticker", values="score", aggfunc="mean")
    # first trading day strictly after each data day
    pos = np.searchsorted(index.values, comments.index.values.astype("datetime64[ns]"), side="right")
    ok = pos < len(index)
    def place(t):
        t = t[ok]
        t.index = index[pos[ok]]
        return t.groupby(level=0).last().reindex(index=index, columns=list(columns))
    return place(comments).fillna(0.0), place(score)


def _demo_history() -> pd.DataFrame:
    """Made-up chatter for Practice data: random popular stocks, random moods, no real edge."""
    if "demo" not in _memory:
        import strategies
        import universe

        rng = np.random.default_rng(zlib.crc32(b"reddit"))
        names = sorted(set(universe.FALLBACK) | set(strategies.UNIVERSE))
        days = pd.bdate_range("2014-01-01", pd.Timestamp.today().normalize())
        popularity = rng.pareto(1.5, len(names)) + 0.1
        rows = []
        for day in days:
            picks = rng.choice(len(names), size=min(25, len(names)), replace=False,
                               p=popularity / popularity.sum())
            for k in picks:
                score = float(rng.normal(0.05, 0.15))
                rows.append((day, names[k], int(rng.integers(5, 400)), score, score > 0))
        _memory["demo"] = pd.DataFrame(rows, columns=["date", "ticker", "comments", "score", "bullish"])
    return _memory["demo"]
