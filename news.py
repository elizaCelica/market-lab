"""
news.py — what the news says, day by day, in numbers a strategy can use.

TWO KINDS OF NEWS DATA

1. The "news gauge": is USA and world news turning bad? Two free files, one download each,
   with daily history back to 1980-1985:
     * USA: the San Francisco Fed's Daily News Sentiment Index. It scores the wording of
       economics-related articles in major US newspapers; higher = friendlier.
     * World: the Geopolitical Risk Index (Caldara & Iacoviello, Federal Reserve economists).
       It counts newspaper articles about wars, terrorism and tensions between countries;
       higher = more worrying.
   Both are posted about once a week, so in real life you'd see each day's number up to a
   week later. The backtest uses the same delay (FED_LAG_DAYS), so it never knows sooner
   than you could have.

2. Sector news (optional, slow): GDELT (gdeltproject.org) scores the tone of world news
   every day. One search per stock-market sector (energy, tech, health care...), USA
   outlets only, keywords in SECTOR_QUERIES (edit them if you like). GDELT throttles hard,
   so this part can take days to fill in; the downloader keeps what it gets and continues
   next time. Until all your sectors are in, News tilt runs on the news gauge alone.
   A day's tone includes articles after the US market closes, so it's used from the next
   trading day.

Tone LEVELS differ a lot (energy news is usually gloomier than tech news), so the strategy
looks at CHANGE: is the news better or worse lately than it usually is?

    python main.py news-download
With Practice data on, made-up data is used instead.
"""
from __future__ import annotations

import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import sec_data   # shares the Practice-data switch

CACHE_DIR = Path(__file__).parent / "data_cache" / "news"
API = "https://api.gdeltproject.org/api/v2/doc/doc"
FIRST_DAY = pd.Timestamp("2017-01-01")     # GDELT's searchable history starts here
SECONDS_BETWEEN_REQUESTS = 10.0     # GDELT asks for 5+; it gets busy, so we leave extra room
BACKOFF_MINUTES = (1, 2, 5, 10, 15)  # waits after "slow down" before giving up for now
HEADERS = {"User-Agent": "MarketLab learning project (personal research; polite, cached downloads)"}

# The 11 standard (GICS) sectors, as named in the S&P 500 list. Keywords: plain words that
# show up in news about that part of the economy. OR'd terms must sit inside ( ), phrases in "".
# GDELT ignores words shorter than 3 letters, so "AI" can't be used.
SECTOR_QUERIES = {
    "Information Technology": '(semiconductor OR software OR "cloud computing" OR "artificial intelligence")',
    "Communication Services": '(telecom OR broadband OR "social media" OR streaming)',
    "Consumer Discretionary": '("consumer spending" OR retailer OR automaker OR "holiday sales")',
    "Consumer Staples": '(grocery OR "food prices" OR "consumer staples" OR beverage)',
    "Health Care": '(pharmaceutical OR biotech OR hospital OR "drug approval")',
    "Financials": '(banking OR "interest rates" OR insurer OR "credit card")',
    "Industrials": '(manufacturing OR airline OR railroad OR "supply chain")',
    "Energy": '("oil prices" OR "natural gas" OR OPEC OR refinery)',
    "Utilities": '("power grid" OR electricity OR "electric utility" OR "utility company")',
    "Real Estate": '("real estate" OR "housing market" OR "commercial property" OR mortgage)',
    "Materials": '(mining OR steelmaker OR chemicals OR copper)',
}
SCOPES = {"usa": " sourcecountry:US"}   # USA outlets only: half the searches of USA + world

# The news gauge: two files from Federal Reserve researchers
FED_DIR = CACHE_DIR / "fed"
FED_LAG_DAYS = 7          # posted weekly: a day's number may take up to a week to appear
FED_SOURCES = {
    "usa": {"label": "USA economic news sentiment (San Francisco Fed)",
            "url": "https://www.frbsf.org/wp-content/uploads/news-sentiment-chart-1.csv",
            "higher_is": "better"},
    "world": {"label": "World geopolitical risk (Caldara & Iacoviello)",
              "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta",
              "higher_is": "worse"},
}

# Sectors for well-known stocks, used when the S&P 500 list (which has every company's sector)
# hasn't been downloaded, and for Practice data.
BUILT_IN_SECTORS = {
    **dict.fromkeys(["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CRM", "ACN", "CSCO", "AMD", "TXN", "INTU",
                     "IBM", "QCOM", "NOW", "AMAT", "ADI", "LRCX"], "Information Technology"),
    **dict.fromkeys(["GOOGL", "GOOG", "META", "NFLX", "DIS", "VZ", "T"], "Communication Services"),
    **dict.fromkeys(["AMZN", "TSLA", "HD", "MCD", "LOW", "BKNG", "NKE", "SBUX", "TJX"], "Consumer Discretionary"),
    **dict.fromkeys(["PG", "COST", "KO", "PEP", "WMT", "PM", "MO", "CL"], "Consumer Staples"),
    **dict.fromkeys(["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "AMGN", "ISRG", "PFE", "ELV", "MDT",
                     "SYK", "GILD", "VRTX", "ZTS", "CI", "BDX"], "Health Care"),
    **dict.fromkeys(["BRK-B", "JPM", "V", "MA", "BAC", "WFC", "SPGI", "GS", "BLK", "MMC", "CB", "SCHW", "C", "CME",
                     "ICE", "MCO"], "Financials"),
    **dict.fromkeys(["CAT", "UNP", "HON", "DE", "ADP", "LMT", "RTX", "NOC", "GD", "BA", "GE", "LHX", "TDG", "HII",
                     "TXT"], "Industrials"),
    **dict.fromkeys(["XOM", "CVX", "EOG", "SLB"], "Energy"),
    **dict.fromkeys(["SO", "DUK"], "Utilities"),
    **dict.fromkeys(["PLD"], "Real Estate"),
    **dict.fromkeys(["LIN", "APD"], "Materials"),
}

_memory: dict = {}
_warnings: list[str] = []


class NewsDataError(ValueError):
    """Something about news data the user can fix (not downloaded yet, no connection...)."""


def warnings() -> list[str]:
    return list(dict.fromkeys(_warnings))


def clear_warnings():
    _warnings.clear()


def topics() -> dict[str, str]:
    return dict(SECTOR_QUERIES)


def _slug(topic: str, scope: str) -> str:
    return f"{topic.lower().replace(' ', '_')}_{scope}"


# ---------------------------------------------------------------- sectors
def sector_of(tickers) -> dict[str, str]:
    """ticker -> sector name, for the tickers we know. Funds (QQQ, GLD...) have no sector."""
    known = dict(BUILT_IN_SECTORS)
    sp = Path(__file__).parent / "data_cache" / "sp500.json"
    if sp.exists() and not sec_data.is_demo():
        try:
            for t, p in json.loads(sp.read_text())["profiles"].items():
                if p.get("sector") in SECTOR_QUERIES:
                    known[t] = p["sector"]
        except (OSError, ValueError, KeyError):
            pass
    return {t: known[t] for t in tickers if t in known}


# ---------------------------------------------------------------- downloading
_last = [0.0]


def _fetch_tone(query: str, start: pd.Timestamp, end: pd.Timestamp, progress=print,
                patient: bool = True) -> list[list]:
    """[[date, tone], ...] from GDELT for one search between two dates."""
    import requests

    params = {"query": query, "mode": "timelinetone", "format": "json",
              "startdatetime": start.strftime("%Y%m%d000000"), "enddatetime": end.strftime("%Y%m%d235959")}
    last_problem = ""
    for attempt in range(len(BACKOFF_MINUTES) + 1):
        wait = SECONDS_BETWEEN_REQUESTS - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(API, params=params, timeout=180, headers=HEADERS)
        except Exception as e:
            resp, last_problem = None, f"couldn't reach GDELT ({e})"
        finally:
            _last[0] = time.time()
        if resp is not None:
            text = resp.text.strip()
            if resp.status_code == 429 or "limit requests" in text.lower():
                last_problem = "GDELT asked us to slow down"
            elif resp.status_code != 200:
                last_problem = f"GDELT returned an error ({resp.status_code})"
            else:
                last_problem = ""
        if last_problem:
            if attempt == len(BACKOFF_MINUTES) or not patient:
                break
            minutes = BACKOFF_MINUTES[attempt]
            progress(f"  {last_problem}; waiting {minutes} minute{'s' if minutes > 1 else ''} and trying again...")
            time.sleep(minutes * 60)
            continue
        if text and not text.startswith("{"):
            raise NewsDataError(f"GDELT didn't accept the search {query!r}: {text[:200]}")
        series = (json.loads(text) if text else {}).get("timeline") or []
        points = series[0].get("data", []) if series else []
        if not points and (end - start).days >= 28:
            # These searches are broad; a month with no articles at all means something is off
            raise NewsDataError(f"GDELT returned no tone data for {query!r} from {start.date()} to {end.date()}. "
                                f"The start of its answer was: {text[:200]!r}")
        out = []
        for p in points:
            d = pd.to_datetime(str(p.get("date", "")).replace("T", "").replace("Z", ""),
                               format="%Y%m%d%H%M%S", errors="coerce")
            if pd.notna(d) and p.get("value") is not None:
                out.append([str(d), float(p["value"])])
        return out
    raise NewsDataError(f"Couldn't get sector news: {last_problem}" +
                        (", even after waiting about half an hour" if patient else "") +
                        ". It continues where it stopped next time; saved data is kept.")


def _chunk_file(topic: str, scope: str, year: int) -> Path:
    return CACHE_DIR / _slug(topic, scope) / f"{year}.json"


def update(years: int = 10, progress=print, patient: bool = True) -> dict:
    """Download (or top up) every GDELT sector search for the last `years` years. Safe to stop and re-run.

    GDELT throttles hard, so each search asks for ALL the years it still needs in ONE request
    (24 requests for a full download instead of 240), then saves the answer split by year.
    If GDELT ever answers a long request with less-than-daily detail, that search falls back
    to one request per year."""
    if sec_data.is_demo():
        return {"requests": 0}
    today = pd.Timestamp.today().normalize()
    first_year = max(FIRST_DAY.year, today.year - years + 1)
    series_jobs = []
    for topic, query in topics().items():
        for scope, suffix in SCOPES.items():
            needed = []
            for year in range(first_year, today.year + 1):
                path = _chunk_file(topic, scope, year)
                if path.exists():
                    saved = pd.Timestamp(path.stat().st_mtime, unit="s")
                    finished = saved > pd.Timestamp(year=year + 1, month=1, day=3)  # saved after the year ended
                    if finished or time.time() - path.stat().st_mtime < 86400 / 2:
                        continue
                needed.append(year)
            if needed:
                series_jobs.append((topic, scope, query + suffix, needed))
    if series_jobs:
        progress(f"Sector news (GDELT): {len(series_jobs)} searches to run, at least {SECONDS_BETWEEN_REQUESTS:.0f} seconds apart. "
                 "GDELT is often busy, so waits are normal.")
    requests_made = 0
    for done, (topic, scope, query, needed) in enumerate(series_jobs, 1):
        start = max(pd.Timestamp(year=needed[0], month=1, day=1), FIRST_DAY)
        end = min(pd.Timestamp(year=needed[-1], month=12, day=31), today)
        points = _fetch_tone(query, start, end, progress, patient)
        requests_made += 1
        step = pd.Series(pd.to_datetime([d for d, _ in points])).diff().median() if len(points) > 2 else None
        if len(needed) > 1 and step is not None and step > pd.Timedelta(days=1):
            progress(f"  ({topic}, {scope}: GDELT sent less than daily detail; getting it one year at a time)")
            by_year = {}
            for year in needed:
                y0 = max(pd.Timestamp(year=year, month=1, day=1), FIRST_DAY)
                y1 = min(pd.Timestamp(year=year, month=12, day=31), today)
                by_year[year] = _fetch_tone(query, y0, y1, progress, patient)
                requests_made += 1
        else:
            by_year = {year: [p for p in points if pd.Timestamp(p[0]).year == year] for year in needed}
        for year, pts in by_year.items():
            path = _chunk_file(topic, scope, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(pts))
        progress(f"  {done} of {len(series_jobs)} done ({topic}, {scope}, {needed[0]}-{needed[-1]})")
    _memory.clear()
    return {"requests": requests_made}


def update_all(years: int = 10, progress=print, patient: bool = True) -> dict:
    """The news gauge files first (quick), then the GDELT sector searches (slow).
    A GDELT failure doesn't lose the gauge: it's already saved by then."""
    fed_update(progress)
    try:
        return update(years, progress, patient)
    except NewsDataError as e:
        _warnings.append(str(e))
        progress(f"Sector news: {e}")
        return {"requests": 0}


def has_data() -> bool:
    """True when News tilt can run: the news gauge is downloaded (sector news is optional)."""
    return sec_data.is_demo() or any(FED_DIR.glob("*.csv"))


# ---------------------------------------------------------------- the news gauge (Fed files)
def _parse_usa(content: bytes) -> pd.Series:
    """SF Fed CSV: 'date,Daily news sentiment' with dates like 01/31/1980."""
    df = pd.read_csv(io.BytesIO(content))
    dates = pd.to_datetime(df.iloc[:, 0], format="%m/%d/%Y", errors="coerce")
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    return pd.Series(values.to_numpy(), index=dates).dropna().sort_index()


def _parse_world(content: bytes) -> pd.Series:
    """Geopolitical risk, Stata file: a date column and the daily index GPRD."""
    df = pd.read_stata(io.BytesIO(content))
    cols = {c.lower(): c for c in df.columns}
    if "date" in cols and pd.api.types.is_datetime64_any_dtype(df[cols["date"]]):
        dates = df[cols["date"]]
    elif "day" in cols:
        dates = pd.to_datetime(df[cols["day"]].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    else:
        dt = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if not dt:
            raise NewsDataError("The geopolitical risk file has no date column; its format may have changed.")
        dates = df[dt[0]]
    value_col = cols.get("gprd") or next((c for c in df.columns if c.upper().startswith("GPRD")
                                         and "MA" not in c.upper()), None)
    if value_col is None:
        raise NewsDataError("The geopolitical risk file has no GPRD column; its format may have changed.")
    values = pd.to_numeric(df[value_col], errors="coerce")
    return pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates)).dropna().sort_index()


PARSERS = {"usa": _parse_usa, "world": _parse_world}


def fed_update(progress=print) -> dict:
    """Download the two news-gauge files (refreshed at most once a day). Returns {key: last date}."""
    import requests

    if sec_data.is_demo():
        return {}
    FED_DIR.mkdir(parents=True, exist_ok=True)
    got = {}
    for key, src in FED_SOURCES.items():
        path = FED_DIR / f"{key}.csv"
        if path.exists() and time.time() - path.stat().st_mtime < 86400:
            continue
        try:
            resp = requests.get(src["url"], timeout=120, headers=HEADERS)
            resp.raise_for_status()
            series = PARSERS[key](resp.content)
            if len(series) < 1000:
                raise NewsDataError(f"only {len(series)} days in the file")
        except Exception as e:
            msg = f"Couldn't update {src['label']}: {e}" + (" (using the saved copy)" if path.exists() else "")
            _warnings.append(msg)
            progress(msg)
            continue
        series.rename("value").to_frame().to_csv(path, index_label="date")
        got[key] = series.index.max()
        progress(f"{src['label']}: {len(series):,} days, through {series.index.max().date()}")
    _memory.clear()
    return got


def fed_series(key: str) -> pd.Series:
    """One gauge series, re-dated to when it could really be seen (FED_LAG_DAYS later)."""
    mkey = ("fed", key)
    if mkey in _memory:
        return _memory[mkey]
    if sec_data.is_demo():
        s = _demo_series(f"fed-{key}", "x")
        if key == "world":
            s = np.exp(s / 2) * 100                  # positive and spiky, like a risk index
    else:
        path = FED_DIR / f"{key}.csv"
        if not path.exists():
            s = pd.Series(dtype=float)
        else:
            df = pd.read_csv(path, parse_dates=["date"])
            s = pd.Series(df["value"].to_numpy(), index=df["date"])
    if len(s):
        s.index = s.index + pd.Timedelta(days=FED_LAG_DAYS)
    _memory[mkey] = s
    return s


def change_z(s: pd.Series, fast: int, slow: int) -> pd.Series:
    """How unusual the recent level is: (average of the last `fast` days - average of the last
    `slow` days) / normal day-to-day spread over `slow` days. +2 = much better/higher than usual."""
    recent = s.rolling(fast, min_periods=fast).mean()
    usual = s.rolling(slow, min_periods=slow).mean()
    spread = s.rolling(slow, min_periods=slow).std().replace(0, np.nan)
    return (recent - usual) / spread


def _on_days(s: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """The latest value known on or before each trading day (never a later one)."""
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def gauge(index: pd.DatetimeIndex, usa_pct: int, fast: int, slow: int) -> pd.Series:
    """The news gauge on each trading day: above 0 = news better than usual, below 0 = worse.
    usa_pct mixes USA economic news sentiment (100) with world geopolitical risk (0)."""
    parts = {}
    usa = fed_series("usa")
    if len(usa):
        parts["usa"] = change_z(_on_days(usa, index), fast, slow)
    world = fed_series("world")
    if len(world):
        # risk: higher is WORSE, so flip the sign; log because the index jumps in big spikes
        parts["world"] = -change_z(_on_days(np.log(world.clip(lower=1e-6)), index), fast, slow)
    if not parts:
        raise NewsDataError("No news data yet. In Terminal, in your market-lab folder, run:  "
                            "python main.py news-download")
    if len(parts) == 1:
        return next(iter(parts.values()))
    w = usa_pct / 100
    return parts["usa"] * w + parts["world"] * (1 - w)


# ---------------------------------------------------------------- sector news (GDELT)
def _raw_series(topic: str, scope: str) -> pd.Series:
    """Tone points for one search, re-dated to when each became usable (end of its period)."""
    key = ("raw", topic, scope)
    if key in _memory:
        return _memory[key]
    folder = CACHE_DIR / _slug(topic, scope)
    points = []
    for f in sorted(folder.glob("*.json")) if folder.exists() else []:
        points += json.loads(f.read_text())
    if not points:
        s = pd.Series(dtype=float)
    else:
        s = pd.Series({pd.Timestamp(d): v for d, v in points}).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        # Each point covers [date, date + step). It's only known once that period is over.
        step = s.index.to_series().diff().median() if len(s) > 2 else pd.Timedelta(days=1)
        step = max(step, pd.Timedelta(days=1)) if pd.notna(step) else pd.Timedelta(days=1)
        s.index = (s.index + step).normalize()
        s = s.groupby(level=0).last()
    _memory[key] = s
    return s


def _demo_series(topic: str, scope: str) -> pd.Series:
    """Made-up daily numbers for Practice data: slow random wandering around a usual level."""
    rng = np.random.default_rng(zlib.crc32(f"{topic}|{scope}".encode()))
    days = pd.date_range("2014-01-01", pd.Timestamp.today().normalize(), freq="D")
    level = rng.uniform(-3, 0)
    drift = np.cumsum(rng.normal(0, 0.03, len(days)))
    s = pd.Series(level + drift - drift.mean() + rng.normal(0, 0.4, len(days)), index=days)
    s.index = s.index + pd.Timedelta(days=1)   # same "known the next day" rule as real data
    return s


def sector_ready(sector: str) -> bool:
    """Has this sector's news been downloaded for every year GDELT covers?"""
    if sec_data.is_demo():
        return True
    folder = CACHE_DIR / _slug(sector, "usa")
    years = range(FIRST_DAY.year, pd.Timestamp.today().year + 1)
    return all((folder / f"{y}.json").exists() for y in years)


def tone(topic: str, index: pd.DatetimeIndex) -> pd.Series:
    """Daily USA news tone for a sector on each trading day in `index`, using only what was known."""
    s = _demo_series(topic, "usa") if sec_data.is_demo() else _raw_series(topic, "usa")
    if not len(s):
        raise NewsDataError(f"No news data for {topic} yet. In Terminal, in your market-lab folder, run:  "
                            "python main.py news-download")
    return _on_days(s, index)


def coverage() -> dict:
    """For the app: how far each part of the news data goes."""
    today = pd.Timestamp.today().normalize()
    if sec_data.is_demo():
        return {"usa": today, "world": today, "sectors_ready": len(SECTOR_QUERIES),
                "sectors_total": len(SECTOR_QUERIES)}
    info = {}
    for key in FED_SOURCES:
        s = fed_series(key)
        if len(s):
            info[key] = s.index.max() - pd.Timedelta(days=FED_LAG_DAYS)
    info["sectors_ready"] = sum(sector_ready(sec) for sec in SECTOR_QUERIES)
    info["sectors_total"] = len(SECTOR_QUERIES)
    return info
