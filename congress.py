"""
congress.py — stock trades disclosed by members of the US House of Representatives.

WHERE THE DATA COMES FROM
Under the STOCK Act (2012), members of Congress must publicly report their stock trades
within 45 days, on a "Periodic Transaction Report" (PTR). The Clerk of the House publishes
them for free, with no account or key:
  1. A yearly index:  disclosures-clerk.house.gov/public_disc/financial-pdfs/<YEAR>FD.zip
     Every filing that year: who, which kind ("P" = a PTR), the FILING DATE, and a document ID.
  2. Each PTR as a PDF:  .../public_disc/ptr-pdfs/<YEAR>/<DocID>.pdf
     We read the text out of each PDF and pick out the stock rows, which look like:
        Apple Inc. - Common Stock (AAPL) [ST]  P  01/15/2024  01/22/2024  $1,001 - $15,000
        Walt Disney Company (DIS) S 01/4/2016 01/4/2016 $15,001 - $50,000      (older filings: no [ST])
     ticker, P = purchase / S = sale, trade date, notification date, amount range.
  Paper filings (document IDs starting with 8 or 9) are scanned pictures with no text to
  read, so they're skipped without downloading (and counted, so you can see how many). The Senate's system blocks automated downloads,
  so this is House only.

NO PEEKING
The trade date is when they traded; the FILING date is when the public could know. A copy
strategy can only act on what's public, so every trade counts from the trading day AFTER
its filing date (a filing posted late in the day can't be acted on at that day's close).

POLITENESS
One request at a time, about 2 per second, and everything is saved in data_cache/congress/.
Past years never change, so they're downloaded once. The first download of ~10 years is
many thousands of small PDFs and takes a while (an hour or two). It's safe to stop and
re-run: it picks up where it left off.
    python main.py congress-download            (or --years 5 for a quicker start)
With Practice data on, made-up trades are used instead.
"""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import sec_data   # shares the Practice-data switch

CACHE_DIR = Path(__file__).parent / "data_cache" / "congress"
TRADES_FILE = CACHE_DIR / "trades.csv"               # House
SENATE_TRADES_FILE = CACHE_DIR / "senate_trades.csv"  # Senate (written by senate.py)
STATUS_FILE = CACHE_DIR / "status.json"
SAMPLE_FILE = CACHE_DIR / "unreadable_example.txt"   # one filing's text, saved if its stock rows couldn't be read
INDEX_URL = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.zip"
PTR_URL = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc}.pdf"
FIRST_YEAR = 2014                 # electronic PTRs (with readable text) are common from about here
SECONDS_BETWEEN_REQUESTS = 0.5
HEADERS = {"User-Agent": "MarketLab learning project (personal research; polite, cached downloads)"}
TRADE_COLUMNS = ["doc", "member", "filed", "traded", "ticker", "action", "amount_low", "amount_high"]

_memory: dict = {}
_warnings: list[str] = []


class CongressDataError(ValueError):
    """Something about the Congress data the user can fix (not downloaded yet, no connection...)."""


def warnings() -> list[str]:
    return list(dict.fromkeys(_warnings))


def clear_warnings():
    _warnings.clear()


# ---------------------------------------------------------------- reading a PTR
# A stock row: "(TICKER) [ST]" then the transaction type, two dates and an amount range.
# Whitespace (including line breaks) is squeezed to single spaces first.
PARSER_VERSION = 2   # bump when the reader improves, so filings it couldn't read get another try
ROW = re.compile(
    r"\(([A-Z][A-Z0-9.\-]{0,7})\)\s*(?:\[([A-Z]{2})\]\s*)?"   # ticker, then (since ~2018) a type code: [ST] = stock
    r"(P|S\s*\(partial\)|S|E)\s+"                          # P purchase, S sale, E exchange
    r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}/\d{1,2}/\d{4})\s+"  # trade date, notification date
    r"(?:Over\s+)?\$([\d,]+)(?:\s*-\s*\$([\d,]+))?"       # amount range, e.g. $1,001 - $15,000
)
ACTIONS = {"P": "buy", "S": "sell", "E": "exchange"}


def parse_ptr_text(text: str) -> list[dict]:
    """The stock trades in one PTR's text: [{ticker, action, traded, amount_low, amount_high}]."""
    flat = re.sub(r"\s+", " ", (text or "").replace("\x00", ""))
    rows = []
    for m in ROW.finditer(flat):
        ticker, code, kind, traded, _, low, high = m.groups()
        if code not in (None, "ST"):      # [OP] options, [GS] government bonds, [CS] corporate bonds...: skip
            continue
        low_n = int(low.replace(",", ""))
        rows.append({
            "ticker": ticker.replace(".", "-"),     # BRK.B -> BRK-B, the way Yahoo writes it
            "action": ACTIONS[kind[0]],
            "traded": pd.to_datetime(traded, format="%m/%d/%Y", errors="coerce"),
            "amount_low": low_n,
            "amount_high": int(high.replace(",", "")) if high else low_n,
        })
    return rows


def _pdf_text(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise CongressDataError("Reading the House PDFs needs the pypdf package. In Terminal, in your "
                                "market-lab folder:  pip install pypdf   (then run the download again).")
    reader = PdfReader(io.BytesIO(content))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


# ---------------------------------------------------------------- downloading
_last = [0.0]


def _get(url: str):
    import requests

    wait = SECONDS_BETWEEN_REQUESTS - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    try:
        resp = requests.get(url, timeout=60, headers=HEADERS)
    except Exception as e:
        raise CongressDataError(f"Couldn't reach the House disclosure site ({e}). Check your internet connection.")
    finally:
        _last[0] = time.time()
    if resp.status_code in (403, 429):
        raise CongressDataError("The House disclosure site asked us to slow down. Wait an hour, then run the "
                                "download again; it continues where it stopped.")
    return resp


def _index(year: int) -> list[dict]:
    """Every PTR filed in `year`: [{doc, member, state, filed}]. Recent years are refreshed daily."""
    path = CACHE_DIR / f"index_{year}.json"
    this_year = pd.Timestamp.today().year
    max_age = 1 if year >= this_year - 1 else 3650
    if path.exists() and time.time() - path.stat().st_mtime < max_age * 86400:
        return json.loads(path.read_text())
    resp = _get(INDEX_URL.format(year=year))
    if resp.status_code == 404:
        return []
    if resp.status_code != 200:
        if path.exists():
            return json.loads(path.read_text())
        raise CongressDataError(f"The House site returned an error ({resp.status_code}) for the {year} index.")
    filings = _parse_index_zip(resp.content, year)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(filings))
    return filings


def _parse_index_zip(content: bytes, year: int) -> list[dict]:
    """The yearly zip holds <YEAR>FD.xml: one <Member> per filing. Keep only PTRs (FilingType P)."""
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(io.BytesIO(content)) as z:
        name = next((n for n in z.namelist() if n.lower().endswith(".xml")), None)
        if name is None:
            raise CongressDataError(f"The {year} House index had no XML file in it; the format may have changed.")
        root = ET.fromstring(z.read(name))
    filings = []
    for member in root:
        f = {child.tag: (child.text or "").strip() for child in member}
        if f.get("FilingType", "").upper() != "P" or not f.get("DocID"):
            continue
        filed = pd.to_datetime(f.get("FilingDate", ""), errors="coerce")
        if pd.isna(filed):
            continue
        filings.append({"doc": f["DocID"], "year": int(f.get("Year") or year),
                        "member": " ".join(x for x in (f.get("First"), f.get("Last")) if x),
                        "state": f.get("StateDst", ""), "filed": str(filed.date())})
    return filings


def _load_status() -> dict:
    return json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}


def update(years: int = 10, progress=print) -> dict:
    """Download (or top up) the House PTRs for the last `years` years. Safe to stop and re-run."""
    if sec_data.is_demo():
        return {"new_trades": 0}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    this_year = pd.Timestamp.today().year
    status = _load_status()
    new_rows: list[dict] = []
    todo_total = 0

    def save():
        if new_rows:
            df = pd.DataFrame(new_rows, columns=TRADE_COLUMNS)
            df.to_csv(TRADES_FILE, mode="a", header=not TRADES_FILE.exists(), index=False)
            new_rows.clear()
        STATUS_FILE.write_text(json.dumps(status))
        _memory.clear()

    added = 0
    try:
        for year in range(max(FIRST_YEAR, this_year - years + 1), this_year + 1):
            filings = _index(year)
            done_marks = ("ok", "paper", f"no_text:v{PARSER_VERSION}")
            for f in filings:
                if f["doc"][:1] in "89":
                    status[f["doc"]] = "paper"     # scanned paper filing: no text to read
            todo = [f for f in filings if not str(status.get(f["doc"], "")).startswith(done_marks)]
            todo_total += len(todo)
            progress(f"{year}: {len(filings)} PTR filings, {len(todo)} still to read")
            for i, f in enumerate(todo, 1):
                resp = _get(PTR_URL.format(year=f["year"], doc=f["doc"]))
                if resp.status_code != 200:
                    status[f["doc"]] = f"error:{resp.status_code}"
                    continue
                try:
                    text = _pdf_text(resp.content)
                    rows = parse_ptr_text(text)
                except CongressDataError:
                    raise
                except Exception as e:   # a damaged PDF shouldn't stop the whole download
                    status[f["doc"]] = f"error:{type(e).__name__}"
                    continue
                if not rows:
                    status[f["doc"]] = f"no_text:v{PARSER_VERSION}"   # no stock rows (bonds/funds only, or unreadable)
                    looks_like_trades = re.search(r"\(([A-Z]{1,5})\).{0,40}\d{1,2}/\d{1,2}/\d{4}", text or "", re.S)
                    if looks_like_trades and not SAMPLE_FILE.exists():
                        SAMPLE_FILE.write_text(text)   # seems to have trades we couldn't read: kept for fixing ROW
                    read_so_far = sum(1 for v in status.values() if str(v).startswith("ok"))
                    if read_so_far == 0 and sum(1 for v in status.values() if str(v).startswith("no_text")) == 40:
                        progress("  Warning: none of the first 40 filings had stock rows this program could read. "
                                 f"If this keeps up, the PDF layout may have changed; see {SAMPLE_FILE.name} in "
                                 "data_cache/congress/.")
                    continue
                for r in rows:
                    new_rows.append({"doc": f["doc"], "member": f["member"], "filed": f["filed"],
                                     "traded": r["traded"].date() if pd.notna(r["traded"]) else "",
                                     "ticker": r["ticker"], "action": r["action"],
                                     "amount_low": r["amount_low"], "amount_high": r["amount_high"]})
                added += len(rows)
                status[f["doc"]] = f"ok:{len(rows)}"
                if i % 50 == 0:
                    save()
                    progress(f"  {year}: read {i} of {len(todo)} ({added} stock trades found so far)")
    finally:
        save()   # keep everything read so far, even after Ctrl+C or an error
    return {"new_trades": added, "filings_read": todo_total}


# ---------------------------------------------------------------- using the data
def trades() -> pd.DataFrame:
    """All saved stock trades, one row each (duplicates from amended filings removed)."""
    if sec_data.is_demo():
        return _demo_trades()
    files = {"house": TRADES_FILE, "senate": SENATE_TRADES_FILE}
    present = {k: f for k, f in files.items() if f.exists()}
    if not present:
        raise CongressDataError("No Congress trade data yet. In Terminal, in your market-lab folder, run:  "
                                "python main.py congress-download   (once; it takes a while the first time).")
    stamp = tuple((k, f.stat().st_mtime) for k, f in present.items())
    if _memory.get("stamp") != stamp:
        df = pd.concat([pd.read_csv(f, dtype={"doc": str}).assign(chamber=k) for k, f in present.items()],
                       ignore_index=True)
        df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
        df["traded"] = pd.to_datetime(df["traded"], errors="coerce")
        df = df.dropna(subset=["filed", "ticker"])
        # An amended filing repeats the original's rows: keep the first time each trade was public
        df = (df.sort_values("filed")
                .drop_duplicates(["member", "ticker", "traded", "action", "amount_low"], keep="first"))
        _memory.update(stamp=stamp, trades=df.reset_index(drop=True))
    return _memory["trades"]


def coverage() -> dict:
    """A short summary for the app: how much data, through when, and how late disclosures are."""
    try:
        df = trades()
    except CongressDataError:
        return {}
    status = _load_status() if not sec_data.is_demo() else {}
    delay = (df["filed"] - df["traded"]).dt.days
    by_chamber = {k: int((df["chamber"] == k).sum()) for k in ("house", "senate")}
    return {"trades": len(df), "members": df["member"].nunique(), "by_chamber": by_chamber,
            "first": df["filed"].min(), "last": df["filed"].max(),
            "median_delay_days": float(delay.median()) if delay.notna().any() else None,
            "unreadable": sum(1 for v in status.values() if v == "paper")}


def _demo_trades() -> pd.DataFrame:
    """Made-up disclosures for Practice data: random members, random big stocks, no real edge."""
    if "demo" not in _memory:
        rng = np.random.default_rng(7)
        import strategies
        import universe

        names = sorted(set(universe.FALLBACK) | set(strategies.UNIVERSE))
        n = 6000
        traded = pd.Timestamp("2014-06-01") + pd.to_timedelta(rng.integers(0, 4600, n), unit="D")
        filed = traded + pd.to_timedelta(rng.integers(5, 45, n), unit="D")
        lows = rng.choice([1001, 15001, 50001, 100001, 250001], n, p=[0.6, 0.2, 0.1, 0.07, 0.03])
        _memory["demo"] = pd.DataFrame({
            "doc": [f"D{i}" for i in range(n)], "member": [f"Member {k}" for k in rng.integers(0, 60, n)],
            "filed": filed.normalize(), "traded": traded.normalize(), "ticker": rng.choice(names, n),
            "action": rng.choice(["buy", "sell"], n, p=[0.55, 0.45]), "amount_low": lows,
            "amount_high": lows * 3, "chamber": rng.choice(["house", "senate"], n, p=[0.8, 0.2]),
        }).sort_values("filed").reset_index(drop=True)
    return _memory["demo"]


def active_counts(df: pd.DataFrame, index: pd.DatetimeIndex, columns, window_days: int) -> tuple:
    """For each trading day and stock: how many DIFFERENT members had a disclosure of this kind
    become public in the last `window_days` trading days, plus the money involved.

    A disclosure filed on day D first counts on the next trading day after D, then for
    `window_days` trading days. The same member reporting the same stock twice inside the
    window still counts once (their two windows are merged). Returns (members, dollars) tables.
    """
    cols = list(columns)
    pos = {c: i for i, c in enumerate(cols)}
    n = len(index)
    members = np.zeros((n + 1, len(cols)))
    dollars = np.zeros((n + 1, len(cols)))
    df = df[df["ticker"].isin(pos)]
    if df.empty or n == 0:
        z = pd.DataFrame(0.0, index=index, columns=cols)
        return z, z.copy()
    # first trading day strictly after the filing date
    start = np.searchsorted(index.values, df["filed"].values.astype("datetime64[ns]"), side="right")
    df = df.assign(start=start)
    df = df[df["start"] < n]
    for (ticker, _member), g in df.groupby(["ticker", "member"], sort=False):
        j = pos[ticker]
        for s, amount in zip(g["start"].to_numpy(), g["amount_low"].to_numpy()):   # money: every filing counts
            dollars[s, j] += amount
            dollars[min(s + window_days, n), j] -= amount
        cur_s = cur_e = None
        for s in np.sort(g["start"].to_numpy()):                                      # members: merge overlaps
            e = s + window_days
            if cur_s is None:
                cur_s, cur_e = s, e
            elif s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                members[cur_s, j] += 1
                members[min(cur_e, n), j] -= 1
                cur_s, cur_e = s, e
        members[cur_s, j] += 1
        members[min(cur_e, n), j] -= 1
    as_table = lambda a: pd.DataFrame(np.cumsum(a, axis=0)[:n].round(6), index=index, columns=cols)
    return as_table(members), as_table(dollars)
