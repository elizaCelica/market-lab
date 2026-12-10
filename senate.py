"""
senate.py — stock trades disclosed by US Senators (Senate eFD system).

WHERE THE DATA COMES FROM
The Senate publishes members' Periodic Transaction Reports at efdsearch.senate.gov. Unlike
the House, there are no bulk files: you search, then open each report. So this program does
what your browser does:
  1. opens the search page and accepts the usage agreement (the law forbids using these
     reports for commercial purposes, credit ratings or fundraising; personal learning is fine)
  2. searches for Periodic Transaction Reports filed by Senators, 100 results at a time
  3. opens each ELECTRONIC report and reads its table:
        # | Transaction Date | Owner | Ticker | Asset Name | Asset Type | Type | Amount | Comment
     keeping rows with a ticker whose asset type is Stock. Scanned paper reports are pictures
     with no text, so they're skipped (and counted).
The trades are saved in the same shape as the House's (congress.py), so Copy Congress can use
House, Senate or both.

NO PEEKING
Same rule as the House: a trade counts from the trading day AFTER the report was received.

POLITENESS AND HONESTY
About one request every 3 seconds, one at a time, and the program says who it is (User-Agent).
The Senate site has bot protection. If it refuses us, the download stops with a message;
it does NOT try to disguise itself to get around that. Safe to stop and re-run: finished
reports are remembered.
    python main.py senate-download
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import pandas as pd

import congress
import sec_data

BASE = "https://efdsearch.senate.gov"
HOME_URL = BASE + "/search/home/"
SEARCH_URL = BASE + "/search/"
DATA_URL = BASE + "/search/report/data/"
CACHE_DIR = congress.CACHE_DIR
TRADES_FILE = congress.SENATE_TRADES_FILE
STATUS_FILE = CACHE_DIR / "senate_status.json"
SECONDS_BETWEEN_REQUESTS = 3.0   # slower than a person clicking through; the site refused us at 1 per second
PAGE_SIZE = 100
FIRST_YEAR = 2012
PTR_REPORT_TYPE = 11          # eFD's code for "Periodic Transactions"
SENATOR_FILER_TYPES = (1, 5)  # eFD's codes for Senator and Former Senator
HEADERS = {"User-Agent": "MarketLab learning project (personal research; polite, cached downloads)"}

_last = [0.0]


class SenateDataError(congress.CongressDataError):
    """Something about the Senate download the user should know (blocked, site changed...)."""


# ---------------------------------------------------------------- reading
def parse_amount(text: str) -> tuple[int, int] | None:
    nums = [int(n.replace(",", "")) for n in re.findall(r"\$([\d,]+)", text or "")]
    if not nums:
        return None
    return nums[0], (nums[1] if len(nums) > 1 else nums[0])


def parse_ptr_html(html: str) -> list[dict]:
    """The stock trades in one electronic Senate report: [{ticker, action, traded, amount_low, amount_high}]."""
    try:
        tables = pd.read_html(io.StringIO(html), flavor="lxml")
    except ValueError:            # no tables at all
        return []
    rows = []
    for t in tables:
        cols = {re.sub(r"\s+", " ", str(c)).strip().lower(): c for c in t.columns}
        need = ("transaction date", "ticker", "asset type", "type", "amount")
        if not all(k in cols for k in need):
            continue
        for _, r in t.iterrows():
            ticker = str(r[cols["ticker"]]).strip().upper()
            asset_type = str(r[cols["asset type"]]).lower()
            if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,7}", ticker) or "stock" not in asset_type \
                    or "option" in asset_type:
                continue
            kind = str(r[cols["type"]]).lower()
            action = "buy" if kind.startswith("purchase") else "sell" if kind.startswith("sale") else \
                "exchange" if kind.startswith("exchange") else None
            amount = parse_amount(str(r[cols["amount"]]))
            if action is None or amount is None:
                continue
            rows.append({"ticker": ticker.replace(".", "-"), "action": action,
                         "traded": pd.to_datetime(str(r[cols["transaction date"]]), format="%m/%d/%Y",
                                                  errors="coerce"),
                         "amount_low": amount[0], "amount_high": amount[1]})
    return rows


def parse_search_rows(rows: list) -> list[dict]:
    """eFD search results -> [{doc, kind, member, filed, url}]. Each row is
    [first name, last name, office, '<a href="/search/view/ptr/<id>/">...</a>', 'MM/DD/YYYY']."""
    out = []
    for r in rows:
        if len(r) < 5:
            continue
        m = re.search(r'href="([^"]*/search/view/(ptr|paper)/([0-9a-fA-F\-]+)/?)"', str(r[3]))
        filed = pd.to_datetime(str(r[4]).strip(), format="%m/%d/%Y", errors="coerce")
        if not m or pd.isna(filed):
            continue
        url = m.group(1) if m.group(1).startswith("http") else BASE + m.group(1)
        member = " ".join(str(x).strip() for x in (r[0], r[1]) if str(x).strip())
        out.append({"doc": m.group(3), "kind": m.group(2), "member": member, "office": str(r[2]).strip(),
                    "filed": str(filed.date()), "url": url})
    return out


# ---------------------------------------------------------------- the session
class _Session:
    def __init__(self):
        import requests

        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.agreed = False

    def _wait(self):
        wait = SECONDS_BETWEEN_REQUESTS - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)

    def _send(self, method, url, **kw):
        self._wait()
        try:
            resp = self.s.request(method, url, timeout=60, **kw)
        except Exception as e:
            raise SenateDataError(f"Couldn't reach the Senate disclosure site ({e}). Check your internet connection.")
        finally:
            _last[0] = time.time()
        if resp.status_code in (403, 429):
            raise SenateDataError(
                "The Senate disclosure site refused the automatic download (its bot protection said no, "
                f"code {resp.status_code}). Market Lab doesn't try to get around that. You can try again later; "
                "Copy Congress keeps working with the House data.")
        return resp

    def agree(self):
        """Open the search page and accept the usage agreement, like clicking the checkbox."""
        home = self._send("GET", HOME_URL)
        m = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', home.text)
        if not m:
            raise SenateDataError("The Senate search page looks different than expected (no agreement form).")
        resp = self._send("POST", HOME_URL, data={"prohibition_agreement": "1", "csrfmiddlewaretoken": m.group(1)},
                          headers={"Referer": HOME_URL})
        if resp.status_code != 200:
            raise SenateDataError(f"Accepting the Senate site's agreement failed (code {resp.status_code}).")
        self.agreed = True

    def _token(self):
        return self.s.cookies.get("csrftoken") or self.s.cookies.get("csrf") or ""

    def search(self, start_date: str, offset: int, filer_types: str) -> dict:
        if not self.agreed:
            self.agree()
        data = {"start": str(offset), "length": str(PAGE_SIZE), "report_types": f"[{PTR_REPORT_TYPE}]",
                "filer_types": filer_types, "submitted_start_date": f"{start_date} 00:00:00",
                "submitted_end_date": "", "candidate_state": "", "senator_state": "", "office_id": "",
                "first_name": "", "last_name": "", "csrfmiddlewaretoken": self._token()}
        for attempt in range(2):
            resp = self._send("POST", DATA_URL, data=data, headers={"Referer": SEARCH_URL,
                                                                     "X-CSRFToken": self._token()})
            if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
                return json.loads(resp.text)
            self.agree()               # session expired: accept the agreement again, once
            data["csrfmiddlewaretoken"] = self._token()
        raise SenateDataError(f"The Senate search didn't return results (code {resp.status_code}).")

    def report(self, url: str) -> str:
        for attempt in range(2):
            resp = self._send("GET", url, headers={"Referer": SEARCH_URL})
            if resp.status_code == 200 and "prohibition_agreement" not in resp.text:
                return resp.text
            self.agree()
        raise SenateDataError(f"Couldn't open a Senate report ({url}).")


# ---------------------------------------------------------------- downloading
def _load_status() -> dict:
    return json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}


def list_reports(session: _Session, start_date: str, progress=print) -> list[dict]:
    """Every Senator PTR received since start_date (MM/DD/YYYY)."""
    def fetch(filer_types):
        reports, offset, total = [], 0, None
        while total is None or offset < total:
            page = session.search(start_date, offset, filer_types)
            total = int(page.get("recordsFiltered", page.get("recordsTotal", 0)) or 0)
            rows = parse_search_rows(page.get("data", []))
            if not rows:
                break
            reports += rows
            offset += PAGE_SIZE
            if offset % 1000 == 0:
                progress(f"  found {len(reports)} of {total} reports so far...")
        return reports

    reports = fetch("[" + ", ".join(str(t) for t in SENATOR_FILER_TYPES) + "]")
    if not reports:   # the site's filer codes may have changed: get everyone, then keep senators
        everyone = fetch("[]")
        reports = [r for r in everyone if "senator" in r["office"].lower()] or everyone
    # Candidates who never served aren't Senators; leave them out
    return [r for r in reports if "candidate" not in r["office"].lower()]


def update(years: int = 11, progress=print) -> dict:
    """Download (or top up) Senators' stock trades for the last `years` years. Safe to stop and re-run."""
    if sec_data.is_demo():
        return {"new_trades": 0}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    start_year = max(FIRST_YEAR, pd.Timestamp.today().year - years + 1)
    session = _Session()
    progress("Opening the Senate search page and accepting its usage agreement...")
    session.agree()
    reports = list_reports(session, f"01/01/{start_year}", progress)
    status = _load_status()
    todo = [r for r in reports if r["kind"] == "ptr" and not str(status.get(r["doc"], "")).startswith(("ok", "none"))]
    paper = sum(r["kind"] == "paper" for r in reports)
    for r in reports:
        if r["kind"] == "paper":
            status[r["doc"]] = "paper"
    progress(f"{len(reports)} Senate reports since {start_year}: {paper} scanned paper (skipped), "
             f"{len(todo)} electronic still to read (about {len(todo) * SECONDS_BETWEEN_REQUESTS / 60:.0f} minutes).")
    new_rows, added = [], 0

    def save():
        if new_rows:
            df = pd.DataFrame(new_rows, columns=congress.TRADE_COLUMNS)
            df.to_csv(TRADES_FILE, mode="a", header=not TRADES_FILE.exists(), index=False)
            new_rows.clear()
        STATUS_FILE.write_text(json.dumps(status))
        congress._memory.clear()

    try:
        for i, r in enumerate(todo, 1):
            rows = parse_ptr_html(session.report(r["url"]))
            status[r["doc"]] = f"ok:{len(rows)}" if rows else "none"   # "none": bonds/funds only
            for t in rows:
                new_rows.append({"doc": r["doc"], "member": r["member"], "filed": r["filed"],
                                 "traded": t["traded"].date() if pd.notna(t["traded"]) else "",
                                 "ticker": t["ticker"], "action": t["action"],
                                 "amount_low": t["amount_low"], "amount_high": t["amount_high"]})
            added += len(rows)
            if i % 50 == 0:
                save()
                progress(f"  read {i} of {len(todo)} reports ({added} stock trades found so far)")
    finally:
        save()
    return {"new_trades": added, "reports": len(reports), "paper": paper}


def coverage() -> dict:
    if not TRADES_FILE.exists():
        return {}
    df = pd.read_csv(TRADES_FILE, dtype={"doc": str}, parse_dates=["filed"])
    status = _load_status()
    return {"trades": len(df), "members": df["member"].nunique(), "first": df["filed"].min(),
            "last": df["filed"].max(), "paper": sum(v == "paper" for v in status.values())}
