"""Tests for the Senate download: reading search results and report tables, and the Chamber setting."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import congress
import sec_data
import senate
from strategies import make_strategy

REPORT_HTML = """
<html><body><h1>Periodic Transaction Report for 10/26/2026</h1>
<table class="table table-striped">
<thead><tr><th>#</th><th>Transaction Date</th><th>Owner</th><th>Ticker</th><th>Asset Name</th>
<th>Asset Type</th><th>Type</th><th>Amount</th><th>Comment</th></tr></thead>
<tbody>
<tr><td>1</td><td>10/07/2026</td><td>Spouse</td><td>--</td><td>MH Built to Last LLC</td><td>Other</td>
    <td>Purchase</td><td>$15,001 - $50,000</td><td>--</td></tr>
<tr><td>2</td><td>09/22/2026</td><td>Spouse</td><td><a href="https://finance.yahoo.com/quote/STLN">STLN</a></td>
    <td>Starling Oncology, Inc. - Common Stock</td><td>Stock</td><td>Sale (Partial)</td>
    <td>$1,001 - $15,000</td><td>--</td></tr>
<tr><td>3</td><td>09/01/2026</td><td>Self</td><td>BRK.B</td><td>Berkshire Hathaway Inc.</td><td>Stock</td>
    <td>Purchase</td><td>Over $50,000,000</td><td>--</td></tr>
<tr><td>4</td><td>09/02/2026</td><td>Self</td><td>AAPL</td><td>Apple Call Option</td><td>Stock Option</td>
    <td>Purchase</td><td>$1,001 - $15,000</td><td>--</td></tr>
</tbody></table></body></html>
"""


class ParseTests(unittest.TestCase):
    def test_report_table(self):
        rows = senate.parse_ptr_html(REPORT_HTML)
        self.assertEqual([(r["ticker"], r["action"]) for r in rows], [("STLN", "sell"), ("BRK-B", "buy")])
        self.assertEqual(rows[0]["traded"], pd.Timestamp("2026-09-22"))
        self.assertEqual((rows[0]["amount_low"], rows[0]["amount_high"]), (1001, 15000))
        self.assertEqual(rows[1]["amount_low"], 50_000_000)

    def test_page_without_a_table(self):
        self.assertEqual(senate.parse_ptr_html("<html><p>nothing</p></html>"), [])

    def test_search_rows(self):
        rows = senate.parse_search_rows([
            ["John", "Barrasso", "Barrasso, John (Senator)",
             '<a href="/search/view/ptr/265964e0-3d22-4a52-af4f-37916b56390d/" target="_blank">Periodic '
             'Transaction Report for 05/24/2018</a>', "05/24/2018"],
            ["Jane", "Doe", "Doe, Jane (Senator)",
             '<a href="/search/view/paper/9a6471ce-564f-4f65-8a3d-2c12370bf870/">Paper report</a>', "01/02/2017"],
            ["bad", "row"],
        ])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["kind"], "ptr")
        self.assertEqual(rows[0]["member"], "John Barrasso")
        self.assertEqual(rows[0]["filed"], "2018-05-24")
        self.assertTrue(rows[0]["url"].startswith("https://efdsearch.senate.gov/search/view/ptr/"))
        self.assertEqual(rows[1]["kind"], "paper")


class FakeSession:
    """Stands in for the Senate site: two pages of search results, then report pages."""
    def __init__(self, blocked=False):
        self.blocked, self.opened = blocked, []

    def agree(self):
        if self.blocked:
            raise senate.SenateDataError("refused (code 403)")

    def search(self, start_date, offset, filer_types):
        link = '<a href="/search/view/{}/{}/">r</a>'
        data = [["Ann", "Lee", "Lee, Ann (Senator)", link.format("ptr", "aaaa-1"), "03/02/2026"],
                ["Bo", "Ray", "Ray, Bo (Senator)", link.format("paper", "bbbb-2"), "03/03/2026"],
                ["Cy", "Fox", "Fox, Cy (Candidate)", link.format("ptr", "cccc-3"), "03/04/2026"]]
        return {"recordsFiltered": 3, "data": data if offset == 0 else []}

    def report(self, url):
        self.opened.append(url)
        return REPORT_HTML


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.patches = [mock.patch.object(senate, "CACHE_DIR", self.tmp),
                        mock.patch.object(senate, "TRADES_FILE", self.tmp / "senate_trades.csv"),
                        mock.patch.object(senate, "STATUS_FILE", self.tmp / "senate_status.json")]
        for p in self.patches:
            p.start()
        sec_data.set_demo(False)

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_reads_electronic_reports_once_and_skips_paper_and_candidates(self):
        fake = FakeSession()
        with mock.patch.object(senate, "_Session", return_value=fake):
            first = senate.update(years=1, progress=lambda m: None)
            again = senate.update(years=1, progress=lambda m: None)
        self.assertEqual(first["new_trades"], 2)
        self.assertEqual(again["new_trades"], 0, "finished reports aren't read twice")
        self.assertEqual(len(fake.opened), 1, "only the senator's electronic report is opened")
        df = pd.read_csv(self.tmp / "senate_trades.csv")
        self.assertEqual(set(df["member"]), {"Ann Lee"})
        self.assertEqual(set(df["filed"]), {"2026-03-02"})

    def test_blocked_site_gives_a_clear_message(self):
        with mock.patch.object(senate, "_Session", return_value=FakeSession(blocked=True)):
            with self.assertRaises(senate.SenateDataError) as ctx:
                senate.update(years=1, progress=lambda m: None)
        self.assertIn("refused", str(ctx.exception))


class SessionTests(unittest.TestCase):
    def test_accepts_the_agreement_then_searches_with_the_token(self):
        sent = []

        class Resp:
            def __init__(self, code, text):
                self.status_code, self.text = code, text

        def request(method, url, **kw):
            sent.append((method, url, kw.get("data")))
            if url == senate.HOME_URL and method == "GET":
                return Resp(200, '<form><input type="hidden" name="csrfmiddlewaretoken" value="tok123"></form>')
            if url == senate.HOME_URL:
                return Resp(200, "ok")
            return Resp(200, json.dumps({"recordsFiltered": 0, "data": []}))

        with mock.patch.object(senate, "SECONDS_BETWEEN_REQUESTS", 0):
            session = senate._Session()
            session.s.request = request
            session.s.cookies.set("csrftoken", "cookie456")
            session.search("01/01/2026", 0, "[1, 5]")
        self.assertEqual(sent[1][2], {"prohibition_agreement": "1", "csrfmiddlewaretoken": "tok123"})
        self.assertEqual(sent[2][1], senate.DATA_URL)
        self.assertEqual(sent[2][2]["csrfmiddlewaretoken"], "cookie456")
        self.assertEqual(sent[2][2]["report_types"], "[11]")

    def test_refusal_is_reported_not_dodged(self):
        class Resp:
            status_code, text = 403, "Access Denied"
        with mock.patch.object(senate, "SECONDS_BETWEEN_REQUESTS", 0):
            session = senate._Session()
            session.s.request = lambda *a, **k: Resp()
            with self.assertRaises(senate.SenateDataError) as ctx:
                session.agree()
        self.assertIn("doesn't try to get around", str(ctx.exception))
        self.assertIn("MarketLab", session.s.headers["User-Agent"], "says who it is")


class MergeTests(unittest.TestCase):
    def test_house_and_senate_files_combine(self):
        tmp = Path(tempfile.mkdtemp())
        row = "doc,member,filed,traded,ticker,action,amount_low,amount_high\n{},{},2024-03-04,2024-03-01,{},buy,1001,15000\n"
        (tmp / "h.csv").write_text(row.format("1", "H1", "AAPL"))
        (tmp / "s.csv").write_text(row.format("2", "S1", "KO"))
        sec_data.set_demo(False)
        with mock.patch.multiple(congress, TRADES_FILE=tmp / "h.csv", SENATE_TRADES_FILE=tmp / "s.csv"):
            congress._memory.clear()
            df = congress.trades()
            congress._memory.clear()
        self.assertEqual(dict(zip(df["member"], df["chamber"])), {"H1": "house", "S1": "senate"})


class ChamberTests(unittest.TestCase):
    def test_chamber_setting_picks_whose_trades_to_copy(self):
        index = pd.bdate_range("2023-01-02", "2024-06-28")
        rng = np.random.default_rng(1)
        closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, (len(index), 2)), axis=0)),
                              index=index, columns=["AAPL", "KO"])
        df = pd.DataFrame({"member": ["H1", "S1"], "ticker": ["AAPL", "KO"], "action": ["buy", "buy"],
                           "traded": pd.to_datetime(["2024-03-01"] * 2), "filed": pd.to_datetime(["2024-03-04"] * 2),
                           "amount_low": [1001, 1001], "chamber": ["house", "senate"]})
        day = pd.Timestamp("2024-03-06")
        sec_data.set_demo(False)
        got = {}
        for chamber in (0, 1, 2):
            s = make_strategy("congress", chamber=chamber)
            with mock.patch.object(congress, "trades", return_value=df):
                got[chamber] = sorted(s.picks(closes, s.prepare(closes), day))
        self.assertEqual(got, {0: ["AAPL", "KO"], 1: ["AAPL"], 2: ["KO"]})


if __name__ == "__main__":
    unittest.main()
