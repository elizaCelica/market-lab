"""Tests for the S&P 500 list, SEC data parsing, earnings events and the market-trend filter.

No internet needed: a stand-in for the `requests` library serves small samples shaped exactly
like the real SEC and Wikipedia responses."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import events
import sec_data
import universe
from backtest import metrics, run_backtest
from data import load_prices
from screens import ValuesFilter, apply_filter
from strategies import BENCHMARK, make_strategy


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(self.status_code)


def fake_requests(routes):
    """A stand-in `requests` module: URL substring -> FakeResponse."""
    calls = []

    def get(url, timeout=None, headers=None):
        calls.append((url, headers))
        for part, resp in routes.items():
            if part in url:
                return resp
        return FakeResponse(404)

    return types.SimpleNamespace(get=get, calls=calls)


def frame(cik, end, val, start=None):
    item = {"accn": "0000000000-00-000000", "cik": cik, "entityName": "Test Co", "loc": "US-CA",
            "end": end, "val": val}
    if start:
        item["start"] = start
    return FakeResponse(200, {"taxonomy": "us-gaap", "tag": "X", "ccp": "CY", "uom": "USD", "label": "",
                              "description": "", "pts": 1, "data": [item]})


class SecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(sec_data, "CACHE_DIR", Path(self.tmp.name))]
        for p in self.patches:
            p.start()
        sec_data._memory.clear()
        sec_data.configure("Test Person test@example.com", demo=False)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        sec_data._memory.clear()
        sec_data.configure("", demo=False)
        self.tmp.cleanup()

    def routes(self):
        r = {"company_tickers.json": FakeResponse(200, {
            "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
            "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire Hathaway"}})}
        for y in (2020, 2021, 2022):
            r[f"NetIncomeLoss/USD/CY{y}.json"] = frame(320193, f"{y}-12-31", 10.0 * (y - 2019), f"{y}-01-01")
            r[f"Assets/USD/CY{y}Q4I.json"] = frame(320193, f"{y}-12-31", 100.0)
            r[f"Liabilities/USD/CY{y}Q4I.json"] = frame(320193, f"{y}-12-31", 40.0)
        r["submissions/CIK0000320193.json"] = FakeResponse(200, {"filings": {"recent": {
            "form": ["8-K", "8-K", "10-Q", "8-K"],
            "items": ["2.02,9.01", "8.01,9.01", "", "2.02"],
            "filingDate": ["2022-10-27", "2022-09-01", "2022-07-29", "2022-07-28"]}, "files": []}})
        return r

    def test_requires_contact(self):
        sec_data.configure("", demo=False)
        with self.assertRaises(sec_data.SecDataError):
            sec_data.cik_map()

    def test_sends_contact_and_parses_tickers(self):
        fake = fake_requests(self.routes())
        with mock.patch.dict(sys.modules, {"requests": fake}):
            ciks = sec_data.cik_map()
        self.assertEqual(ciks["AAPL"], 320193)
        self.assertIn("test@example.com", fake.calls[0][1]["User-Agent"])

    def test_fundamentals_are_point_in_time(self):
        fake = fake_requests(self.routes())
        index = pd.bdate_range("2021-01-01", "2023-12-31")
        with mock.patch.dict(sys.modules, {"requests": fake}), \
                mock.patch.object(sec_data, "FIRST_YEAR", 2020), \
                mock.patch.object(sec_data.pd.Timestamp, "today", classmethod(lambda cls: pd.Timestamp("2023-06-01"))):
            f = sec_data.fundamentals(["AAPL"], index)
        roa = f["roa"]["AAPL"]
        # 2020 numbers (ROA 0.10) become known 90 days after 2020-12-31 = 2021-03-31
        self.assertTrue(np.isnan(roa.loc["2021-03-30"]))
        self.assertAlmostEqual(roa.loc["2021-04-01"], 0.10)
        self.assertAlmostEqual(roa.loc["2022-03-30"], 0.10)    # 2021 numbers not public yet
        self.assertAlmostEqual(roa.loc["2022-04-01"], 0.20)
        self.assertAlmostEqual(f["leverage"]["AAPL"].loc["2023-06-01"], 0.40)

    def test_release_dates_only_earnings_8ks(self):
        fake = fake_requests(self.routes())
        with mock.patch.dict(sys.modules, {"requests": fake}):
            rel = sec_data.release_dates(["AAPL", "SPY"], "2022-01-01", "2022-12-31")
        self.assertEqual([str(d.date()) for d in rel["AAPL"]], ["2022-07-28", "2022-10-27"])
        self.assertEqual(rel["SPY"], [])          # funds don't file earnings


class UniverseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(universe, "CACHE", Path(self.tmp.name) / "sp500.json")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_parses_wikipedia_table(self):
        rows = [("BRK.B", "Berkshire Hathaway", "Financials", "Multi-Sector Holdings"),
                ("LMT", "Lockheed Martin", "Industrials", "Aerospace & Defense")]
        rows += [(f"T{i}", f"Company {i}", "Industrials", "Machinery") for i in range(450)]
        html = "<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>" \
               "<th>CIK</th></tr>" + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>1</td></tr>"
                                            for a, b, c, d in rows) + "</table>"
        fake = fake_requests({"wikipedia": FakeResponse(200, text=html)})
        with mock.patch.dict(sys.modules, {"requests": fake}):
            tickers, profiles, note = universe.sp500()
        self.assertIn("BRK-B", tickers)
        self.assertEqual(profiles["LMT"]["industry"], "Aerospace & Defense")
        kept, out = apply_filter(tickers, ValuesFilter(), profiles)
        self.assertIn("LMT", set(out["ticker"]))
        self.assertIn("BRK-B", kept)

    def test_falls_back_when_offline(self):
        fake = fake_requests({})       # every request fails
        with mock.patch.dict(sys.modules, {"requests": fake}):
            tickers, profiles, note = universe.sp500()
        self.assertEqual(tickers, universe.FALLBACK)
        self.assertIn("Couldn't", note)


class EventMathTests(unittest.TestCase):
    def test_earnings_reaction_is_market_adjusted_and_known_after_day_two(self):
        days = pd.bdate_range("2024-01-01", periods=10)
        closes = pd.DataFrame({"A": [100.0] * 10, "B": [50.0] * 10}, index=days)
        closes.loc[days[5]:, "A"] = 110.0                   # A jumps 10% on the release day
        rel = {"A": [days[5]], "B": []}
        r = events.earnings_reaction(closes, rel, hold_days=3)
        market_move = ((110 / 100 - 1) + 0) / 2             # equal-weight average of A and B
        self.assertTrue(np.isnan(r.loc[days[5], "A"]))      # not known yet on the release day
        self.assertAlmostEqual(r.loc[days[6], "A"], 0.10 - market_move, places=6)
        self.assertTrue(np.isnan(r.loc[days[9], "A"]))      # forgotten after hold_days
        self.assertTrue(r["B"].isna().all())

    def test_days_to_earnings_uses_only_past_releases(self):
        days = pd.bdate_range("2023-01-01", "2023-12-31")
        rel_all = {"A": [pd.Timestamp(d) for d in ("2023-01-15", "2023-04-15", "2023-07-15", "2023-10-15")]}
        rel_past = {"A": rel_all["A"][:2]}                  # what was known by May
        full = events.days_to_earnings(days, rel_all, ["A"])
        past = events.days_to_earnings(days, rel_past, ["A"])
        pd.testing.assert_series_equal(full["A"].loc[:"2023-07-14"], past["A"].loc[:"2023-07-14"])
        self.assertTrue(full["A"].loc[:"2023-01-13"].isna().all())   # nothing known yet
        self.assertAlmostEqual(full.at[pd.Timestamp("2023-04-17"), "A"], 88.0)  # 15 Apr + 90-day gap

    def test_market_trend_filter_holds_cash_in_a_crash(self):
        opens, closes = load_prices(universe.FALLBACK[:40] + [BENCHMARK], "2021-01-01", demo=True)
        f = np.ones(len(closes))
        i0 = closes.index.get_loc(closes.loc["2024-03-01":].index[0])
        f[i0:i0 + 120] = np.linspace(1, 0.55, 120)
        f[i0 + 120:] = 0.55
        crashed_o, crashed_c = opens.mul(f, axis=0), closes.mul(f, axis=0)
        plain = run_backtest(crashed_o, crashed_c, 1000, make_strategy("momentum"), "2023-06-01")
        guarded = run_backtest(crashed_o, crashed_c, 1000, make_strategy("momentum", regime_filter=1), "2023-06-01")
        self.assertGreater(metrics(guarded.equity)["max_drawdown"], metrics(plain.equity)["max_drawdown"] + 0.1)



class YahooDateTests(unittest.TestCase):
    def test_start_is_sent_as_a_plain_date(self):
        """yfinance 1.8 fails with 'unconverted data remains: 00:00:00' if a time is attached."""
        import sys
        import types
        from unittest import mock

        import data

        seen = {}

        def download(tickers, start, **kw):
            seen["start"] = start
            return pd.DataFrame()

        fake = types.SimpleNamespace(download=download)
        with mock.patch.dict(sys.modules, {"yfinance": fake}):
            data._download_with_timeout(["AAPL"], pd.Timestamp("2025-01-02"))
        self.assertEqual(seen["start"], "2025-01-02")


if __name__ == "__main__":
    unittest.main()
