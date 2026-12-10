"""
Tests for Copy Congress and News tilt: reading the House PDFs, and above all NO PEEKING:
  * a Congress trade counts only from the trading day after it was FILED (made public)
  * a day's news tone is used only from the next trading day
"""
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import congress
import news
import sec_data
from strategies import make_strategy

# What the text of a House PTR looks like once it's read out of the PDF (line breaks included).
SAMPLE_PTR = """
ID Owner Asset Transaction
Type
Date Notification
Date
Amount Cap.
Gains >
$200?
SP Apple Inc. - Common Stock (AAPL)
[ST]
P 01/15/2024 01/22/2024 $1,001 -
$15,000
F S: New
JT Berkshire Hathaway Inc. New (BRK.B) [ST] S (partial) 02/01/2024 02/03/2024 $15,001 - $50,000
Microsoft Corporation (MSFT) [ST] S 03/05/2024 03/06/2024 Over $50,000,000
JT Arlington Cnty VA 5.00% 7/01/35
[GS]
P 02/19/2024 03/01/2024 $15,001 -
$50,000
"""


class ParseTests(unittest.TestCase):
    def test_reads_stock_rows_only(self):
        rows = congress.parse_ptr_text(SAMPLE_PTR)
        self.assertEqual([r["ticker"] for r in rows], ["AAPL", "BRK-B", "MSFT"])   # the bond [GS] is skipped
        self.assertEqual([r["action"] for r in rows], ["buy", "sell", "sell"])
        self.assertEqual(rows[0]["traded"], pd.Timestamp("2024-01-15"))
        self.assertEqual((rows[0]["amount_low"], rows[0]["amount_high"]), (1001, 15000))
        self.assertEqual(rows[2]["amount_low"], 50_000_000)

    def test_older_filings_without_type_codes(self):
        # 2016-era layout (the real text of a House filing): no [ST] code after the ticker
        old = "iD owner asset transaction type Date notification Date amount\n" \
              "Walt Disney Company (DIS) S 01/4/2016 01/4/2016 $15,001 - $50,000\n" \
              "Some Option (AAPL) [OP] P 01/5/2016 01/6/2016 $1,001 - $15,000"
        rows = congress.parse_ptr_text(old)
        self.assertEqual([(r["ticker"], r["action"]) for r in rows], [("DIS", "sell")])   # the option is skipped
        self.assertEqual(rows[0]["traded"], pd.Timestamp("2016-01-04"))

    def test_scanned_filing_has_no_rows(self):
        self.assertEqual(congress.parse_ptr_text(""), [])

    def test_index_keeps_only_ptrs(self):
        xml = """<FinancialDisclosure>
          <Member><Prefix>Hon.</Prefix><Last>Doe</Last><First>Jane</First><FilingType>P</FilingType>
            <StateDst>CA11</StateDst><Year>2024</Year><FilingDate>1/22/2024</FilingDate><DocID>20024001</DocID></Member>
          <Member><Last>Roe</Last><First>Rick</First><FilingType>O</FilingType>
            <StateDst>TX01</StateDst><Year>2024</Year><FilingDate>5/15/2024</FilingDate><DocID>10059999</DocID></Member>
        </FinancialDisclosure>"""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("2024FD.xml", xml)
            z.writestr("2024FD.txt", "ignored")
        filings = congress._parse_index_zip(buf.getvalue(), 2024)
        self.assertEqual(len(filings), 1)
        self.assertEqual(filings[0], {"doc": "20024001", "year": 2024, "member": "Jane Doe",
                                      "state": "CA11", "filed": "2024-01-22"})


def _trades(rows):
    df = pd.DataFrame(rows, columns=["member", "ticker", "action", "traded", "filed", "amount_low"])
    df["traded"] = pd.to_datetime(df["traded"])
    df["filed"] = pd.to_datetime(df["filed"])
    return df


class ActiveCountTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2024-01-01", "2024-03-29")

    def test_counts_from_the_day_after_filing(self):
        df = _trades([("A", "AAPL", "buy", "2023-12-01", "2024-01-10", 1001)])   # traded long before
        members, _ = congress.active_counts(df, self.index, ["AAPL"], 5)
        s = members["AAPL"]
        self.assertEqual(s[:"2024-01-10"].sum(), 0, "not on (or before) the filing day")
        self.assertEqual(s["2024-01-11"], 1, "first counts the next trading day")
        self.assertEqual(int(s.sum()), 5, "then for exactly the window length")

    def test_same_member_twice_counts_once(self):
        df = _trades([("A", "AAPL", "buy", "2024-01-02", "2024-01-05", 1001),
                      ("A", "AAPL", "buy", "2024-01-08", "2024-01-09", 1001),
                      ("B", "AAPL", "buy", "2024-01-08", "2024-01-09", 1001)])
        members, dollars = congress.active_counts(df, self.index, ["AAPL"], 10)
        self.assertEqual(members["AAPL"].max(), 2)        # two different people, not three filings
        self.assertEqual(dollars["AAPL"].max(), 3003)     # but every filing's money counts

    def test_unknown_tickers_are_ignored(self):
        df = _trades([("A", "ZZZZ", "buy", "2024-01-02", "2024-01-05", 1001)])
        members, _ = congress.active_counts(df, self.index, ["AAPL"], 5)
        self.assertEqual(members.to_numpy().sum(), 0)


class CopyCongressTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2023-01-02", "2024-06-28")
        rng = np.random.default_rng(1)
        self.closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, (len(self.index), 3)), axis=0)),
                                   index=self.index, columns=["AAPL", "MSFT", "KO"])
        sec_data.set_demo(False)

    def prepared(self, df, **values):
        s = make_strategy("congress", **values)
        with mock.patch.object(congress, "trades", return_value=df):
            return s, s.prepare(self.closes)

    def test_late_filing_cant_change_earlier_decisions(self):
        base = [("A", "AAPL", "buy", "2024-02-01", "2024-02-05", 1001)]
        # Same trade date as a decision day in March, but only FILED in May: invisible until May
        late = base + [("B", "MSFT", "buy", "2024-03-01", "2024-05-10", 250001),
                       ("C", "MSFT", "buy", "2024-03-01", "2024-05-10", 250001)]
        s, p1 = self.prepared(_trades(base))
        _, p2 = self.prepared(_trades(late))
        before = self.index[self.index <= "2024-05-10"]
        pd.testing.assert_frame_equal(p1["signal"].loc[before], p2["signal"].loc[before])
        day = pd.Timestamp("2024-05-13")
        self.assertEqual(s.picks(self.closes, p2, day)[0], "MSFT")

    def test_sales_cancel_purchases(self):
        df = _trades([("A", "KO", "buy", "2024-03-01", "2024-03-04", 1001),
                      ("B", "KO", "sell", "2024-03-01", "2024-03-04", 1001)])
        s, p = self.prepared(df)
        day = pd.Timestamp("2024-03-06")
        self.assertEqual(s.picks(self.closes, p, day), [])
        s2, p2 = self.prepared(df, net_sales=0)
        self.assertEqual(s2.picks(self.closes, p2, day), ["KO"])
        table = s.rank(self.closes, p, day)
        self.assertIn("sold it", table.at["KO", "reason"])


class NewsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(news, "CACHE_DIR", Path(self.tmp.name)),
                        mock.patch.object(news, "FED_DIR", Path(self.tmp.name) / "fed")]
        for p in self.patches:
            p.start()
        news._memory.clear()
        sec_data.set_demo(False)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        news._memory.clear()
        self.tmp.cleanup()

    def save(self, topic, points, year=2020):
        path = news._chunk_file(topic, "usa", year)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([[str(pd.Timestamp(d)), v] for d, v in points]))

    def save_fed(self, key, series):
        news.FED_DIR.mkdir(parents=True, exist_ok=True)
        series.rename("value").to_frame().to_csv(news.FED_DIR / f"{key}.csv", index_label="date")

    def test_a_days_news_is_used_the_next_trading_day(self):
        days = pd.date_range("2020-01-01", "2020-01-10", freq="D")
        self.save("Energy", [(d, float(i)) for i, d in enumerate(days)])
        t = news.tone("Energy", pd.bdate_range("2020-01-02", "2020-01-10"))
        # The tone dated Jan 6 (value 5) includes evening articles, so Jan 6's close can't use it
        self.assertEqual(t["2020-01-06"], 4.0)
        self.assertEqual(t["2020-01-07"], 5.0)

    def test_weekly_points_wait_for_the_whole_week(self):
        weeks = pd.date_range("2020-01-06", periods=4, freq="7D")
        self.save("Energy", [(d, float(i)) for i, d in enumerate(weeks)])
        t = news.tone("Energy", pd.bdate_range("2020-01-06", "2020-02-07"))
        self.assertTrue(np.isnan(t["2020-01-10"]), "the first week isn't over yet")
        self.assertEqual(t["2020-01-13"], 0.0)

    def test_gauge_waits_a_week_for_the_fed_files(self):
        days = pd.date_range("2019-01-01", "2020-12-31", freq="D")
        usa = pd.Series(0.0, index=days)
        usa["2020-06-01":] = -5.0                        # news turns sharply worse on June 1
        self.save_fed("usa", usa)
        index = pd.bdate_range("2019-06-03", "2020-12-31")
        g = news.gauge(index, usa_pct=100, fast=3, slow=63)
        self.assertFalse((g[:"2020-06-07"] < 0).any(), "posted weekly: not visible during the first week")
        self.assertLess(g["2020-06-12"], -1.5)

    def test_world_risk_counts_against(self):
        days = pd.date_range("2019-01-01", "2020-12-31", freq="D")
        rng = np.random.default_rng(0)
        risk = pd.Series(100 + rng.normal(0, 5, len(days)), index=days)
        risk["2020-06-01":] = 400.0                      # a war breaks out: risk jumps
        self.save_fed("world", risk)
        g = news.gauge(pd.bdate_range("2019-06-03", "2020-12-31"), usa_pct=0, fast=3, slow=63)
        self.assertLess(g["2020-06-15"], -1.5, "higher risk = worse news")

    def test_usa_and_world_mix(self):
        days = pd.date_range("2019-01-01", "2020-12-31", freq="D")
        rng = np.random.default_rng(1)
        usa = pd.Series(rng.normal(0, 1, len(days)), index=days)
        world = pd.Series(np.exp(rng.normal(4, 0.1, len(days))), index=days)
        self.save_fed("usa", usa)
        self.save_fed("world", world)
        index = pd.bdate_range("2019-06-03", "2020-12-31")
        both = news.gauge(index, 50, 10, 63)
        expected = (news.gauge(index, 100, 10, 63) + news.gauge(index, 0, 10, 63)) / 2
        pd.testing.assert_series_equal(both, expected)

    def test_reads_the_fed_files(self):
        csv = b"date,Daily news sentiment\n01/01/1980,-0.04\n01/02/1980,-0.11\n"
        s = news._parse_usa(csv)
        self.assertEqual((s.index[0], s.iloc[1]), (pd.Timestamp("1980-01-01"), -0.11))
        buf = io.BytesIO()
        pd.DataFrame({"DAY": [19850101, 19850102], "GPRD": [80.5, 95.0], "GPRD_MA7": [1.0, 2.0],
                      "date": pd.to_datetime(["1985-01-01", "1985-01-02"])}).to_stata(buf, write_index=False)
        w = news._parse_world(buf.getvalue())
        self.assertEqual((w.index[1], w.iloc[1]), (pd.Timestamp("1985-01-02"), 95.0))

    def test_waits_and_retries_when_told_to_slow_down(self):
        class Resp:
            def __init__(self, code, text):
                self.status_code, self.text = code, text
        answers = iter([Resp(429, "Please limit requests to one every 5 seconds"),
                        Resp(200, json.dumps({"timeline": [{"series": "Average Tone", "data": [
                            {"date": "20200102T000000Z", "value": -1.5}]}]}))])
        said = []
        import requests
        with mock.patch.object(requests, "get", side_effect=lambda *a, **k: next(answers)), \
                mock.patch.object(news.time, "sleep") as sleep:
            points = news._fetch_tone("(oil)", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-10"), said.append)
        self.assertEqual(points, [["2020-01-02 00:00:00", -1.5]])
        self.assertTrue(any("waiting 1 minute" in m for m in said))
        self.assertIn(60, [c.args[0] for c in sleep.call_args_list])

    def test_impatient_mode_gives_up_at_once(self):
        class Resp:
            status_code, text = 429, "Please limit requests"
        import requests
        with mock.patch.object(requests, "get", return_value=Resp()), mock.patch.object(news.time, "sleep") as sleep:
            with self.assertRaises(news.NewsDataError):
                news._fetch_tone("(oil)", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-10"), patient=False)
        self.assertNotIn(60, [c.args[0] for c in sleep.call_args_list])

    def test_coarse_answers_fall_back_to_one_year_at_a_time(self):
        weekly = [[str(d), 1.0] for d in pd.date_range("2019-01-01", "2020-12-31", freq="7D")]
        daily = lambda y: [[str(d), 1.0] for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")]
        def fake(query, start, end, progress=None, patient=True):
            return weekly if start.year != end.year else daily(start.year)
        with mock.patch.object(news, "_fetch_tone", side_effect=fake), \
                mock.patch.object(news.pd.Timestamp, "today", return_value=pd.Timestamp("2020-12-31")):
            news.update(years=2, progress=lambda m: None)
        pts = json.loads(news._chunk_file("Energy", "usa", 2019).read_text())
        self.assertEqual(len(pts), 365)

    def test_missing_data_says_how_to_get_it(self):
        with self.assertRaises(news.NewsDataError) as ctx:
            news.gauge(pd.bdate_range("2020-01-06", "2020-01-10"), 50, 10, 63)
        self.assertIn("news-download", str(ctx.exception))
        self.assertFalse(news.has_data())

    def test_update_skips_finished_years(self):
        calls = []
        with mock.patch.object(news, "_fetch_tone", side_effect=lambda q, *rest: calls.append(q) or [["2020-01-02", 1.0]]):
            with mock.patch.object(news, "SECONDS_BETWEEN_REQUESTS", 0):
                news.update(years=2, progress=lambda m: None)
                first = len(calls)
                news.update(years=2, progress=lambda m: None)
        self.assertEqual(first, len(news.SECTOR_QUERIES), "one request per sector, all years at once")
        self.assertEqual(len(calls), first, "nothing re-downloaded right away")
        saved = sorted(p.name for p in (Path(self.tmp.name) / "energy_usa").glob("*.json"))
        self.assertEqual(len(saved), 2, "the answer is saved split by year")


class NewsTiltTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2021-01-04", "2023-06-30")
        tickers = ["XOM", "CVX", "EOG", "AAPL", "MSFT", "NVDA", "KO", "PG"]
        rng = np.random.default_rng(3)
        self.closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, (len(self.index), 8)), axis=0)),
                                   index=self.index, columns=tickers)
        sec_data.set_demo(False)

    def run_with(self, tones, gauge, ready=True, **values):
        s = make_strategy("news", **values)
        with mock.patch.object(news, "tone", side_effect=lambda topic, index: tones[topic].reindex(index)), \
                mock.patch.object(news, "gauge", return_value=gauge), \
                mock.patch.object(news, "sector_ready", return_value=ready):
            return s, s.prepare(self.closes)

    def flat(self, value=0.0):
        rng = np.random.default_rng(5)
        return pd.Series(value + rng.normal(0, 0.1, len(self.index)), index=self.index)

    def test_favors_improving_sector_and_cash_when_stormy(self):
        energy = self.flat()
        energy[-15:] += 2.0      # energy news has turned much friendlier lately
        gauge = pd.Series(0.0, index=self.index)
        gauge[-5:] = -3.0        # and the news gauge is stormy
        tones = {"Energy": energy, "Information Technology": self.flat(), "Consumer Staples": self.flat()}
        s, p = self.run_with(tones, gauge, sectors=1, top_n=2, trend=50, lookback=21)
        day = self.index[-1]
        self.assertEqual(p["sector_rank"].loc[day, "XOM"], 1)
        picks = s.picks(self.closes, p, day)
        self.assertTrue(set(picks) <= {"XOM", "CVX", "EOG"})
        w = s.targets(self.closes, p, day)
        self.assertAlmostEqual(sum(w.values()), 0.5 if picks else 0.0)   # 50% kept in cash
        s0, p0 = self.run_with(tones, gauge, sectors=1, top_n=2, trend=50, lookback=21, storm_cash_pct=0)
        if picks:
            self.assertAlmostEqual(sum(s0.targets(self.closes, p0, day).values()), 1.0)

    def test_spreads_picks_across_sectors(self):
        tones = {"Energy": self.flat(1), "Information Technology": self.flat(0.5), "Consumer Staples": self.flat()}
        s, p = self.run_with(tones, pd.Series(0.0, index=self.index), sectors=2, top_n=4, trend=50, lookback=21)
        for day in self.index[-60::10]:
            picks = s.picks(self.closes, p, day)
            per_sector = pd.Series([news.sector_of([t])[t] for t in picks]).value_counts()
            self.assertLessEqual(per_sector.max() if len(per_sector) else 0, 2)
            self.assertLessEqual(len(per_sector), 2)

    def test_without_sector_news_it_picks_the_strongest_overall(self):
        s, p = self.run_with({}, pd.Series(0.0, index=self.index), ready=False, sectors=1, top_n=3, trend=50,
                             lookback=21)
        day = self.index[-1]
        picks = s.picks(self.closes, p, day)
        strongest = p["score"].loc[day][p["eligible"].loc[day]].sort_values(ascending=False).index[:3]
        self.assertEqual(list(picks), list(strongest))

    def test_funds_have_no_sector(self):
        self.assertEqual(news.sector_of(["QQQ", "GLD", "AAPL"]), {"AAPL": "Information Technology"})


if __name__ == "__main__":
    unittest.main()
