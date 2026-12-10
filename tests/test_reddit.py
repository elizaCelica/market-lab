"""Tests for Reddit crowd: no peeking (next-day chatter, calls judged only after they play out),
the 'today's list for an old date' trap, and the three modes."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import reddit
import sec_data
from strategies import make_strategy


def history(rows):
    df = pd.DataFrame(rows, columns=["date", "ticker", "comments", "score", "bullish"])
    df["date"] = pd.to_datetime(df["date"])
    return df


class TableTests(unittest.TestCase):
    def test_chatter_counts_from_the_next_trading_day(self):
        index = pd.bdate_range("2024-03-01", "2024-03-15")
        with mock.patch.object(reddit, "history", return_value=history([("2024-03-08", "AAPL", 100, 0.2, True)])):
            comments, score = reddit.tables(index, ["AAPL", "KO"])
        self.assertEqual(comments.loc["2024-03-08", "AAPL"], 0, "Friday's chatter isn't usable at Friday's close")
        self.assertEqual(comments.loc["2024-03-11", "AAPL"], 100, "it's used Monday")
        self.assertEqual(comments["KO"].sum(), 0)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.patch = mock.patch.object(reddit, "CACHE_DIR", self.tmp)
        self.patch.start()
        reddit._memory.clear()
        sec_data.set_demo(False)

    def tearDown(self):
        self.patch.stop()
        reddit._memory.clear()

    def test_todays_list_for_an_old_date_is_thrown_out(self):
        today = [{"ticker": "NVDA", "comments": 500, "score": 0.3, "bullish": True}]
        real = [{"ticker": "AAPL", "comments": 80, "score": 0.1, "bullish": True}]
        start = pd.Timestamp.today().normalize() - pd.Timedelta(days=30)

        def fetch(day):
            if day is None:
                return today
            return real if day.day % 2 else today          # odd days real, even days "defaulted"

        (self.tmp / "meta.json").write_text(json.dumps({"start": str(start.date())}))
        with mock.patch.object(reddit, "_fetch", side_effect=fetch):
            reddit.update(progress=lambda m: None)
        df = reddit.history()
        old = df[df["date"] < pd.Timestamp.today().normalize() - pd.Timedelta(days=4)]
        self.assertNotIn("NVDA", set(old["ticker"]), "a copy of today's list never becomes history")
        self.assertIn("AAPL", set(df["ticker"]))

    def test_resumes_without_refetching(self):
        start = pd.Timestamp.today().normalize() - pd.Timedelta(days=20)
        (self.tmp / "meta.json").write_text(json.dumps({"start": str(start.date())}))
        calls = []
        def fetch(day):
            calls.append(day)
            return [{"ticker": "AAPL", "comments": 10 + (day.day if day is not None else 0), "score": 0.1,
                     "bullish": True}]
        with mock.patch.object(reddit, "_fetch", side_effect=fetch):
            reddit.update(progress=lambda m: None)
            first = len(calls)
            reddit.update(progress=lambda m: None)
        self.assertEqual(len(calls) - first, 1, "only today's list is asked for again")

    def test_missing_data_says_how_to_get_it(self):
        with self.assertRaises(reddit.RedditDataError) as ctx:
            reddit.history()
        self.assertIn("reddit-download", str(ctx.exception))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2022-01-03", "2024-06-28")
        rng = np.random.default_rng(2)
        self.closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, (len(self.index), 3)), axis=0)),
                                   index=self.index, columns=["AAPL", "KO", "XOM"])
        sec_data.set_demo(False)

    def prepare_with(self, rows, **values):
        s = make_strategy("reddit", **values)
        with mock.patch.object(reddit, "history", return_value=history(rows)):
            return s, s.prepare(self.closes)

    def test_follow_and_opposite(self):
        rows = [("2024-06-20", "AAPL", 300, 0.3, True), ("2024-06-20", "KO", 200, -0.2, False)]
        day = pd.Timestamp("2024-06-24")
        s0, p0 = self.prepare_with(rows, mode=0)
        s1, p1 = self.prepare_with(rows, mode=1)
        self.assertEqual(s0.picks(self.closes, p0, day), ["AAPL"])
        self.assertEqual(s1.picks(self.closes, p1, day), ["KO"])

    def test_proven_calls_use_only_judged_calls(self):
        # The crowd is bullish on XOM every day; whether it was "right" depends on prices a month later.
        days = self.index[self.index >= "2023-01-02"]
        rows = [(d, "XOM", 50, 0.2, True) for d in days]
        s, p = self.prepare_with(rows, mode=2, judge_days=21, min_calls=5)
        cutoff = pd.Timestamp("2023-06-01")
        changed = self.closes.copy()
        changed.loc[changed.index > cutoff] *= 3.0           # rewrite the future
        with mock.patch.object(reddit, "history", return_value=history(rows)):
            p2 = s.prepare(changed)
        before = self.index[self.index <= cutoff]
        pd.testing.assert_frame_equal(p["hit_rate_%"].loc[before], p2["hit_rate_%"].loc[before])
        pd.testing.assert_frame_equal(p["eligible"].loc[before], p2["eligible"].loc[before])
        # and a call can't be judged before judge_days have passed
        first_bull = self.closes.index.get_indexer([days[0]])[0] + 1
        self.assertTrue(p["hit_rate_%"]["XOM"].iloc[: first_bull + 21].isna().all())


if __name__ == "__main__":
    unittest.main()
