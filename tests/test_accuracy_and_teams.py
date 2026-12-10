"""Tests for: point-in-time S&P 500 membership, the price-glitch check, and the two
combined strategies (All signals in one score, Team of strategies)."""
import unittest

import numpy as np
import pandas as pd

import sec_data
import universe
from backtest import run_backtest
from data import load_prices, remove_glitches
from strategies import BENCHMARK, make_strategy
from universe import FALLBACK


class MembershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opens, cls.closes = load_prices(FALLBACK[:40] + [BENCHMARK], "2021-01-01", demo=True)

    def tearDown(self):
        universe.set_membership(None)

    def test_a_stock_cannot_be_bought_before_it_joined(self):
        # Pretend half the stocks only joined the index in mid-2024
        late = FALLBACK[:20]
        universe.set_membership({t: {"added": "2024-06-03"} for t in late} |
                                {t: {"added": "2000-01-01"} for t in FALLBACK[20:40]})
        r = run_backtest(self.opens, self.closes, 1000, make_strategy("momentum"), "2023-01-01")
        early_buys = r.trades[(r.trades["action"] == "BUY") & (pd.to_datetime(r.trades["date"]) < "2024-06-04")]
        self.assertFalse(set(early_buys["ticker"]) & set(late))
        later_buys = r.trades[(r.trades["action"] == "BUY") & (pd.to_datetime(r.trades["date"]) > "2024-06-04")]
        self.assertTrue(set(later_buys["ticker"]) & set(late))      # ...but can be once they've joined

    def test_yardstick_only_buys_members_at_the_start(self):
        universe.set_membership({t: {"added": "2030-01-01"} for t in FALLBACK[:39]} |
                                {FALLBACK[39]: {"added": "2000-01-01"}})
        r = run_backtest(self.opens, self.closes, 1000, make_strategy("momentum"), "2023-01-01")
        only = FALLBACK[39]
        days = r.values_benchmark.index
        expected = 1000 / (self.opens.at[days[1], only] * 1.0005) * self.closes.at[days[-1], only]
        self.assertAlmostEqual(r.values_benchmark.iloc[-1], expected, places=4)

    def test_off_by_default(self):
        self.assertIsNone(universe.membership_mask(self.closes))


class WikipediaDateAddedTests(unittest.TestCase):
    def test_date_added_is_read(self):
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest import mock

        rows = [("APP", "AppLovin", "Information Technology", "Application Software", "2025-09-22")]
        rows += [(f"T{i}", f"Co {i}", "Industrials", "Machinery", "1990-01-01") for i in range(450)]
        html = ("<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>"
                "<th>Date added</th></tr>" + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td>"
                                                    f"<td>{e}</td></tr>" for a, b, c, d, e in rows) + "</table>")
        fake = types.SimpleNamespace(get=lambda url, timeout=None, headers=None: types.SimpleNamespace(
            status_code=200, text=html, raise_for_status=lambda: None))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(universe, "CACHE", Path(tmp) / "s.json"), \
                mock.patch.dict(sys.modules, {"requests": fake}):
            tickers, profiles, _ = universe.sp500()
        self.assertEqual(profiles["APP"]["added"], "2025-09-22")


class GlitchTests(unittest.TestCase):
    def test_spike_that_reverses_is_removed_but_a_real_jump_stays(self):
        days = pd.bdate_range("2025-01-01", periods=8)
        closes = pd.DataFrame({"GLITCH": [10, 10, 10, 19, 10, 10, 10, 10.0],
                               "BUYOUT": [10, 10, 10, 18, 18, 18, 18, 18.0]}, index=days)
        _, clean = remove_glitches(closes.copy(), closes.copy())
        self.assertEqual(clean.at[days[3], "GLITCH"], 10.0)      # bogus 19 replaced by the day before
        self.assertEqual(clean.at[days[3], "BUYOUT"], 18.0)      # a jump that stays is real


class CombinedStrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.closes = load_prices(FALLBACK[:50], "2021-01-01", demo=True)

    def test_team_split_adds_up_and_zero_adapt_means_equal(self):
        s = make_strategy("team", adapt_pct=0)
        p = s.prepare(self.closes)
        self.assertTrue(np.allclose(p["alloc"].sum(axis=1), 1.0))
        self.assertTrue(np.allclose(p["alloc"].to_numpy(), 1 / p["alloc"].shape[1]))
        p2 = make_strategy("team", adapt_pct=100).prepare(self.closes)
        self.assertFalse(np.allclose(p2["alloc"].iloc[-1].to_numpy(), 1 / p2["alloc"].shape[1]))

    def test_team_judges_members_on_the_past_only(self):
        s = make_strategy("team", adapt_pct=100)
        p = s.prepare(self.closes)
        cutoff = self.closes.index[400]
        changed = self.closes.copy()
        changed.loc[changed.index > cutoff] *= np.random.default_rng(0).uniform(0.5, 1.5, changed.loc[
            changed.index > cutoff].shape)
        p2 = s.prepare(changed)
        pd.testing.assert_frame_equal(p["alloc"].loc[:cutoff], p2["alloc"].loc[:cutoff])

    def test_multifactor_still_works_without_sec_data(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        # An empty, temporary SEC folder: otherwise SEC data you've already downloaded would be used
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sec_data, "CACHE_DIR", Path(tmp)), \
                mock.patch.object(sec_data, "COOLDOWN_FILE", Path(tmp) / "cooldown_until.txt"):
            saved_memory = dict(sec_data._memory)
            sec_data._memory.clear()
            sec_data.set_demo(False)
            sec_data.set_contact("")          # no contact and nothing saved -> SEC parts unavailable
            try:
                sec_data.clear_warnings()
                s = make_strategy("factors")
                p = s.prepare(self.closes)
                self.assertTrue(p["signal"].iloc[-1].notna().any())
                self.assertTrue(any("left out" in w for w in sec_data.warnings()))
            finally:
                sec_data._memory.clear()
                sec_data._memory.update(saved_memory)
                sec_data.set_demo(True)


if __name__ == "__main__":
    unittest.main()


class LateDataTests(unittest.TestCase):
    def test_strategy_with_late_data_holds_cash_instead_of_shortening_the_comparison(self):
        """If one strategy's data (e.g. earnings dates) starts late, the comparison still covers
        the whole period; that strategy just holds cash until its data begins."""
        from unittest import mock

        from analysis import compare_strategies

        opens, closes = load_prices(FALLBACK[:30] + [BENCHMARK], "2018-01-01", demo=True)
        real = sec_data.release_dates

        def late_releases(tickers, start=None, end=None):   # pretend earnings dates only exist from 2024
            return {t: [d for d in ds if d >= pd.Timestamp("2024-01-01")] for t, ds in real(tickers, start, end).items()}

        with mock.patch.object(sec_data, "release_dates", late_releases):
            eq, table = compare_strategies(opens, closes, 1000,
                                           [make_strategy("momentum"), make_strategy("drift")], "2019-06-03")
        self.assertLess(eq.index[0], pd.Timestamp("2019-07-01"))          # whole period kept
        drift_row = [n for n in table.index if "Good news" in n][0]
        self.assertGreaterEqual(table.at[drift_row, "first_trade"], pd.Timestamp("2024-01-01"))
