"""Tests for: the values-aligned yardstick, the combined strategy, weighted rebalancing,
the luck test, daily paper accounts, the settings file, and loading my_strategy.py."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import paper_account
import settings
import strategies
from analysis import luck_test
from backtest import equal_weight_hold, rebalance, run_backtest
from data import load_prices
from strategies import BENCHMARK, UNIVERSE, make_strategy

DAY = pd.Timestamp("2025-01-02")


class DemoData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opens, cls.closes = load_prices(UNIVERSE + [BENCHMARK], "2021-01-01", demo=True)


class WeightedRebalanceTests(unittest.TestCase):
    def test_weights_are_followed_and_the_rest_stays_cash(self):
        shares, trades = {}, []
        cash = rebalance(DAY, {"A": 0.6, "B": 0.2}, pd.Series({"A": 10.0, "B": 20.0}), 1000.0, shares,
                         trades, cost=0.0, fractional=True)
        self.assertAlmostEqual(shares["A"] * 10, 600)
        self.assertAlmostEqual(shares["B"] * 20, 200)
        self.assertAlmostEqual(cash, 200)


class YardstickTests(DemoData):
    def test_equal_weight_hold_splits_evenly_on_day_one(self):
        days = self.closes.index[-50:]
        tickers = ["AAPL", "KO"]
        values = equal_weight_hold(self.opens, self.closes, days, 1000, tickers, cost=0.0, fractional=True)
        self.assertEqual(values.iloc[0], 1000)
        expected = sum(500 / self.opens.at[days[1], t] * self.closes.at[days[-1], t] for t in tickers)
        self.assertAlmostEqual(values.iloc[-1], expected, places=6)

    def test_backtest_reports_values_benchmark(self):
        r = run_backtest(self.opens, self.closes, 500, make_strategy("momentum"), "2023-01-01")
        self.assertEqual(len(r.values_benchmark), len(r.equity))


class CombinedTests(DemoData):
    def test_halves_follow_the_split(self):
        s = make_strategy("combo", split_pct=70)
        uni = self.closes.drop(columns=[BENCHMARK])
        prepared = s.prepare(uni)
        m, d = s.parts()
        for day in uni.index[300::40]:
            w = s.targets(uni, prepared, day)
            wm = m.targets(uni, prepared["m"], day)
            wd = d.targets(uni, prepared["d"], day)
            expected = 0.7 * bool(wm) + 0.3 * bool(wd)   # an empty half stays in cash
            self.assertAlmostEqual(sum(w.values()), expected, msg=str(day.date()))


class LuckTestTests(DemoData):
    def test_runs_and_is_repeatable(self):
        args = (self.opens, self.closes, 500, make_strategy("momentum"), "2024-01-01")
        a = luck_test(*args, runs=8)
        b = luck_test(*args, runs=8)
        self.assertEqual(len(a.monkey_ends), 8)
        pd.testing.assert_series_equal(a.monkey_ends, b.monkey_ends)   # same seeds -> same monkeys
        self.assertTrue(0 <= a.beat_pct <= 100)
        self.assertIsInstance(a.verdict(), str)


class PaperAccountTests(DemoData):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = paper_account.ACCOUNTS_DIR
        paper_account.ACCOUNTS_DIR = Path(self.tmp.name)

    def tearDown(self):
        paper_account.ACCOUNTS_DIR = self.old
        self.tmp.cleanup()

    def test_thirty_days_forward(self):
        s = make_strategy("momentum")           # rebalances every 5 trading days
        days = self.closes.index[-30:]
        for day in days:
            msg = paper_account.run_day(s, self.closes.loc[:day], 1000, demo=True)
            self.assertNotIn("failed", msg)
        again = paper_account.run_day(s, self.closes.loc[:days[-1]], 1000, demo=True)
        self.assertIn("already up to date", again)

        acct = paper_account.load("momentum", True)
        self.assertEqual(len(acct.history), 30)
        self.assertEqual(acct.history[0]["spy_value"], 1000)
        rebalance_days = {t[0] for t in acct.trades}
        self.assertTrue(all((pd.Timestamp(d) in days[::5]) for d in rebalance_days))  # only every 5th day
        last = acct.history[-1]
        value = acct.cash + sum(q * self.closes.at[days[-1], t] for t, q in acct.shares.items())
        self.assertAlmostEqual(last["value"], value, places=1)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = settings.SETTINGS_FILE
        settings.SETTINGS_FILE = Path(self.tmp.name) / "my_settings.toml"

    def tearDown(self):
        settings.SETTINGS_FILE = self.old
        self.tmp.cleanup()

    def test_round_trip(self):
        s, err = settings.load()                 # creates the file with defaults
        self.assertIsNone(err)
        s["general"]["amount"] = 750
        s["values"]["always_exclude"] = ["MSFT"]
        s["params"] = {"momentum": {"lookback": 126}}
        settings.save(s)
        s2, err = settings.load()
        self.assertIsNone(err)
        self.assertEqual(s2["general"]["amount"], 750)
        self.assertEqual(s2["values"]["always_exclude"], ["MSFT"])
        strat, warn = settings.build_strategy("momentum", s2)
        self.assertEqual(strat.lookback, 126)

    def test_typo_falls_back_to_defaults(self):
        settings.SETTINGS_FILE.write_text("[general\namount = ")
        s, err = settings.load()
        self.assertIn("couldn't be read", err)
        self.assertEqual(s["general"]["amount"], settings.DEFAULTS["general"]["amount"])

    def test_unknown_param_is_reported_not_fatal(self):
        s = json.loads(json.dumps(settings.DEFAULTS))
        s["params"] = {"momentum": {"nonsense": 1}}
        strat, warn = settings.build_strategy("momentum", s)
        self.assertIn("Ignoring", warn)


class MyStrategyTests(DemoData):
    def test_template_loads_and_backtests(self):
        self.assertIsNone(strategies.load_my_strategy(reload=True))
        self.assertIn("mine", strategies.STRATEGIES)
        r = run_backtest(self.opens, self.closes, 500, make_strategy("mine"), "2023-01-01")
        self.assertGreater(len(r.equity), 100)

    def test_a_broken_file_does_not_break_the_app(self):
        import my_strategy
        path = Path(my_strategy.__file__)
        original = path.read_text()
        try:
            path.write_text(original + "\ndef broken(:\n")
            err = strategies.load_my_strategy(reload=True)
            self.assertIn("SyntaxError", err)
            self.assertNotIn("mine", strategies.STRATEGIES)
            self.assertIn("momentum", strategies.STRATEGIES)
        finally:
            path.write_text(original)
            strategies.load_my_strategy(reload=True)
        self.assertIn("mine", strategies.STRATEGIES)


if __name__ == "__main__":
    unittest.main()


class HoldingsSweepTests(DemoData):
    def test_one_row_per_count_from_several_starts(self):
        from analysis import holdings_sweep, sweep_verdict
        from taxes import TaxSettings

        table = holdings_sweep(self.opens, self.closes, 1000, make_strategy("momentum"), "2023-01-01",
                               counts=(1, 3, 10), starts=3, tax=TaxSettings())
        self.assertEqual(list(table["holdings"]), [1, 3, 10])
        self.assertTrue((table["starts_tested"] == 3).all())
        # (After tax can be slightly HIGHER than before tax when a strategy lost money: the loss
        # lowers tax on other income. So only check the numbers exist.)
        self.assertTrue(table["after_tax_per_year_median"].notna().all())
        self.assertIn("Holding 3", sweep_verdict(table))
