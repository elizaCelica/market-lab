"""Tests for the Tilted list strategy and for monthly deposits / never-sell backtests."""
import unittest

import numpy as np
import pandas as pd

import sec_data
from backtest import buy_only, deposit_schedule, growth_index, metrics, run_backtest
from strategies import BENCHMARK, make_strategy
from taxes import TaxSettings, after_tax_yardsticks


def prices(n_days=700, tickers=("AAA", "BBB", "CCC", "DDD"), seed=4, flat=False):
    index = pd.bdate_range("2022-01-03", periods=n_days)
    rng = np.random.default_rng(seed)
    cols = list(tickers) + [BENCHMARK]
    if flat:
        closes = pd.DataFrame(100.0, index=index, columns=cols)
    else:
        drift = np.linspace(-0.001, 0.002, len(cols))
        closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(drift, 0.01, (n_days, len(cols))), axis=0)),
                              index=index, columns=cols)
    return closes.copy(), closes


class DepositTests(unittest.TestCase):
    def setUp(self):
        sec_data.set_demo(False)

    def test_schedule_is_first_trading_day_of_each_month(self):
        days = pd.bdate_range("2024-01-02", "2024-04-30")
        dep = deposit_schedule(days, 100)
        paid = list(dep[dep > 0].index.date.astype(str))
        self.assertEqual(paid, ["2024-02-01", "2024-03-01", "2024-04-01"], "not on day one: that's the start")
        self.assertIsNone(deposit_schedule(days, 0))

    def test_deposits_are_not_profit(self):
        opens, closes = prices(flat=True)
        r = run_backtest(opens, closes, 1000, make_strategy("tilt", lookback=21), "2022-03-01", cost_bps=0,
                         monthly=100)
        m = metrics(r.equity, r.deposits)
        self.assertGreater(m["money_in"], 2000)
        self.assertAlmostEqual(m["profit"], 0.0, places=6)
        self.assertAlmostEqual(m["total_return"], 0.0, places=9)
        self.assertAlmostEqual(m["max_drawdown"], 0.0, places=9)
        self.assertAlmostEqual(float(growth_index(r.equity, r.deposits).iloc[-1]), 1.0, places=9)

    def test_never_sell_only_buys_and_invests_deposits(self):
        opens, closes = prices()
        r = run_backtest(opens, closes, 1000, make_strategy("momentum", top_n=2, trend=50, lookback=21),
                         "2022-06-01", monthly=200, never_sell=True)
        self.assertEqual((r.trades["action"] == "SELL").sum(), 0)
        self.assertLess(r.final_cash, 200 + 1, "deposits get invested, not left in cash")
        self.assertAlmostEqual(r.money_in, 1000 + r.deposits.sum())

    def test_yardsticks_get_the_same_deposits(self):
        opens, closes = prices()
        r = run_backtest(opens, closes, 1000, make_strategy("tilt", lookback=21), "2022-06-01", monthly=100)
        bought = r.benchmark_trades["value"].sum()
        self.assertAlmostEqual(bought, r.money_in, delta=1.0)
        self.assertEqual((r.values_benchmark_trades["action"] == "SELL").sum(), 0)
        av, ab = after_tax_yardsticks(r, closes, TaxSettings())
        self.assertLessEqual(ab.value_after_tax, float(r.benchmark.iloc[-1]) + 1e-6 + abs(ab.total_tax))

    def test_buy_only_fills_the_biggest_gap_first(self):
        shares, trades = {"AAA": 9.0}, []
        opens = pd.Series({"AAA": 100.0, "BBB": 100.0})
        cash = buy_only(pd.Timestamp("2024-01-02"), {"AAA": 0.5, "BBB": 0.5}, opens, 200.0, shares, trades, 0.0, True)
        self.assertAlmostEqual(cash, 0.0)
        self.assertAlmostEqual(shares["AAA"], 9.0, msg="AAA is already above target: nothing added")
        self.assertAlmostEqual(shares["BBB"], 2.0)


class LuckWithDepositsTests(unittest.TestCase):
    def test_monkeys_follow_the_same_rules(self):
        from analysis import luck_test
        sec_data.set_demo(False)
        opens, closes = prices(tickers=tuple(f"T{i}" for i in range(8)))
        r = luck_test(opens, closes, 1000, make_strategy("momentum", top_n=2, trend=50, lookback=21), "2022-06-01",
                      runs=3, monthly=100, never_sell=True)
        self.assertGreater(r.strategy_end, 1000 + 100 * 10)       # deposits are in there
        self.assertTrue((r.monkey_ends > 1000 + 100 * 10 * 0.5).all())


class TiltTests(unittest.TestCase):
    def setUp(self):
        sec_data.set_demo(False)
        self.opens, self.closes = prices(tickers=tuple(f"T{i}" for i in range(10)))
        self.uni = self.closes.drop(columns=[BENCHMARK])
        self.day = self.uni.index[-1]

    def weights(self, **values):
        s = make_strategy("tilt", lookback=63, **values)
        return pd.Series(s.targets(self.uni, s.prepare(self.uni), self.day))

    def test_zero_strength_is_an_even_list(self):
        w = self.weights(strength=0)
        self.assertEqual(len(w), 10)
        self.assertTrue(np.allclose(w, 0.1))

    def test_half_strength_stays_between_half_and_one_and_a_half_shares(self):
        w = self.weights(strength=50)
        self.assertEqual(len(w), 10)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue((w > 0.05 * 0.9).all() and (w < 0.15 * 1.1).all())
        mom = self.uni.iloc[-1] / self.uni.iloc[-64] - 1
        self.assertEqual(w.idxmax(), mom.idxmax(), "the strongest gets the most")

    def test_full_strength_drops_the_weakest(self):
        w = self.weights(strength=100)
        self.assertEqual(len(w), 9)

    def test_calmness_prefers_steady_stocks(self):
        uni = self.uni.copy()
        rng = np.random.default_rng(9)
        uni["T0"] = 100 * np.exp(np.cumsum(rng.normal(0, 0.05, len(uni))))   # very jumpy
        s = make_strategy("tilt", factor=2, strength=50, lookback=63)
        w = pd.Series(s.targets(uni, s.prepare(uni), self.day))
        self.assertEqual(w.idxmin(), "T0")


if __name__ == "__main__":
    unittest.main()
