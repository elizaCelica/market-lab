"""Tests for the real account's monthly, never-sell mode."""
import unittest

import numpy as np
import pandas as pd

import real_account
import sec_data
from backtest import buy_only
from real_account import RealAccount
from strategies import make_strategy


def closes(n_days=300, tickers=("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"), end=None, seed=7):
    index = pd.bdate_range(end=end or "2026-12-01", periods=n_days)
    rng = np.random.default_rng(seed)
    drift = np.linspace(-0.001, 0.002, len(tickers))
    data = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, (n_days, len(tickers))), axis=0))
    return pd.DataFrame(data, index=index, columns=list(tickers))


STRAT = make_strategy("momentum", lookback=63, top_n=3)


class MonthlyStatusTests(unittest.TestCase):
    def test_first_trading_day_is_a_buy_day(self):
        days = pd.bdate_range("2026-11-02", "2026-12-01")
        st = real_account.monthly_status(RealAccount(mode="monthly", last_trade="2026-11-02"), days)
        self.assertTrue(st["buy_day"])
        self.assertTrue(st["first_day"])

    def test_missed_day_still_a_buy_day_until_recorded(self):
        days = pd.bdate_range("2026-11-02", "2026-12-04")
        st = real_account.monthly_status(RealAccount(mode="monthly", last_trade="2026-11-02"), days)
        self.assertTrue(st["buy_day"])
        self.assertFalse(st["first_day"])
        self.assertEqual(st["day_of_month"], 4)

    def test_done_once_bought_this_month(self):
        days = pd.bdate_range("2026-11-02", "2026-12-04")
        st = real_account.monthly_status(RealAccount(mode="monthly", last_trade="2026-12-01"), days)
        self.assertFalse(st["buy_day"])
        self.assertEqual(st["next"], pd.Timestamp("2027-01-01"))


class PlanMonthlyTests(unittest.TestCase):
    def setUp(self):
        sec_data.set_demo(False)

    def test_only_buys_and_never_overspends(self):
        c = closes()
        acct = RealAccount(mode="monthly", cash=3.50, monthly_amount=200)
        plan = real_account.plan_monthly(acct, STRAT, c, 200, cost_bps=5)
        self.assertFalse(plan.orders.empty)
        self.assertEqual(set(plan.orders["action"]), {"BUY"})
        self.assertLessEqual(plan.orders["dollars"].sum(), 203.50 + 1e-9)
        self.assertGreater(plan.orders["dollars"].sum(), 200)
        self.assertTrue(set(plan.orders["ticker"]) <= set(plan.target_weights))

    def test_matches_the_backtest_rule(self):
        c = closes()
        lots = [{"ticker": "FFF", "shares": 1.5, "cost_per_share": 90, "bought": "2026-06-01"},
                {"ticker": "AAA", "shares": 2.0, "cost_per_share": 100, "bought": "2026-06-01"}]
        acct = RealAccount(mode="monthly", lots=lots)
        plan = real_account.plan_monthly(acct, STRAT, c, 150, cost_bps=5)
        day = c.index[-1]
        targets = STRAT.targets(c, STRAT.prepare(c), day)
        shares, trades = acct.shares(), []
        buy_only(day, targets, c.iloc[-1], 150, shares, trades, 0.0005, True)
        expected = {t: v for _, _, t, _, _, v in trades}
        got = dict(zip(plan.orders["ticker"], plan.orders["dollars"]))
        self.assertEqual(set(got), set(expected))
        for t in got:
            self.assertAlmostEqual(got[t], expected[t], delta=0.01)

    def test_old_picks_are_kept_not_sold(self):
        c = closes()
        loser = "AAA"   # the weakest drift, so not a pick
        acct = RealAccount(mode="monthly", lots=[{"ticker": loser, "shares": 3.0, "cost_per_share": 100,
                                                  "bought": "2026-01-05"}])
        plan = real_account.plan_monthly(acct, STRAT, c, 100)
        self.assertNotIn(loser, plan.target_weights)
        self.assertNotIn("SELL", set(plan.orders["action"]))
        real_account.record_monthly(acct, plan.orders, c.index[-1], 100)
        self.assertEqual(acct.shares()[loser], 3.0)

    def test_record_adds_lots_and_keeps_leftover_cash(self):
        c = closes()
        acct = RealAccount(mode="monthly", cash=0.0)
        plan = real_account.plan_monthly(acct, STRAT, c, 100)
        real_account.record_monthly(acct, plan.orders, c.index[-1], 100)
        self.assertEqual(len(acct.lots), len(plan.orders))
        self.assertAlmostEqual(acct.cash, 100 - plan.orders["dollars"].sum(), places=2)
        self.assertGreaterEqual(acct.cash, 0)
        self.assertEqual(acct.last_trade, str(c.index[-1].date()))
        self.assertFalse(real_account.monthly_status(acct, c.index)["buy_day"])

    def test_whole_shares_buy_whole_numbers(self):
        c = closes()
        acct = RealAccount(mode="monthly", whole_shares=True)
        plan = real_account.plan_monthly(acct, STRAT, c, 1000)
        for q in plan.orders["shares"]:
            self.assertEqual(q, int(q))


class SavedSettingsTests(unittest.TestCase):
    def test_account_strategy_uses_saved_values(self):
        acct = RealAccount(strategy_key="momentum", strategy_values={**STRAT.values, "top_n": 10, "lookback": 126})
        s = real_account.account_strategy(acct)
        self.assertEqual((s.top_n, s.lookback), (10, 126))

    def test_old_account_files_still_load(self):
        acct = RealAccount(**{"strategy_key": "momentum", "cash": 5.0})
        self.assertEqual(acct.mode, "rebalance")
        self.assertEqual(real_account.account_strategy(acct).key, "momentum")


if __name__ == "__main__":
    unittest.main()
