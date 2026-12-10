"""Tests for real_account.py: the schedule, the order plan, tax-aware holding, wash-sale
warnings, lot methods and recording trades. Uses a tiny made-up market."""
import unittest

import numpy as np
import pandas as pd

import real_account as ra
from strategies import make_strategy
from taxes import TaxSettings

TAX = TaxSettings(account="taxable", short_term_rate=0.22, long_term_rate=0.15)
DAYS = pd.bdate_range("2025-01-01", periods=300)
TODAY = DAYS[-1]


def market():
    """UP rises steadily (momentum picks it); DOWN falls steadily (momentum sells it)."""
    return pd.DataFrame({"UP": np.linspace(50, 100, 300), "UP2": np.linspace(40, 90, 300),
                         "DOWN": np.linspace(100, 60, 300)}, index=DAYS)


def account(**kw):
    a = ra.RealAccount(strategy_key="momentum", cash=0.0, tax_aware=False)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


class ScheduleTests(unittest.TestCase):
    def test_first_time_is_a_trade_day(self):
        self.assertTrue(ra.trade_day_status(account(), DAYS, 5)["trade_day"])

    def test_counts_trading_days_since_last_trade(self):
        a = account(last_trade=str(DAYS[-3].date()))
        s = ra.trade_day_status(a, DAYS, 5)
        self.assertFalse(s["trade_day"])
        self.assertEqual(s["since"], 2)
        a.last_trade = str(DAYS[-6].date())
        self.assertTrue(ra.trade_day_status(a, DAYS, 5)["trade_day"])


class PlanTests(unittest.TestCase):
    def strategy(self):
        return make_strategy("momentum", top_n=2, trend=100, lookback=63)

    def test_sells_the_loser_and_buys_the_picks_with_tax_detail(self):
        a = account(lots=[{"ticker": "DOWN", "shares": 10.0, "cost_per_share": 80.0,
                           "bought": str((TODAY - pd.Timedelta(days=400)).date())}])
        plan = ra.plan_trades(a, self.strategy(), market(), TAX)
        sells = plan.orders[plan.orders["action"] == "SELL"]
        buys = plan.orders[plan.orders["action"] == "BUY"]
        self.assertEqual(list(sells["ticker"]), ["DOWN"])
        self.assertEqual(set(buys["ticker"]), {"UP", "UP2"})
        detail = plan.sale_details.iloc[0]
        self.assertEqual(detail["term"], "long")                 # held 400 days
        self.assertAlmostEqual(detail["gain"], 10 * (60 - 80))   # a $200 loss
        self.assertIn("Don't buy DOWN again for 30 days", sells.iloc[0]["note"])

    def test_tax_aware_holds_a_winner_about_to_turn_long_term(self):
        bought = TODAY - pd.Timedelta(days=350)                   # 16 days from long-term
        a = account(tax_aware=True, lots=[{"ticker": "DOWN", "shares": 10.0, "cost_per_share": 30.0,
                                           "bought": str(bought.date())}])
        plan = ra.plan_trades(a, self.strategy(), market(), TAX)
        self.assertNotIn("DOWN", set(plan.orders.loc[plan.orders["action"] == "SELL", "ticker"]))
        self.assertEqual(plan.held_back.iloc[0]["ticker"], "DOWN")
        self.assertAlmostEqual(plan.held_back.iloc[0]["est_tax_saved"], 10 * (60 - 30) * (0.22 - 0.15))

    def test_tax_aware_off_or_retirement_sells_normally(self):
        bought = TODAY - pd.Timedelta(days=350)
        lots = [{"ticker": "DOWN", "shares": 10.0, "cost_per_share": 30.0, "bought": str(bought.date())}]
        for acct, tax in ((account(tax_aware=False, lots=[dict(l) for l in lots]), TAX),
                          (account(tax_aware=True, lots=[dict(l) for l in lots]), TaxSettings(account="retirement"))):
            plan = ra.plan_trades(acct, self.strategy(), market(), tax)
            self.assertIn("DOWN", set(plan.orders.loc[plan.orders["action"] == "SELL", "ticker"]))

    def test_highest_cost_first_lowers_the_taxable_gain(self):
        lots = [{"ticker": "DOWN", "shares": 5.0, "cost_per_share": 20.0, "bought": "2023-01-03"},
                {"ticker": "DOWN", "shares": 5.0, "cost_per_share": 58.0, "bought": "2023-06-01"}]
        a = account(lots=lots)
        fifo = ra._sale_tax_rows(a, "DOWN", 5, 60.0, TODAY, TAX)
        a.lot_method = "hifo"
        hifo = ra._sale_tax_rows(a, "DOWN", 5, 60.0, TODAY, TAX)
        self.assertAlmostEqual(fifo[0]["gain"], 5 * 40)
        self.assertAlmostEqual(hifo[0]["gain"], 5 * 2)

    def test_holdings_outside_the_list_are_left_alone(self):
        a = account(lots=[{"ticker": "VOO", "shares": 3.0, "cost_per_share": 400.0, "bought": "2024-01-02"}],
                    cash=1000.0)
        plan = ra.plan_trades(a, self.strategy(), market(), TAX)
        self.assertNotIn("VOO", set(plan.orders["ticker"]))


class RecordTests(unittest.TestCase):
    def test_record_updates_lots_cash_and_schedule(self):
        a = account(cash=0.0, lots=[{"ticker": "DOWN", "shares": 10.0, "cost_per_share": 80.0,
                                     "bought": "2023-01-03"}])
        plan = ra.plan_trades(a, make_strategy("momentum", top_n=2, trend=100), market(), TAX)
        ra.record_trades(a, plan.orders, TODAY)
        self.assertNotIn("DOWN", a.shares())
        self.assertEqual(set(a.shares()), {"UP", "UP2"})
        self.assertGreaterEqual(a.cash, -1e-6)
        self.assertEqual(a.last_trade, str(TODAY.date()))
        self.assertEqual(a.sales[0]["ticker"], "DOWN")
        # Buying DOWN again soon would now be flagged as a wash sale
        self.assertLess(a.sales[0]["gain"], 0)


if __name__ == "__main__":
    unittest.main()
