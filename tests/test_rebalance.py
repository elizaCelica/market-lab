"""
Unit tests for the rebalancing math: the part that turns "hold these 3 stocks"
into actual buys and sells. Small, hand-checkable examples so a wrong number is
easy to spot.

Run all tests from the market-lab folder:   python -m unittest -v
"""
import math
import unittest

import pandas as pd

from backtest import rebalance

DAY = pd.Timestamp("2025-01-02")


def prices(**p):
    return pd.Series(p, dtype=float)


class RebalanceTests(unittest.TestCase):
    def test_buys_equal_dollar_amounts_from_cash(self):
        shares, trades = {}, []
        cash = rebalance(DAY, ["A", "B", "C"], prices(A=10, B=20, C=30), 900.0, shares, trades,
                         cost=0.0, fractional=True)
        self.assertAlmostEqual(shares["A"], 30)   # $300 / $10
        self.assertAlmostEqual(shares["B"], 15)   # $300 / $20
        self.assertAlmostEqual(shares["C"], 10)   # $300 / $30
        self.assertAlmostEqual(cash, 0.0, places=6)
        self.assertEqual(len(trades), 3)

    def test_trading_costs_are_paid_and_cash_never_goes_negative(self):
        shares, trades = {}, []
        cash = rebalance(DAY, ["A", "B"], prices(A=10, B=10), 1000.0, shares, trades, cost=0.01, fractional=True)
        self.assertGreaterEqual(cash, -1e-9)
        total_spent = sum(t[5] for t in trades)
        self.assertLessEqual(total_spent, 1000.0 + 1e-6)
        # With a 1% cost you get a bit less than 100 shares total for $1000
        self.assertLess(shares["A"] + shares["B"], 100)

    def test_sells_stocks_that_are_no_longer_picked(self):
        shares, trades = {"OLD": 10.0}, []
        cash = rebalance(DAY, ["NEW"], prices(OLD=50, NEW=25), 0.0, shares, trades, cost=0.0, fractional=True)
        self.assertNotIn("OLD", shares)
        self.assertAlmostEqual(shares["NEW"], 20)  # $500 from the sale / $25
        self.assertAlmostEqual(cash, 0.0, places=6)
        self.assertEqual([t[1] for t in trades], ["SELL", "BUY"])  # sells happen before buys

    def test_small_adjustments_are_skipped(self):
        # Already almost exactly balanced: $500 each, prices moved a hair
        shares, trades = {"A": 50.0, "B": 50.0}, []
        rebalance(DAY, ["A", "B"], prices(A=10.1, B=9.9), 0.0, shares, trades, cost=0.0, fractional=True)
        self.assertEqual(trades, [])

    def test_whole_shares_rounds_down_and_keeps_leftover_cash(self):
        shares, trades = {}, []
        cash = rebalance(DAY, ["A", "B"], prices(A=300, B=70), 500.0, shares, trades, cost=0.0, fractional=False)
        self.assertEqual(shares.get("A"), None)    # $250 can't buy a $300 share
        self.assertEqual(shares["B"], 3)           # floor($250 / $70) = 3
        self.assertAlmostEqual(cash, 500 - 3 * 70)
        for q in shares.values():
            self.assertEqual(q, math.floor(q))

    def test_empty_target_list_sells_everything(self):
        shares, trades = {"A": 5.0, "B": 2.0}, []
        cash = rebalance(DAY, [], prices(A=10, B=100), 0.0, shares, trades, cost=0.0, fractional=True)
        self.assertEqual(shares, {})
        self.assertAlmostEqual(cash, 250.0)

    def test_stock_with_missing_price_is_left_alone(self):
        shares, trades = {"A": 5.0}, []
        rebalance(DAY, ["B"], prices(A=float("nan"), B=10), 100.0, shares, trades, cost=0.0, fractional=True)
        self.assertEqual(shares["A"], 5.0)         # can't trade without a price
        self.assertAlmostEqual(shares["B"], 10.0)  # spent the $100 cash on B


if __name__ == "__main__":
    unittest.main()
