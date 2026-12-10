"""Tests for taxes.py. Each one is a small example you can check by hand."""
import unittest

import pandas as pd

from taxes import TaxSettings, after_tax_hold, realized_gains, yearly_tax

TS = TaxSettings(account="taxable", short_term_rate=0.22, long_term_rate=0.15, state_rate=0.0)


def trades(*rows):
    return pd.DataFrame(rows, columns=["date", "action", "ticker", "shares", "price"])


class LotTests(unittest.TestCase):
    def test_oldest_shares_sold_first_and_term_by_holding_period(self):
        t = trades(("2022-01-03", "BUY", "A", 10, 10.0),
                   ("2023-01-02", "BUY", "A", 10, 20.0),
                   ("2023-02-01", "SELL", "A", 15, 30.0))
        g = realized_gains(t)
        first, second = g.iloc[0], g.iloc[1]
        self.assertEqual((first["shares"], first["gain"], first["term"]), (10, 200.0, "long"))   # held > 1 year
        self.assertEqual((second["shares"], second["gain"], second["term"]), (5, 50.0, "short"))  # held 1 month

    def test_exactly_one_year_is_still_short_term(self):
        g = realized_gains(trades(("2023-03-01", "BUY", "A", 1, 10.0), ("2024-02-29", "SELL", "A", 1, 12.0)))
        self.assertEqual(g.iloc[0]["term"], "short")     # 365 days: must be MORE than a year

    def test_cash_out_at_the_end(self):
        t = trades(("2024-01-02", "BUY", "A", 4, 25.0))
        g = realized_gains(t, final_prices=pd.Series({"A": 30.0}), final_date="2024-06-28")
        self.assertAlmostEqual(g["gain"].sum(), 20.0)


class WashSaleTests(unittest.TestCase):
    def test_loss_deferred_when_rebought_within_30_days(self):
        t = trades(("2024-01-02", "BUY", "A", 10, 50.0),
                   ("2024-02-01", "SELL", "A", 10, 40.0),     # $100 loss...
                   ("2024-02-15", "BUY", "A", 10, 42.0),      # ...but bought back 14 days later
                   ("2024-06-03", "SELL", "A", 10, 45.0))
        g = realized_gains(t)
        self.assertTrue(g.iloc[0]["wash_sale"])
        self.assertEqual(g.iloc[0]["gain"], 0.0)
        # The $100 moves into the new shares' cost: 10 x (42 + 10) = 520, sold for 450 -> -70
        self.assertAlmostEqual(g.iloc[1]["gain"], -70.0)
        self.assertAlmostEqual(g["gain"].sum(), -70.0)    # same total loss overall, just later

    def test_loss_allowed_when_not_rebought(self):
        t = trades(("2024-01-02", "BUY", "A", 10, 50.0), ("2024-02-01", "SELL", "A", 10, 40.0),
                   ("2024-04-01", "BUY", "A", 10, 42.0))
        g = realized_gains(t)
        self.assertFalse(g.iloc[0]["wash_sale"])
        self.assertAlmostEqual(g.iloc[0]["gain"], -100.0)


class YearlyTaxTests(unittest.TestCase):
    def gains(self, *rows):
        return pd.DataFrame([{"sold": pd.Timestamp(d), "term": term, "gain": gain} for d, term, gain in rows])

    def test_rates_by_term(self):
        y = yearly_tax(self.gains(("2024-05-01", "short", 1000), ("2024-06-01", "long", 1000)), TS)
        self.assertAlmostEqual(y.iloc[0]["tax"], 220 + 150)

    def test_long_term_loss_reduces_short_term_gain(self):
        y = yearly_tax(self.gains(("2024-05-01", "short", 1000), ("2024-06-01", "long", -400)), TS)
        self.assertAlmostEqual(y.iloc[0]["tax"], 600 * 0.22)

    def test_3000_deduction_and_carry_forward(self):
        y = yearly_tax(self.gains(("2023-05-01", "short", -5000), ("2024-05-01", "short", 4000)), TS)
        y23, y24 = y.iloc[0], y.iloc[1]
        self.assertAlmostEqual(y23["deducted_from_income"], 3000)
        self.assertAlmostEqual(y23["tax"], -3000 * 0.22)     # saved tax on other income
        self.assertAlmostEqual(y23["carried_forward"], 2000)
        self.assertAlmostEqual(y24["tax"], (4000 - 2000) * 0.22)

    def test_retirement_account_pays_nothing(self):
        y = yearly_tax(self.gains(("2024-05-01", "short", 1000)), TaxSettings(account="retirement"))
        self.assertTrue(y.empty)

    def test_state_rate_adds_on(self):
        ts = TaxSettings(short_term_rate=0.22, long_term_rate=0.15, state_rate=0.05)
        y = yearly_tax(self.gains(("2024-05-01", "long", 1000)), ts)
        self.assertAlmostEqual(y.iloc[0]["tax"], 200)


class HoldTests(unittest.TestCase):
    def test_buy_and_hold_over_a_year_is_long_term(self):
        values = pd.Series([1000.0, 1500.0], index=pd.to_datetime(["2022-01-03", "2024-01-02"]), name="SPY")
        a = after_tax_hold(values, TS)
        self.assertAlmostEqual(a.total_tax, 500 * 0.15)
        self.assertAlmostEqual(a.value_after_tax, 1500 - 75)


if __name__ == "__main__":
    unittest.main()


class WholeBacktestTests(unittest.TestCase):
    def test_gains_add_up_to_the_accounts_profit(self):
        """Every dollar of profit or loss shows up as a taxable gain or loss exactly once,
        wash sales included (they move losses around in time; they never lose them)."""
        from backtest import run_backtest
        from data import load_prices
        from strategies import BENCHMARK, make_strategy
        from universe import FALLBACK

        opens, closes = load_prices(FALLBACK[:40] + [BENCHMARK], "2021-01-01", demo=True)
        for key in ("momentum", "dip", "combo"):
            r = run_backtest(opens, closes, 1000, make_strategy(key), "2023-01-01", sizing_method="inverse_vol")
            last = r.equity.index[-1]
            gains = realized_gains(r.trades, closes.loc[last], last)
            self.assertAlmostEqual(gains["gain"].sum(), r.equity.iloc[-1] - 1000, places=6, msg=key)
