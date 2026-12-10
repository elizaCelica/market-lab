"""
Tests for the strategy rules, the performance numbers, the paper ledger math,
and the Alpaca order planner (no internet needed: it's pure math).
"""
import unittest

import numpy as np
import pandas as pd

import ledger
from backtest import metrics
from broker_alpaca import plan_orders
from data import load_prices
from strategies import BENCHMARK, STRATEGIES, UNIVERSE, make_strategy


def tiny_market():
    """Three made-up stocks over 260 days:
    UP rises steadily, DOWN falls steadily, DIP rises then drops 8% in the last 5 days."""
    days = pd.bdate_range("2024-01-01", periods=260)
    up = np.linspace(100, 200, 260)
    down = np.linspace(200, 100, 260)
    dip = np.linspace(100, 180, 260)
    dip[-5:] = dip[-6] * np.linspace(0.98, 0.92, 5)
    return pd.DataFrame({"UP": up, "DOWN": down, "DIP": dip}, index=days)


class StrategyRuleTests(unittest.TestCase):
    def test_momentum_picks_the_riser_and_skips_the_faller(self):
        closes = tiny_market()
        s = make_strategy("momentum", top_n=1)
        table = s.rank(closes, s.prepare(closes), closes.index[-1])
        self.assertEqual(list(table.index[table["picked"]]), ["UP"])
        self.assertFalse(table.at["DOWN", "eligible"])
        self.assertIn("Below its", table.at["DOWN", "reason"])

    def test_buy_the_dip_picks_the_dipper_only(self):
        closes = tiny_market()
        s = make_strategy("dip")
        table = s.rank(closes, s.prepare(closes), closes.index[-1])
        self.assertEqual(list(table.index[table["picked"]]), ["DIP"])
        self.assertIn("Hasn't dropped", table.at["UP", "reason"])

    def test_fast_picks_match_the_explained_ranking(self):
        _, closes = load_prices(UNIVERSE, "2022-01-01", demo=True)
        for key in STRATEGIES:
            s = make_strategy(key)
            prepared = s.prepare(closes)
            for day in closes.index[250::37]:
                table = s.rank(closes, prepared, day)
                self.assertEqual(set(s.picks(closes, prepared, day)), set(table.index[table["picked"]]),
                                 f"{key} on {day.date()}")

    def test_unknown_setting_is_rejected(self):
        with self.assertRaises(ValueError):
            make_strategy("momentum", nonsense=3)


class MetricsTests(unittest.TestCase):
    def test_known_series(self):
        s = pd.Series([100, 120, 90, 110], index=pd.bdate_range("2025-01-01", periods=4))
        m = metrics(s)
        self.assertAlmostEqual(m["total_return"], 0.10)
        self.assertAlmostEqual(m["max_drawdown"], 90 / 120 - 1)  # fell from 120 to 90 = -25%


class LedgerTests(unittest.TestCase):
    def test_plan_and_evaluate(self):
        table = pd.DataFrame({"price": [10.0, 50.0, 20.0], "picked": [True, True, False]},
                             index=["A", "B", "C"])
        plan = ledger.plan_purchase(table, 300, whole_shares=False)
        self.assertEqual(list(plan["ticker"]), ["A", "B"])
        self.assertAlmostEqual(plan["cost"].sum(), 300)

        book = plan.assign(batch="b1", strategy="test", date=pd.Timestamp("2025-01-02"))
        closes = pd.DataFrame({"A": [10.0, 12.0], "B": [50.0, 50.0], BENCHMARK: [400.0, 440.0]},
                              index=pd.to_datetime(["2025-01-02", "2025-01-03"]))
        positions, batches = ledger.evaluate(book, closes)
        self.assertAlmostEqual(positions.set_index("ticker").at["A", "gain_%"], 20.0)
        self.assertAlmostEqual(batches.iloc[0]["gain_%"], 10.0)        # A +20%, B 0% -> +10% overall
        self.assertAlmostEqual(batches.iloc[0][f"{BENCHMARK} gain_%"], 10.0)


class AlpacaPlanTests(unittest.TestCase):
    def test_closes_dropped_picks_buys_new_and_ignores_unmanaged(self):
        current = {
            "OLD": {"qty": 1, "market_value": 200.0, "unrealized_pl": 0},
            "KEEP": {"qty": 1, "market_value": 250.0, "unrealized_pl": 0},
            "MINE": {"qty": 1, "market_value": 999.0, "unrealized_pl": 0},  # not in the strategy list
        }
        plan = plan_orders(["KEEP", "NEW"], budget=500, current=current, managed=["OLD", "KEEP", "NEW"])
        summary = [(o.side, o.ticker, o.dollars) for o in plan]
        self.assertIn(("CLOSE", "OLD", 200.0), summary)
        self.assertIn(("BUY", "NEW", 250.0), summary)
        self.assertNotIn("KEEP", [o.ticker for o in plan])   # already at target
        self.assertNotIn("MINE", [o.ticker for o in plan])   # never touched
        self.assertEqual(plan[-1].side, "BUY")               # buys come last

    def test_trims_an_oversized_position(self):
        current = {"A": {"qty": 1, "market_value": 400.0, "unrealized_pl": 0}}
        plan = plan_orders(["A", "B"], budget=500, current=current, managed=["A", "B"])
        self.assertIn(("SELL", "A", 150.0), [(o.side, o.ticker, o.dollars) for o in plan])


if __name__ == "__main__":
    unittest.main()


class ValuesFilterTests(unittest.TestCase):
    def setUp(self):
        from screens import ValuesFilter, apply_filter
        self.VF, self.apply = ValuesFilter, apply_filter

    def test_weapons_screen_removes_defense_and_broad_funds(self):
        kept, out = self.apply(["AAPL", "LMT", "ITA", "QQQ", "TLT"], self.VF())
        self.assertEqual(kept, ["AAPL", "TLT"])
        self.assertEqual(set(out["ticker"]), {"LMT", "ITA", "QQQ"})

    def test_screen_is_off_by_default_in_new_settings(self):
        import settings
        self.assertFalse(settings.DEFAULTS["values"]["skip_weapons"])
        kept, _ = self.apply(["LMT", "AAPL"], settings.values_filter(settings.DEFAULTS))
        self.assertEqual(kept, ["LMT", "AAPL"])

    def test_yahoo_profile_catches_unknown_tickers(self):
        profiles = {
            "ZZDEF": {"industry": "Aerospace & Defense", "name": "Some Defense Co", "kind": "EQUITY"},
            "ZZDFN": {"industry": None, "name": "Global Defense Tech ETF", "kind": "ETF"},
            "ZZOK": {"industry": "Utilities - Regulated Water", "name": "City Water Co", "kind": "EQUITY"},
        }
        kept, out = self.apply(["ZZDEF", "ZZDFN", "ZZOK"], self.VF(), profiles)
        self.assertEqual(kept, ["ZZOK"])

    def test_turning_filters_off_and_custom_excludes(self):
        kept, _ = self.apply(["LMT", "QQQ", "MSFT"], self.VF(no_weapons=False, always_exclude=("msft",)))
        self.assertEqual(kept, ["LMT", "QQQ"])
        kept, _ = self.apply(["QQQ", "LMT"], self.VF(strict_funds=False))
        self.assertEqual(kept, ["QQQ"])

    def test_default_universe_keeps_enough_stocks(self):
        kept, _ = self.apply(UNIVERSE, self.VF())
        self.assertNotIn("IWM", kept)
        self.assertGreaterEqual(len(kept), 15)


class LedgerFileTests(unittest.TestCase):
    """Saving several times in a row, and reading a file written by the older version."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        self.old_here = ledger.HERE
        ledger.HERE = Path(self.tmp.name)

    def tearDown(self):
        ledger.HERE = self.old_here
        self.tmp.cleanup()

    def test_three_saves_in_a_row(self):
        table = pd.DataFrame({"price": [10.0, 50.0], "picked": [True, True]}, index=["A", "B"])
        for cash in (500, 750, 250):
            plan = ledger.plan_purchase(table, cash)
            ledger.save_batch(plan, pd.Timestamp("2026-11-30"), "test", demo=True)
        book = ledger.load_ledger(demo=True)
        self.assertEqual(len(book), 6)
        self.assertAlmostEqual(book["cost"].sum(), 1500)
        self.assertTrue((book["date"] == pd.Timestamp("2026-11-30")).all())

    def test_reads_file_with_mixed_date_formats(self):
        ledger.ledger_path(True).write_text(
            "batch,strategy,date,ticker,shares,price,cost\n"
            "b1,test,2026-11-30 00:00:00,A,1,10,10\n"
            "b2,test,2026-11-30,B,1,50,50\n")
        book = ledger.load_ledger(demo=True)
        self.assertEqual(list(book["date"].dt.date.astype(str)), ["2026-11-30", "2026-11-30"])
