"""
Proves the backtest can't see the future, for every strategy.

The trick: run the backtest, then scramble every price AFTER a cutoff date
and run it again. If the code only uses past data, every trade on or before
the cutoff must be exactly the same in both runs. If any differ, the code was
peeking ahead: the most common (and most flattering) backtesting bug.
"""
import unittest

import numpy as np
import pandas as pd

from backtest import run_backtest
from data import load_prices
from strategies import BENCHMARK, STRATEGIES, UNIVERSE, RandomPicks, make_strategy


class NoLookAheadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.opens, cls.closes = load_prices(UNIVERSE + [BENCHMARK], "2021-01-01", demo=True)

    def check(self, key, sizing_method="equal"):
        s = make_strategy(key)
        start, cutoff = pd.Timestamp("2022-06-01"), pd.Timestamp("2024-06-03")
        original = run_backtest(self.opens, self.closes, 1000, s, start, sizing_method=sizing_method)

        rng = np.random.default_rng(0)
        future = self.closes.index > cutoff
        noise = pd.DataFrame(rng.uniform(0.5, 1.5, self.closes.shape),
                             index=self.closes.index, columns=self.closes.columns)
        opens2, closes2 = self.opens.copy(), self.closes.copy()
        opens2[future] = self.opens[future] * noise[future]
        closes2[future] = self.closes[future] * noise[future]
        scrambled = run_backtest(opens2, closes2, 1000, s, start, sizing_method=sizing_method)

        def before(t):
            return t[pd.to_datetime(t["date"]) <= cutoff].reset_index(drop=True)

        self.assertGreater(len(before(original.trades)), 10)
        pd.testing.assert_frame_equal(before(original.trades), before(scrambled.trades))
        pd.testing.assert_series_equal(original.equity[:cutoff], scrambled.equity[:cutoff])
        self.assertFalse(original.trades.equals(scrambled.trades), "sanity check: later trades should change")

    def test_every_strategy(self):
        """Includes your my_strategy.py: if it peeks at the future, this fails."""
        for key in list(STRATEGIES) + [RandomPicks.key]:
            with self.subTest(strategy=key):
                self.check(key)

    def test_volatility_sizing(self):
        self.check("momentum", sizing_method="inverse_vol")


if __name__ == "__main__":
    unittest.main()
