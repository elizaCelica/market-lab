"""Tests for sizing.py: how money is split between picks. Run:  python -m unittest tests.test_sizing"""
import unittest

import pandas as pd

import sizing


class SizingTests(unittest.TestCase):
    def test_every_method_adds_up_to_one(self):
        vol_row = pd.Series({"A": 0.01, "B": 0.02, "C": 0.04})
        for method in sizing.METHODS:
            with self.subTest(method=method):
                w = sizing.weights(["A", "B", "C"], vol_row, method)
                self.assertAlmostEqual(sum(w.values()), 1.0)
                self.assertTrue(all(v >= 0 for v in w.values()))

    def test_inverse_vol_gives_calm_stocks_more(self):
        w = sizing.weights(["CALM", "WILD"], pd.Series({"CALM": 0.01, "WILD": 0.03}), "inverse_vol")
        self.assertAlmostEqual(w["CALM"], 0.75)   # 1/0.01 : 1/0.03 = 3 : 1
        self.assertAlmostEqual(w["WILD"], 0.25)

    def test_missing_volatility_falls_back_sensibly(self):
        w = sizing.weights(["A", "B"], pd.Series({"A": 0.02}), "inverse_vol")
        self.assertAlmostEqual(w["A"], 0.5)        # B gets the median, so they're equal

    def test_no_picks_means_all_cash(self):
        self.assertEqual(sizing.weights([], None, "inverse_vol"), {})

    def test_cap_moves_excess_to_the_others(self):
        capped = sizing._cap({"A": 0.8, "B": 0.1, "C": 0.1}, 0.5)
        self.assertAlmostEqual(capped["A"], 0.5)
        self.assertAlmostEqual(sum(capped.values()), 1.0)

    def test_volatility_only_uses_the_past(self):
        closes = pd.DataFrame({"A": [100.0 + i for i in range(100)]})
        vol1 = sizing.volatility(closes)
        closes2 = closes.copy()
        closes2.iloc[80:] *= 2          # change the "future"
        vol2 = sizing.volatility(closes2)
        pd.testing.assert_frame_equal(vol1.iloc[:80], vol2.iloc[:80])


if __name__ == "__main__":
    unittest.main()
