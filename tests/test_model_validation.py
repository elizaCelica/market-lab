"""Model validation: every risk, credit and statistics formula checked against an answer known
from outside this code (textbook examples, closed-form results, published tables), plus
simulations where the true answer is known because we made up the data ourselves.

Sources of the reference numbers:
  * Hull, "Options, Futures, and Other Derivatives": Black-Scholes example (S=42, K=40,
    r=10%, σ=20%, T=0.5 → call 4.76, put 0.81) and the Merton example (E=3, σE=80%, D=10,
    r=5%, T=1 → V=12.40, σV=21.23%, PD=12.7%, debt worth 9.40, expected loss ~1.2%).
  * Standard normal quantiles: 1.645 (95%), 2.326 (99%); normal ES: 2.063σ and 2.665σ.
  * Kupiec (1995) / Jorion's table: with 1,000 days at 99%, 5 to 16 exceptions are accepted.
  * Basel Committee (1996) traffic light: 250 days, green 0-4, yellow 5-9, red 10+.
"""
import math
import unittest

import numpy as np
import pandas as pd

import credit
import risk
import significance as sig


def normal_returns(n, mu=0.0, sd=0.01, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(mu, sd, n))


class BlackScholesTests(unittest.TestCase):
    def test_hull_call_and_put(self):
        self.assertAlmostEqual(credit.bs_call(42, 40, 0.10, 0.20, 0.5), 4.76, places=2)
        self.assertAlmostEqual(credit.bs_put(42, 40, 0.10, 0.20, 0.5), 0.81, places=2)

    def test_put_call_parity(self):
        S, K, r, sig_, T = 100, 95, 0.03, 0.35, 2.0
        lhs = credit.bs_call(S, K, r, sig_, T) - credit.bs_put(S, K, r, sig_, T)
        self.assertAlmostEqual(lhs, S - K * math.exp(-r * T), places=10)


class MertonTests(unittest.TestCase):
    def test_hull_example(self):
        m = credit.merton_solve(E=3, sigma_E=0.80, D=10, r=0.05, T=1)
        self.assertAlmostEqual(m["asset_value"], 12.40, places=2)
        self.assertAlmostEqual(m["asset_vol"], 0.2123, places=4)
        self.assertAlmostEqual(m["pd"], 0.127, places=3)
        self.assertAlmostEqual(m["debt_value"], 9.40, places=2)
        self.assertAlmostEqual(m["expected_loss"], 0.012, places=3)

    def test_round_trip(self):
        """Make up the hidden asset value and volatility, compute what the stock would look
        like, then check the solver recovers the hidden numbers from the stock alone."""
        V, sV, D, r, T = 150.0, 0.30, 100.0, 0.04, 1.0
        E = credit.bs_call(V, D, r, sV, T)
        d1, _ = credit.d1_d2(V, D, r, sV, T)
        sE = credit.N.cdf(d1) * sV * V / E
        m = credit.merton_solve(E, sE, D, r, T)
        self.assertAlmostEqual(m["asset_value"], V, places=6)
        self.assertAlmostEqual(m["asset_vol"], sV, places=6)

    def test_more_debt_means_more_risk(self):
        low = credit.merton_solve(100, 0.3, 50)["pd"]
        high = credit.merton_solve(100, 0.3, 300)["pd"]
        self.assertLess(low, high)

    def test_default_point(self):
        self.assertEqual(credit.default_point(100, 40), 70)
        self.assertEqual(credit.default_point(100, 40, "total"), 100)
        self.assertEqual(credit.default_point(100, float("nan")), 100)


class VaRFormulaTests(unittest.TestCase):
    def test_normal_var_and_es_closed_form(self):
        r = normal_returns(2000, 0, 1)
        r = (r - r.mean()) / r.std()          # exactly mean 0, sd 1, so the formulas are exact
        self.assertAlmostEqual(risk.var_normal(r, 0.95), 1.645, places=3)
        self.assertAlmostEqual(risk.var_normal(r, 0.99), 2.326, places=3)
        self.assertAlmostEqual(risk.es_normal(r, 0.95), 2.063, places=3)
        self.assertAlmostEqual(risk.es_normal(r, 0.99), 2.665, places=3)

    def test_cornish_fisher_equals_normal_without_skew_or_fat_tails(self):
        z = -2.326
        self.assertAlmostEqual(risk.cornish_fisher_z(z, 0, 0), z)
        self.assertLess(risk.cornish_fisher_z(z, -0.5, 3), z, "crash-prone data → further-out quantile")

    def test_historical_on_known_data(self):
        r = pd.Series(-np.arange(1, 101) / 100.0)     # losses of 1%, 2%, ..., 100%
        self.assertAlmostEqual(risk.var_historical(r, 0.95), 0.9505, places=4)
        self.assertGreater(risk.es_historical(r, 0.95), risk.var_historical(r, 0.95))

    def test_es_is_never_below_var(self):
        r = pd.Series(np.random.default_rng(5).standard_t(4, 3000) * 0.01)
        for m in risk.METHODS:
            v, e = risk.var_es(r, 0.99, m)
            self.assertGreaterEqual(e, v - 1e-12, m)

    def test_large_sample_matches_the_truth(self):
        r = normal_returns(200_000, 0, 1, seed=1)
        self.assertAlmostEqual(risk.var_historical(r, 0.99), 2.326, delta=0.03)
        self.assertAlmostEqual(risk.es_historical(r, 0.99), 2.665, delta=0.03)
        self.assertAlmostEqual(risk.es_cornish_fisher(r, 0.99), 2.665, delta=0.03)

    def test_fat_tails_beat_the_normal_model(self):
        r = pd.Series(np.random.default_rng(2).standard_t(3, 100_000) / math.sqrt(3))
        self.assertGreater(risk.var_historical(r, 0.99), risk.var_normal(r, 0.99),
                           "the bell curve understates the 1-in-100 loss when tails are fat")

    def test_square_root_of_time(self):
        r = normal_returns(1000)
        one, ten = risk.risk_table(r), risk.risk_table(r, horizon_days=10)
        self.assertTrue(np.allclose(ten["VaR_%"], one["VaR_%"] * math.sqrt(10)))


class BacktestingTests(unittest.TestCase):
    def test_kupiec_matches_jorion_table(self):
        for x, rejected in [(4, True), (5, False), (10, False), (16, False), (17, True)]:
            self.assertEqual(risk.kupiec_pof(x, 1000, 0.99)["reject_at_5%"], rejected, x)

    def test_kupiec_exact_match_gives_zero(self):
        k = risk.kupiec_pof(10, 1000, 0.99)
        self.assertAlmostEqual(k["LR"], 0.0, places=12)
        self.assertAlmostEqual(k["p_value"], 1.0, places=12)

    def test_basel_traffic_light(self):
        zones = {x: risk.traffic_light(x)["zone"] for x in range(0, 12)}
        self.assertEqual([zones[x] for x in (0, 4, 5, 9, 10, 11)],
                         ["green", "green", "yellow", "yellow", "red", "red"])
        self.assertEqual(risk.traffic_light(7)["capital_multiplier"], 3.65)

    def test_independence_spots_bunching(self):
        spread = np.zeros(1000, bool)
        spread[::100] = True
        bunched = np.zeros(1000, bool)
        bunched[500:510] = True
        self.assertFalse(risk.christoffersen_independence(spread)["reject_at_5%"])
        self.assertTrue(risk.christoffersen_independence(bunched)["reject_at_5%"])

    def test_rolling_var_has_no_look_ahead(self):
        r = normal_returns(600, seed=3)
        before = risk.rolling_var(r, 0.99, 250, "historical")
        changed = r.copy()
        changed.iloc[400] = -0.5                       # a crash on day 400
        after = risk.rolling_var(changed, 0.99, 250, "historical")
        pd.testing.assert_series_equal(before.iloc[:401], after.iloc[:401])  # day 400's forecast can't know
        self.assertGreater(after.iloc[401], before.iloc[401])

    def test_correct_model_passes_its_backtest(self):
        r = normal_returns(5000, seed=4)
        b = risk.backtest_var(r, 0.99, 250, "normal")
        self.assertFalse(b["kupiec"]["reject_at_5%"])
        self.assertAlmostEqual(b["kupiec"]["rate_%"], 1.0, delta=0.4)

    def test_wrong_model_fails_its_backtest(self):
        """Volatility jumps 4x halfway through: a 1-year window lags, so exceptions pile up."""
        r = pd.concat([normal_returns(1500, sd=0.005, seed=6), normal_returns(500, sd=0.02, seed=7)],
                      ignore_index=True)
        b = risk.backtest_var(r, 0.99, 250, "normal")
        self.assertTrue(b["kupiec"]["reject_at_5%"] or b["independence"]["reject_at_5%"])


class PortfolioRiskTests(unittest.TestCase):
    def setUp(self):
        idx = pd.bdate_range("2019-01-01", periods=900)
        rng = np.random.default_rng(8)
        market = rng.normal(0, 0.01, len(idx))
        rets = pd.DataFrame({"CALM": 0.3 * market + rng.normal(0, 0.004, len(idx)),
                             "WILD": 1.8 * market + rng.normal(0, 0.02, len(idx))}, index=idx)
        self.closes = 100 * (1 + rets).cumprod()

    def test_contributions_add_up(self):
        c = risk.var_contributions({"CALM": 0.5, "WILD": 0.5}, self.closes)
        self.assertAlmostEqual(c["share_of_risk_%"].sum(), 100.0, places=8)
        self.assertGreater(c.loc["WILD", "share_of_risk_%"], 70, "equal money, unequal risk")
        self.assertGreater(c.attrs["diversification_benefit_%"], 0)

    def test_historical_simulation_matches_hand_math(self):
        w = {"CALM": 0.25, "WILD": 0.75}
        pnl = risk.historical_simulation(w, self.closes, days=100)
        rets = self.closes.pct_change().iloc[-100:]
        self.assertTrue(np.allclose(pnl, 0.25 * rets["CALM"] + 0.75 * rets["WILD"]))

    def test_stress_test_replays_the_price_change(self):
        out = risk.stress_test({"CALM": 1.0}, self.closes,
                               {"test": (str(self.closes.index[10].date()), str(self.closes.index[20].date()))})
        expected = 100 * (self.closes["CALM"].iloc[20] / self.closes["CALM"].iloc[10] - 1)
        self.assertAlmostEqual(out.loc[0, "portfolio_%"], expected, places=8)


class SignificanceTests(unittest.TestCase):
    def test_sharpe_standard_error_normal_case(self):
        """For normal returns the SE of a per-day Sharpe is √((1 + SR²/2)/n) (Lo 2002)."""
        r = normal_returns(2520, mu=0.0005, sd=0.01, seed=9)
        sr_d = r.mean() / r.std()
        expected = math.sqrt((1 + sr_d ** 2 / 2) / (len(r) - 1)) * math.sqrt(252)
        self.assertAlmostEqual(sig.sharpe_standard_error(r), expected, delta=0.02)

    def test_psr_is_half_at_the_benchmark(self):
        r = normal_returns(1000, mu=0.0003, seed=10)
        self.assertAlmostEqual(sig.probabilistic_sharpe(r, sig.sharpe_ratio(r)), 0.5, places=10)

    def test_psr_false_alarm_rate_is_about_five_percent(self):
        rng = np.random.default_rng(11)
        hits = [sig.probabilistic_sharpe(pd.Series(rng.normal(0, 0.01, 500))) > 0.95 for _ in range(1000)]
        self.assertAlmostEqual(np.mean(hits), 0.05, delta=0.02)

    def test_more_trials_raise_the_bar(self):
        r = normal_returns(1500, mu=0.0006, seed=12)
        self.assertLess(sig.deflated_sharpe(r, 100)["deflated_sharpe"],
                        sig.deflated_sharpe(r, 2)["deflated_sharpe"])
        self.assertEqual(sig.expected_max_sharpe(1, 1.0), 0.0)

    def test_capm_recovers_known_alpha_and_beta(self):
        rng = np.random.default_rng(13)
        m = pd.Series(rng.normal(0.0004, 0.01, 5000))
        r = 0.0002 + 1.3 * m + pd.Series(rng.normal(0, 0.004, 5000))
        c = sig.capm(r, m)
        self.assertAlmostEqual(c["beta"], 1.3, delta=2 * c["beta_se"] + 1e-9)
        self.assertAlmostEqual(c["alpha_annual"], 0.0002 * 252, delta=2.5 * c["alpha_se_annual"])

    def test_ols_matches_numpy(self):
        rng = np.random.default_rng(14)
        X = np.column_stack([np.ones(300), rng.normal(size=300), rng.normal(size=300)])
        y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=300)
        fit = sig.ols(y, X)
        self.assertTrue(np.allclose(fit["beta"], np.linalg.lstsq(X, y, rcond=None)[0]))

    def test_newey_west_widens_errors_for_correlated_noise(self):
        rng = np.random.default_rng(15)
        n = 3000
        x = np.convolve(rng.normal(size=n + 20), np.ones(20) / 20, "valid")[:n]   # slow-moving
        e = np.convolve(rng.normal(size=n + 20), np.ones(20) / 20, "valid")[:n]
        X = np.column_stack([np.ones(n), x])
        self.assertGreater(sig.ols(X @ [0, 1] + e, X, hac_lags=20)["se"][1], sig.ols(X @ [0, 1] + e, X)["se"][1])

    def test_bootstrap_interval_covers_the_truth(self):
        r = normal_returns(2520, mu=0.0004, seed=16)
        b = sig.block_bootstrap(r, stat=lambda x: float(np.mean(x)), n_boot=1000)
        self.assertLess(b["low"], 0.0004)
        self.assertGreater(b["high"], 0.0004)


if __name__ == "__main__":
    unittest.main()


class CreditDataTests(unittest.TestCase):
    def tearDown(self):
        import sec_data
        sec_data.set_demo(False)
        sec_data._memory.clear()

    def test_latest_balance_sheet_takes_newest_value(self):
        import sec_data
        from unittest import mock

        frames = {  # (tag, period) -> rows of [cik, end, value]
            ("CommonStockSharesOutstanding", 0): [[1, "2026-09-30", 500.0]],
            ("CommonStockSharesOutstanding", 1): [[1, "2026-06-30", 400.0], [2, "2026-06-30", 90.0]],
            ("Liabilities", 0): [[1, "2026-09-30", 1000.0]],
            ("Liabilities", 1): [[1, "2026-06-30", 900.0], [2, "2026-06-30", 50.0]],
            ("EntityCommonStockSharesOutstanding", 0): [[2, "2026-10-20", 95.0], [3, "2026-10-20", 7.0]],
        }

        def fake_frame(taxonomy, tag, unit, period, max_age):
            return frames.get((tag, sec_data._recent_quarters(pd.Timestamp.today(), 6).index(period)), [])

        sec_data._memory.clear()
        with mock.patch.object(sec_data, "_frame", fake_frame), \
                mock.patch.object(sec_data, "cik_map", lambda: {"AAA": 1, "BBB": 2, "CCC": 3}):
            out = sec_data.latest_balance_sheet(["AAA", "BBB", "CCC"])
        self.assertEqual(out.loc["AAA", "shares"], 500.0)           # newest quarter wins
        self.assertEqual(out.loc["AAA", "liabilities"], 1000.0)
        self.assertEqual(out.loc["BBB", "shares"], 90.0)            # balance sheet preferred to cover page
        self.assertEqual(out.loc["CCC", "shares"], 7.0)             # cover page as the fallback
        self.assertTrue(np.isnan(out.loc["CCC", "liabilities"]))

    def test_merton_table_on_practice_data(self):
        import sec_data
        from data import load_prices

        sec_data.set_demo(True)
        tickers = ["AAPL", "KO", "JPM", "XOM"]
        _, closes = load_prices(tickers, "2024-01-01", demo=True)
        t = credit.merton_table(tickers, closes)
        self.assertEqual(sorted(t["ticker"]), sorted(tickers))
        self.assertTrue(t["pd_%"].between(0, 100).all())
        self.assertTrue(t["distance_to_default"].is_monotonic_increasing, "riskiest first")
        self.assertIn("financial", t.set_index("ticker").loc["JPM", "note"])


class VolatilityEstimateTests(unittest.TestCase):
    def prices(self, daily_sd, n, seed=0):
        r = np.random.default_rng(seed).normal(0, daily_sd, n)
        return pd.DataFrame({"X": 100 * np.exp(np.cumsum(r))}, index=pd.bdate_range("2020-01-01", periods=n))

    def test_each_method_recovers_a_constant_volatility(self):
        p = self.prices(0.02, 1500)
        true_annual = 0.02 * math.sqrt(252)
        for m in credit.VOL_METHODS:
            tol = 0.10 if m == "ewma" else 0.04     # EWMA uses fewer effective days, so it's noisier
            self.assertAlmostEqual(float(credit.volatility_by_method(p, m)["X"]), true_annual,
                                   delta=tol * true_annual * 3, msg=m)

    def test_ewma_reacts_to_a_calm_spell_fastest(self):
        stormy, calm = self.prices(0.04, 900, 1), self.prices(0.01, 100, 2)
        calm = calm * float(stormy["X"].iloc[-1] / calm["X"].iloc[0]) * 1.0001
        calm.index = pd.bdate_range(stormy.index[-1] + pd.offsets.BDay(1), periods=100)
        p = pd.concat([stormy, calm])
        v = {m: float(credit.volatility_by_method(p, m)["X"]) for m in credit.VOL_METHODS}
        self.assertLess(v["ewma"], v["1y"])
        self.assertLess(v["1y"], v["3y"])

    def test_ewma_weights_sum_to_about_seventy_percent_in_twenty_days(self):
        self.assertAlmostEqual(1 - credit.EWMA_LAMBDA ** 20, 0.71, places=2)

    def test_sensitivity_more_volatility_more_default_risk(self):
        calm = self.prices(0.01, 1000, 3)["X"]
        wild = self.prices(0.05, 1000, 4)["X"]
        a = credit.vol_sensitivity(calm, 100.0, 60.0)
        b = credit.vol_sensitivity(wild, 100.0, 60.0)
        self.assertEqual(len(a), 3)
        self.assertTrue((b["pd_%"].to_numpy() > a["pd_%"].to_numpy()).all())

    def test_sandisk_by_hand(self):
        """The study guide's hand calculation: leverage 34.7%, asset vol 81.2%, r = 4%, T = 1."""
        d2 = (math.log(1 / 0.347) + (0.04 - 0.812 ** 2 / 2)) / 0.812
        self.assertAlmostEqual(d2, 0.95, places=2)


class BalanceSheetDateTests(unittest.TestCase):
    def tearDown(self):
        import sec_data
        sec_data._memory.clear()

    def test_date_shown_when_liabilities_are_assets_minus_equity(self):
        import sec_data
        from unittest import mock

        idx = pd.bdate_range("2025-01-01", periods=300)
        closes = pd.DataFrame({"AAA": 50 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 300)))},
                              index=idx)
        sheet = pd.DataFrame({"shares": [1e8], "shares_date": [pd.Timestamp("2026-09-30")],
                              "liabilities": [np.nan], "liabilities_date": [pd.NaT],
                              "liabilities_current": [np.nan], "liabilities_current_date": [pd.NaT],
                              "assets": [9e9], "assets_date": [pd.Timestamp("2026-09-30")],
                              "equity": [3e9], "equity_date": [pd.Timestamp("2026-09-30")]}, index=["AAA"])
        with mock.patch.object(sec_data, "latest_balance_sheet", lambda tickers: sheet):
            t = credit.merton_table(["AAA"], closes)
        self.assertEqual(t.loc[0, "balance_sheet_date"], pd.Timestamp("2026-09-30"))
        self.assertAlmostEqual(t.loc[0, "debt_point_$bn"], 6.0)
