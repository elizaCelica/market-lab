"""
significance.py — is a backtest result real, or could it be luck?

A strategy that beat the market over 10 years might just have been lucky. These tools put a
margin of error on the numbers, the way a statistician would:

  * Sharpe ratio standard error (Lo 2002; Mertens 2002): the Sharpe ratio is an ESTIMATE
    from a sample of days, so it has a margin of error. Fat tails and negative skew widen it.
  * Probabilistic Sharpe Ratio (Bailey & López de Prado 2012): the probability that the TRUE
    Sharpe ratio is above a benchmark (e.g. 0, or the market's), given the sample.
  * Deflated Sharpe Ratio (Bailey & López de Prado 2014): the same, after accounting for how
    many settings you tried. Try 50 settings and the best one looks good by luck alone; the
    DSR raises the bar to the Sharpe you'd expect from the luckiest of 50 useless strategies.
  * Minimum track record length: how many days of history you'd need before a Sharpe this
    size is convincingly above the benchmark.
  * Block bootstrap: resample the actual daily returns in blocks (to keep streaks and calm/
    stormy spells together) thousands of times to get a confidence interval for any number.
  * CAPM regression: strategy return = alpha + beta × market return + noise. Beta is how much
    of the result is just riding the market; alpha is what's left. Standard errors use
    Newey-West, which allows for day-to-day correlation in the noise.

Conventions: `r` = daily simple returns (fractions); 252 trading days per year.
Only numpy/pandas and statistics.NormalDist.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()
DAYS = 252
EULER_GAMMA = 0.5772156649015329


def _clean(r) -> pd.Series:
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 30:
        raise ValueError(f"Need at least 30 daily returns (got {len(r)}).")
    return r


def _shape(r: pd.Series):
    """Per-day Sharpe, skewness, and kurtosis (NOT excess: 3 for a normal distribution)."""
    sd = r.std(ddof=1)
    if sd == 0:
        raise ValueError("Returns never change, so the Sharpe ratio is undefined.")
    return float(r.mean() / sd), float(r.skew()), float(r.kurt()) + 3


def _sharpe_variance_factor(sr, skew, kurt):
    """1 - skew·SR + (kurt-1)/4·SR²: how much fat tails and skew inflate the Sharpe's variance
    compared with nice normal returns (where it would be 1 + SR²/2)."""
    return max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12)


# ---------------------------------------------------------------- Sharpe ratio and its error
def sharpe_ratio(r, rf_annual: float = 0.0) -> float:
    """Annualized Sharpe ratio: mean daily excess return / its standard deviation, × √252."""
    r = _clean(r) - rf_annual / DAYS
    return float(r.mean() / r.std(ddof=1) * math.sqrt(DAYS))


def sharpe_standard_error(r) -> float:
    """Standard error of the ANNUALIZED Sharpe ratio, allowing for skew and fat tails."""
    r = _clean(r)
    sr, skew, kurt = _shape(r)
    return math.sqrt(_sharpe_variance_factor(sr, skew, kurt) / (len(r) - 1)) * math.sqrt(DAYS)


def sharpe_confidence_interval(r, level=0.95) -> tuple[float, float, float]:
    """(Sharpe, lower, upper). A range that includes 0 means "can't rule out no skill"."""
    sr, se = sharpe_ratio(r), sharpe_standard_error(r)
    z = N.inv_cdf(0.5 + level / 2)
    return sr, sr - z * se, sr + z * se


def probabilistic_sharpe(r, benchmark_sharpe: float = 0.0) -> float:
    """P(true Sharpe > benchmark_sharpe), both ANNUALIZED.
    PSR = N( (SR - SR*)·√(n-1) / √(1 - skew·SR + (kurt-1)/4·SR²) ), using per-day Sharpes."""
    r = _clean(r)
    sr, skew, kurt = _shape(r)
    target = benchmark_sharpe / math.sqrt(DAYS)
    return N.cdf((sr - target) * math.sqrt(len(r) - 1) / math.sqrt(_sharpe_variance_factor(sr, skew, kurt)))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """The best Sharpe you'd expect from `n_trials` strategies with NO real skill, whose
    measured Sharpes vary with `sharpe_variance` (same units as the result).
    E[max] ≈ √V·[(1-γ)·Φ⁻¹(1-1/N) + γ·Φ⁻¹(1-1/(N·e))], γ = Euler's constant."""
    if n_trials <= 1:
        return 0.0
    return math.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * N.inv_cdf(1 - 1 / n_trials)
                                         + EULER_GAMMA * N.inv_cdf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(r, n_trials: int, trial_sharpes=None) -> dict:
    """Probability the strategy's true Sharpe beats the luckiest of `n_trials` skill-less tries.

    `trial_sharpes`: the annualized Sharpes of everything you tried (e.g. every combination in
    the settings grid). Their spread sets how big a lucky Sharpe can get. Without them, the
    spread a zero-skill strategy would show over this many days is used (Var ≈ 1/n per day)."""
    r = _clean(r)
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var_daily = float(np.var(np.asarray(trial_sharpes, dtype=float) / math.sqrt(DAYS), ddof=1))
    else:
        var_daily = 1 / len(r)
    hurdle = expected_max_sharpe(n_trials, var_daily) * math.sqrt(DAYS)
    return {"sharpe": sharpe_ratio(r), "trials": n_trials, "luck_hurdle": hurdle,
            "deflated_sharpe": probabilistic_sharpe(r, hurdle)}


def minimum_track_record(r, benchmark_sharpe: float = 0.0, confidence=0.95) -> float:
    """Days of history needed to be `confidence` sure the true Sharpe beats the benchmark.
    MinTRL = 1 + (1 - skew·SR + (kurt-1)/4·SR²)·(z / (SR - SR*))². inf if SR <= SR*."""
    r = _clean(r)
    sr, skew, kurt = _shape(r)
    target = benchmark_sharpe / math.sqrt(DAYS)
    if sr <= target:
        return math.inf
    z = N.inv_cdf(confidence)
    return 1 + _sharpe_variance_factor(sr, skew, kurt) * (z / (sr - target)) ** 2


# ---------------------------------------------------------------- bootstrap
def annual_return(r) -> float:
    r = np.asarray(r, dtype=float)
    return float(np.prod(1 + r) ** (DAYS / len(r)) - 1)


def block_bootstrap(r, stat=annual_return, n_boot=2000, block=21, level=0.95, seed=0) -> dict:
    """Confidence interval for any statistic by the circular block bootstrap.

    Build n_boot fake histories, each made of randomly chosen blocks of `block` consecutive
    real days (wrapping around the end), compute the statistic on each, and take the middle
    `level` of the results. Blocks keep volatility clusters together, which plain day-by-day
    resampling would break up (and would then make the result look more certain than it is)."""
    x = _clean(r).to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    samples = np.array([stat(x[i]) for i in idx])
    lo, hi = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": stat(x), "low": float(lo), "high": float(hi), "level": level,
            "share_above_zero": float(np.mean(samples > 0)), "samples": samples}


# ---------------------------------------------------------------- regression
def ols(y, X, hac_lags: int = 0) -> dict:
    """Least squares y = Xβ + e, with plain or Newey-West (HAC) standard errors.

    β = (XᵀX)⁻¹Xᵀy.  Plain errors assume the noise is independent with constant variance.
    Newey-West: Var(β) = (XᵀX)⁻¹ S (XᵀX)⁻¹, where S adds up the noise's covariance with its
    own past (up to `hac_lags` days), down-weighted linearly (Bartlett weights)."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    e = y - X @ beta
    if hac_lags > 0:
        xe = X * e[:, None]
        S = xe.T @ xe
        for lag in range(1, hac_lags + 1):
            w = 1 - lag / (hac_lags + 1)
            G = xe[lag:].T @ xe[:-lag]
            S += w * (G + G.T)
        cov = xtx_inv @ S @ xtx_inv * n / (n - k)
    else:
        cov = xtx_inv * float(e @ e) / (n - k)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = np.array([2 * (1 - N.cdf(abs(v))) for v in t])   # normal approximation: fine for n > 100
    r2 = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    return {"beta": beta, "se": se, "t": t, "p": p, "r2": r2, "resid": e, "n": n}


def capm(strategy_r, market_r, rf_annual: float = 0.0, hac_lags: int = 5) -> dict:
    """Regress the strategy's daily excess returns on the market's.
    alpha (annualized): return not explained by market exposure. beta: market exposure
    (1 = moves with the market, 1.3 = 30% more). Information ratio = alpha / tracking error."""
    df = pd.concat([pd.Series(strategy_r, dtype=float), pd.Series(market_r, dtype=float)], axis=1).dropna()
    if len(df) < 30:
        raise ValueError("Need at least 30 overlapping days.")
    y = df.iloc[:, 0].to_numpy() - rf_annual / DAYS
    m = df.iloc[:, 1].to_numpy() - rf_annual / DAYS
    fit = ols(y, np.column_stack([np.ones(len(m)), m]), hac_lags)
    tracking_error = float(np.std(fit["resid"], ddof=2) * math.sqrt(DAYS))
    alpha_annual = float(fit["beta"][0] * DAYS)
    return {"alpha_annual": alpha_annual, "alpha_se_annual": float(fit["se"][0] * DAYS),
            "alpha_t": float(fit["t"][0]), "alpha_p": float(fit["p"][0]),
            "beta": float(fit["beta"][1]), "beta_se": float(fit["se"][1]),
            "beta_t_vs_1": float((fit["beta"][1] - 1) / fit["se"][1]),
            "r2": fit["r2"], "tracking_error": tracking_error,
            "information_ratio": alpha_annual / tracking_error if tracking_error > 0 else float("nan"),
            "days": fit["n"]}


# ---------------------------------------------------------------- one report
def report(r, market_r=None, n_trials: int = 1, trial_sharpes=None, seed=0) -> dict:
    """Everything above for one return series, ready for the app or the command line."""
    r = _clean(r)
    sr, lo, hi = sharpe_confidence_interval(r)
    out = {"days": len(r), "sharpe": sr, "sharpe_low": lo, "sharpe_high": hi,
           "sharpe_se": sharpe_standard_error(r), "psr_vs_0": probabilistic_sharpe(r, 0.0),
           "min_track_record_days": minimum_track_record(r, 0.0)}
    boot = block_bootstrap(r, seed=seed)
    out.update({"annual_return": boot["estimate"], "annual_return_low": boot["low"],
                "annual_return_high": boot["high"]})
    if n_trials > 1:
        out["deflated"] = deflated_sharpe(r, n_trials, trial_sharpes)
    if market_r is not None:
        m = _clean(market_r)
        out["market_sharpe"] = sharpe_ratio(m)
        out["psr_vs_market"] = probabilistic_sharpe(r, out["market_sharpe"])
        out["capm"] = capm(r, m)
        diff = pd.concat([r, m], axis=1).dropna()
        excess = diff.iloc[:, 0] - diff.iloc[:, 1]
        b = block_bootstrap(excess, stat=lambda x: float(np.mean(x) * DAYS), seed=seed)
        out.update({"excess_vs_market": b["estimate"], "excess_low": b["low"], "excess_high": b["high"],
                    "excess_share_above_zero": b["share_above_zero"]})
    return out
