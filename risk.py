"""
risk.py — how much could this portfolio lose? Value at Risk, Expected Shortfall, and the
tests that check whether a VaR model can be trusted.

The questions a bank's market-risk team asks every day:
  * VaR (Value at Risk) at 99%: a loss we expect to be worse than on only 1 day in 100.
    "Our 1-day 99% VaR is 3%" = on 99 days out of 100, we lose less than 3%.
  * ES (Expected Shortfall) at 97.5% or 99%: on those bad days beyond the VaR, how bad on
    average? VaR says where the cliff edge is; ES says how deep the drop is. Regulators
    (Basel's FRTB rules) moved from VaR to ES because VaR ignores everything past the edge.
  * Backtesting: count the days the real loss was worse than the VaR forecast ("exceptions").
    A 99% VaR should be exceeded about 1% of the time: too many means the model
    underestimates risk; exceptions bunched together mean it reacts too slowly.

Three ways to estimate VaR, all from daily returns:
  historical       take the actual worst 1% of past days. No assumptions about the shape of
                   returns, but it only knows what already happened in the window.
  normal           assume returns follow a bell curve with the past mean and standard
                   deviation. Simple, but real returns have FAT TAILS (big moves happen more
                   often than the bell curve says), so it tends to understate extreme losses.
  cornish_fisher   the normal method, corrected for skewness (lopsidedness) and kurtosis (fat
                   tails) measured in the data.

Conventions: returns are fractions (0.01 = +1%); VaR and ES are reported as POSITIVE loss
fractions (0.03 = a 3% loss). `level` is the confidence level (0.99 = 99%).
Uses only numpy/pandas and Python's statistics.NormalDist, so every formula is visible here.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()   # the standard normal distribution: N.cdf, N.inv_cdf, N.pdf

METHODS = ("historical", "normal", "cornish_fisher")
METHOD_NAMES = {"historical": "Historical", "normal": "Normal (parametric)",
                "cornish_fisher": "Cornish-Fisher"}


# ---------------------------------------------------------------- returns
def daily_returns(values: pd.Series, deposits: pd.Series | None = None) -> pd.Series:
    """Daily returns of an account. With deposits, each day's deposit is left out first, so
    adding money doesn't look like a gain (the same time-weighting as backtest.metrics)."""
    if deposits is None:
        return values.pct_change().dropna()
    flows = deposits.reindex(values.index).fillna(0.0)
    return ((values - flows) / values.shift(1) - 1).dropna()


def _clean(r) -> pd.Series:
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 20:
        raise ValueError(f"Need at least 20 daily returns for a risk estimate (got {len(r)}).")
    return r


def _moments(r: pd.Series):
    """Mean, standard deviation, skewness and EXCESS kurtosis (0 for a normal distribution)."""
    return float(r.mean()), float(r.std(ddof=1)), float(r.skew()), float(r.kurt())


# ---------------------------------------------------------------- VaR and ES, one window
def var_historical(r, level=0.99) -> float:
    """The loss at the (1 - level) quantile of past returns. With 500 days at 99%, that's
    roughly the 5th-worst day (numpy interpolates between neighboring days)."""
    r = _clean(r)
    return -float(np.quantile(r.to_numpy(), 1 - level))


def es_historical(r, level=0.99) -> float:
    """Average loss on the days at or beyond the historical VaR."""
    r = _clean(r)
    q = np.quantile(r.to_numpy(), 1 - level)
    return -float(r[r <= q].mean())


def var_normal(r, level=0.99) -> float:
    """VaR = -(mean + z * sd), where z is the normal quantile (z = -2.326 at 99%)."""
    mu, sd, _, _ = _moments(_clean(r))
    return -(mu + N.inv_cdf(1 - level) * sd)


def es_normal(r, level=0.99) -> float:
    """For a normal distribution the average of the worst (1 - level) has a closed form:
    ES = -(mean - sd * pdf(z) / (1 - level)).  At 99% that's 2.665 standard deviations."""
    mu, sd, _, _ = _moments(_clean(r))
    z = N.inv_cdf(1 - level)
    return -(mu - sd * N.pdf(z) / (1 - level))


def cornish_fisher_z(z: float, skew: float, kurt: float) -> float:
    """Adjust a normal quantile z for skewness and excess kurtosis (Cornish-Fisher expansion).
    Negative skew (crashes bigger than rallies) and fat tails push the quantile further out."""
    return (z + (z ** 2 - 1) * skew / 6 + (z ** 3 - 3 * z) * kurt / 24
            - (2 * z ** 3 - 5 * z) * skew ** 2 / 36)


def var_cornish_fisher(r, level=0.99) -> float:
    mu, sd, s, k = _moments(_clean(r))
    return -(mu + cornish_fisher_z(N.inv_cdf(1 - level), s, k) * sd)


def es_cornish_fisher(r, level=0.99, steps=200) -> float:
    """ES is the average VaR over all levels beyond `level`:  ES = 1/(1-level) * ∫ VaR_u du.
    Done numerically with the midpoint rule over `steps` slices."""
    mu, sd, s, k = _moments(_clean(r))
    tail = 1 - level
    us = (np.arange(steps) + 0.5) / steps * tail           # midpoints of (0, 1 - level)
    zs = [cornish_fisher_z(N.inv_cdf(u), s, k) for u in us]
    return -(mu + sd * float(np.mean(zs)))


_FUNCS = {"historical": (var_historical, es_historical), "normal": (var_normal, es_normal),
          "cornish_fisher": (var_cornish_fisher, es_cornish_fisher)}


def var_es(r, level=0.99, method="historical") -> tuple[float, float]:
    var_f, es_f = _FUNCS[method]
    return var_f(r, level), es_f(r, level)


def risk_table(r, levels=(0.95, 0.99), value: float | None = None, horizon_days=1) -> pd.DataFrame:
    """VaR and ES for every method and level. With `value`, also in dollars.
    Multi-day numbers use the square-root-of-time rule (h-day loss ≈ 1-day loss × √h), which
    assumes days are independent and alike. That's the standard shortcut, and an assumption
    worth naming: in a crash, bad days cluster and √h understates the risk."""
    r = _clean(r)
    scale = math.sqrt(horizon_days)
    rows = []
    for method in METHODS:
        for level in levels:
            v, e = var_es(r, level, method)
            row = {"method": METHOD_NAMES[method], "level": f"{level:.1%}",
                   "VaR_%": 100 * v * scale, "ES_%": 100 * e * scale}
            if value is not None:
                row["VaR_$"] = value * v * scale
                row["ES_$"] = value * e * scale
            rows.append(row)
    return pd.DataFrame(rows)


def describe_returns(r) -> dict:
    """The shape of the return distribution, which decides which VaR method to trust."""
    r = _clean(r)
    mu, sd, s, k = _moments(r)
    jb = len(r) / 6 * (s ** 2 + k ** 2 / 4)    # Jarque-Bera: is this a bell curve? (chi-square, 2 df)
    return {"days": len(r), "mean_daily_%": 100 * mu, "sd_daily_%": 100 * sd,
            "annual_vol_%": 100 * sd * math.sqrt(252), "skewness": s, "excess_kurtosis": k,
            "jarque_bera": jb, "jarque_bera_p": math.exp(-jb / 2),
            "worst_day_%": 100 * float(r.min()), "best_day_%": 100 * float(r.max())}


# ---------------------------------------------------------------- rolling forecasts
def rolling_var(r, level=0.99, window=250, method="historical") -> pd.Series:
    """For each day, the VaR forecast made from the `window` days BEFORE it (shift(1): no
    look-ahead; the forecast for day t never uses day t). NaN until there's enough history."""
    r = pd.Series(r, dtype=float).dropna()
    roll = r.rolling(window)
    if method == "historical":
        out = -roll.quantile(1 - level)
    elif method == "normal":
        out = -(roll.mean() + N.inv_cdf(1 - level) * roll.std())
    elif method == "cornish_fisher":
        z = N.inv_cdf(1 - level)
        s, k = roll.skew(), roll.kurt()
        zcf = z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36
        out = -(roll.mean() + zcf * roll.std())
    else:
        raise ValueError(f"Unknown method {method!r} (choices: {', '.join(METHODS)})")
    return out.shift(1).rename(f"VaR {level:.0%} ({METHOD_NAMES[method]})")


# ---------------------------------------------------------------- backtesting tests
def _chi2_sf(x: float, df: int) -> float:
    """P(chi-square > x) for 1 or 2 degrees of freedom, the only ones needed here."""
    x = max(x, 0.0)
    if df == 1:
        return math.erfc(math.sqrt(x / 2))
    if df == 2:
        return math.exp(-x / 2)
    raise ValueError("df must be 1 or 2")


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec_pof(exceptions: int, n: int, level=0.99) -> dict:
    """Kupiec's Proportion-Of-Failures test (1995).

    If the model is right, each day is an exception with probability p = 1 - level, so the
    count follows a binomial distribution. The likelihood ratio compares "the rate is p" with
    "the rate is what we actually saw (x/n)":
        LR = -2 ln[ p^x (1-p)^(n-x) / (x/n)^x (1-x/n)^(n-x) ]   ~ chi-square with 1 df.
    Small p-value (< 0.05) = the exception rate is too far from p, in either direction:
    too many means risk is underestimated, too few means the model is needlessly cautious."""
    p, x = 1 - level, int(exceptions)
    if n <= 0:
        raise ValueError("n must be positive")
    phat = x / n
    lr = -2 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - phat) - _xlogy(x, phat))
    return {"exceptions": x, "days": n, "expected": n * p, "rate_%": 100 * phat, "LR": lr,
            "p_value": _chi2_sf(lr, 1), "reject_at_5%": _chi2_sf(lr, 1) < 0.05}


def christoffersen_independence(hits) -> dict:
    """Christoffersen's independence test (1998): are exceptions bunched together?

    Count transitions between consecutive days: n01 = calm day followed by an exception,
    n11 = exception followed by another exception, and so on. If exceptions are independent,
    the chance of an exception tomorrow shouldn't depend on whether there was one today.
    Bunching means the model is slow to notice when markets turn stormy."""
    h = np.asarray(hits, dtype=bool)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum(~prev & ~cur)); n01 = int(np.sum(~prev & cur))
    n10 = int(np.sum(prev & ~cur)); n11 = int(np.sum(prev & cur))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    log_l0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    log_l1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = max(-2 * (log_l0 - log_l1), 0.0)
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11,
            "p_exception_after_calm": pi01, "p_exception_after_exception": pi11,
            "LR": lr, "p_value": _chi2_sf(lr, 1), "reject_at_5%": _chi2_sf(lr, 1) < 0.05}


def binom_cdf(x: int, n: int, p: float) -> float:
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(0, x + 1))


BASEL_PLUS_FACTOR = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}   # 250 days at 99%


def traffic_light(exceptions: int, n=250, level=0.99) -> dict:
    """The Basel Committee's traffic light (1996) for 99% VaR models.

    Zones come from the binomial distribution: if the model were right, how likely is a count
    this high? Green while that cumulative probability is under 95%, yellow under 99.99%,
    red beyond. With 250 days: green 0-4 exceptions, yellow 5-9, red 10 or more. Banks in the
    yellow or red zone must hold more capital (a bigger multiplier on their VaR)."""
    cum = binom_cdf(int(exceptions), n, 1 - level)
    zone = "green" if cum < 0.95 else "yellow" if cum < 0.9999 else "red"
    out = {"zone": zone, "cumulative_probability": cum}
    if n == 250 and abs(level - 0.99) < 1e-9:
        out["capital_multiplier"] = 3 + (1.0 if zone == "red" else BASEL_PLUS_FACTOR.get(int(exceptions), 0.0))
    return out


def backtest_var(r, level=0.99, window=250, method="historical") -> dict:
    """Forecast VaR every day from the previous `window` days, then compare with what happened.
    Returns the daily table plus every test: Kupiec, Christoffersen, their combination
    (conditional coverage), and the Basel traffic light on the most recent 250 days."""
    r = pd.Series(r, dtype=float).dropna()
    var = rolling_var(r, level, window, method)
    table = pd.DataFrame({"return": r, "var": var}).dropna()
    if len(table) < 20:
        raise ValueError(f"Not enough history to backtest: need more than {window + 20} days of returns.")
    table["exception"] = table["return"] < -table["var"]
    x, n = int(table["exception"].sum()), len(table)
    pof = kupiec_pof(x, n, level)
    ind = christoffersen_independence(table["exception"])
    cc_lr = pof["LR"] + ind["LR"]
    last = table.tail(250)
    return {"table": table, "level": level, "method": method, "window": window,
            "kupiec": pof, "independence": ind,
            "conditional_coverage": {"LR": cc_lr, "p_value": _chi2_sf(cc_lr, 2),
                                     "reject_at_5%": _chi2_sf(cc_lr, 2) < 0.05},
            "traffic_light": {**traffic_light(int(last["exception"].sum()), len(last), level),
                              "exceptions": int(last["exception"].sum()), "days": len(last)}}


def compare_backtests(r, level=0.99, window=250) -> pd.DataFrame:
    """Backtest every VaR method on the same returns: the model-validation summary table."""
    rows = []
    for m in METHODS:
        b = backtest_var(r, level, window, m)
        rows.append({"method": METHOD_NAMES[m], "exceptions": b["kupiec"]["exceptions"],
                     "expected": b["kupiec"]["expected"], "days": b["kupiec"]["days"],
                     "kupiec_p": b["kupiec"]["p_value"], "independence_p": b["independence"]["p_value"],
                     "cond_coverage_p": b["conditional_coverage"]["p_value"],
                     "last_250_exceptions": b["traffic_light"]["exceptions"],
                     "traffic_light": b["traffic_light"]["zone"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- a portfolio held today
def portfolio_weights(holdings: dict, prices: pd.Series, cash: float = 0.0) -> dict:
    """Share of the account in each stock (and cash, under the key "CASH")."""
    values = {t: q * float(prices[t]) for t, q in holdings.items()
              if t in prices.index and pd.notna(prices[t]) and q > 0}
    total = sum(values.values()) + cash
    if total <= 0:
        return {}
    out = {t: v / total for t, v in values.items()}
    if cash > 0:
        out["CASH"] = cash / total
    return out


def historical_simulation(weights: dict, closes: pd.DataFrame, days: int | None = 500) -> pd.Series:
    """'What if I had held TODAY's portfolio over the last `days` days?' Each past day's return
    of each stock, weighted by today's weights. This is how most banks compute VaR: current
    positions, historical market moves. Cash earns 0. Stocks without the full history are
    left out and the rest scaled up (see coverage in the result's attrs).
    days=None: every day on which ALL the holdings traded (the longest common history)."""
    rets = closes.pct_change().iloc[1:]
    names = [t for t in weights if t != "CASH" and t in rets.columns]
    rets = rets[names].dropna() if days is None else rets.iloc[-days:]
    usable = [t for t in names if rets[t].notna().all()]
    stock_weight = sum(weights[t] for t in names)
    covered = sum(weights[t] for t in usable)
    if not usable:
        raise ValueError("None of the holdings has enough price history.")
    scale = stock_weight / covered if covered else 1.0
    w = pd.Series({t: weights[t] * scale for t in usable})
    pnl = (rets[usable] * w).sum(axis=1).rename("portfolio")
    pnl.attrs["coverage"] = covered / stock_weight if stock_weight else 1.0
    pnl.attrs["left_out"] = sorted(set(names) - set(usable))
    return pnl


def var_contributions(weights: dict, closes: pd.DataFrame, level=0.99, days=500) -> pd.DataFrame:
    """Which holdings the risk comes from (Euler allocation of normal VaR).

    Portfolio sd = √(wᵀΣw), with Σ the covariance of daily returns. Each holding's share is
    w_i × (Σw)_i / σ_p, and these add up exactly to the portfolio's sd. Multiply by |z| for
    VaR. A stock can be 20% of the money but 35% of the risk if it's jumpy and moves with
    the rest. "Standalone" is the stock's VaR on its own; the gap between the sum of the
    standalone numbers and the portfolio VaR is the benefit of diversification."""
    rets = closes.pct_change().iloc[1:].iloc[-days:]
    names = [t for t in weights if t != "CASH" and t in rets.columns and rets[t].notna().all()]
    if not names:
        return pd.DataFrame()
    w = np.array([weights[t] for t in names])
    cov = rets[names].cov().to_numpy()
    sigma_p = math.sqrt(float(w @ cov @ w))
    z = -N.inv_cdf(1 - level)
    component = w * (cov @ w) / sigma_p * z
    standalone = w * np.sqrt(np.diag(cov)) * z
    total = float(component.sum())
    out = pd.DataFrame({"weight_%": 100 * w, "VaR_contribution_%": 100 * component,
                        "share_of_risk_%": 100 * component / total,
                        "standalone_VaR_%": 100 * standalone}, index=names)
    out.attrs["portfolio_var_%"] = 100 * total
    out.attrs["diversification_benefit_%"] = 100 * (float(standalone.sum()) - total)
    return out.sort_values("share_of_risk_%", ascending=False)


STRESS_SCENARIOS = {   # name: (first day, last day) of a real market episode
    "2008 financial crisis": ("2008-09-12", "2009-03-09"),
    "2011 US downgrade": ("2011-07-22", "2011-08-10"),
    "2018 Q4 sell-off": ("2018-09-20", "2018-12-24"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-01-03", "2022-10-12"),
}


def stress_test(weights: dict, closes: pd.DataFrame, scenarios=STRESS_SCENARIOS) -> pd.DataFrame:
    """Replay real crashes on today's portfolio: each stock's price change over the episode,
    weighted by today's weights. Stocks that didn't trade back then are left out, and
    `coverage` says how much of the portfolio the number covers."""
    rows = []
    stock_w = {t: v for t, v in weights.items() if t != "CASH"}
    cash_w = weights.get("CASH", 0.0)
    for name, (a, b) in scenarios.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if closes.index[0] > a or closes.index[-1] < b:
            rows.append({"scenario": name, "from": a.date(), "to": b.date(), "portfolio_%": np.nan,
                         "coverage_%": 0.0, "note": "outside the downloaded price history"})
            continue
        start = closes.loc[:a].iloc[-1]
        end = closes.loc[:b].iloc[-1]
        moves = {t: float(end[t] / start[t] - 1) for t in stock_w
                 if t in closes.columns and pd.notna(start[t]) and pd.notna(end[t])}
        covered = sum(stock_w[t] for t in moves)
        if covered == 0:
            rows.append({"scenario": name, "from": a.date(), "to": b.date(), "portfolio_%": np.nan,
                         "coverage_%": 0.0, "note": "none of the holdings traded then"})
            continue
        scale = (1 - cash_w) / covered
        port = sum(stock_w[t] * scale * m for t, m in moves.items())
        worst = min(moves, key=moves.get)
        rows.append({"scenario": name, "from": a.date(), "to": b.date(), "portfolio_%": 100 * port,
                     "coverage_%": 100 * covered / max(1 - cash_w, 1e-12),
                     "note": f"worst holding: {worst} {100 * moves[worst]:+.0f}%"})
    return pd.DataFrame(rows)
