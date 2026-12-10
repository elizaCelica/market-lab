"""
credit.py — how likely is a company to default? The Merton model (1974), from stock prices.

THE IDEA
A company owns assets worth V and owes debt D, due at time T. At T:
  * if V > D, the lenders are paid in full and the shareholders keep V - D;
  * if V < D, the company defaults: lenders take the assets, shareholders get nothing.
So the shareholders' payoff is max(V - D, 0), exactly the payoff of a CALL OPTION on the
company's assets with strike price D. That means the Black-Scholes formula prices the stock:

    E = V·N(d1) - D·e^(-rT)·N(d2)
    d1 = [ln(V/D) + (r + σV²/2)·T] / (σV·√T),     d2 = d1 - σV·√T

We can SEE the stock's value E (price × shares) and its volatility σE (from daily prices),
and the balance sheet tells us D. We CAN'T see the assets' value V or their volatility σV.
A second equation links the two volatilities (Itô's lemma: the stock moves N(d1) times as
much as the assets, in dollars):

    σE·E = N(d1)·σV·V

Two equations, two unknowns (V, σV): solve them, then
    distance to default  DD = d2   (how many standard deviations the assets are above the debt)
    probability of default PD = N(-d2)

The debt's value is what's left: B = V - E. Comparing B with the risk-free value of the
promised payment, D·e^(-rT), gives the yield spread lenders should demand.

CAVEATS (good to say out loud in an interview)
  * N(-d2) is a RISK-NEUTRAL probability (it uses r, not the assets' real expected return),
    so it's best for ranking companies, not as a literal forecast. Moody's KMV maps DD to
    real-world default rates using historical data instead.
  * All debt is treated as one payment due in T years. KMV's "default point" (short-term debt
    + half the long-term debt) is a common fix and is the default here.
  * Banks and insurers: deposits and policy reserves count as liabilities, so their leverage
    looks huge and the PD is overstated. Merton-style models usually leave financials out.
  * Equity volatility is a backward-looking estimate, and the answer is very sensitive to it: the
    PD rises with volatility twice (it's the denominator of d2, and -σ²/2 drags the drift down).
    Choose 1 year, 3 years or EWMA (VOL_METHODS) and compare with vol_sensitivity().
Not investment advice.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

N = NormalDist()
LGD_BASEL = 0.45   # Basel's foundation-IRB loss given default for senior unsecured loans


# ---------------------------------------------------------------- Black-Scholes
def d1_d2(S, K, r, sigma, T):
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_call(S, K, r, sigma, T) -> float:
    """Black-Scholes price of a European call. (Hull's example: S=42, K=40, r=10%, σ=20%,
    T=0.5 gives 4.76; the tests check this.)"""
    d1, d2 = d1_d2(S, K, r, sigma, T)
    return S * N.cdf(d1) - K * math.exp(-r * T) * N.cdf(d2)


def bs_put(S, K, r, sigma, T) -> float:
    d1, d2 = d1_d2(S, K, r, sigma, T)
    return K * math.exp(-r * T) * N.cdf(-d2) - S * N.cdf(-d1)


# ---------------------------------------------------------------- Merton
def merton_solve(E: float, sigma_E: float, D: float, r: float = 0.04, T: float = 1.0,
                 tol: float = 1e-10, max_iter: int = 500) -> dict:
    """Solve the two Merton equations for asset value V and asset volatility σV.

    Method (simple and easy to check):
      start with V = E + D·e^(-rT) and σV = σE·E/V (as if the debt were riskless);
      repeat: find the V that makes the Black-Scholes price equal E (Newton's method, using
              dE/dV = N(d1)), then update σV = σE·E / (N(d1)·V);
      until σV stops changing."""
    if E <= 0 or D <= 0 or sigma_E <= 0 or T <= 0:
        raise ValueError("E, D, sigma_E and T must all be positive.")
    pv_debt = D * math.exp(-r * T)
    V = E + pv_debt
    sigma_V = sigma_E * E / V
    for iteration in range(1, max_iter + 1):
        for _ in range(100):                       # Newton: solve bs_call(V) = E for V
            d1, d2 = d1_d2(V, D, r, sigma_V, T)
            f = V * N.cdf(d1) - pv_debt * N.cdf(d2) - E
            step = f / max(N.cdf(d1), 1e-12)
            V = max(V - step, E * (1 + 1e-12))     # assets are always worth at least the stock
            if abs(step) < tol * V:
                break
        d1, d2 = d1_d2(V, D, r, sigma_V, T)
        new_sigma = sigma_E * E / (N.cdf(d1) * V)
        if abs(new_sigma - sigma_V) < tol:
            sigma_V = new_sigma
            break
        sigma_V = new_sigma
    else:
        raise ArithmeticError("Merton solver didn't converge.")
    d1, d2 = d1_d2(V, D, r, sigma_V, T)
    debt_value = V - E
    expected_loss = 1 - debt_value / pv_debt          # share of the promised payment lenders expect to lose
    pd_ = N.cdf(-d2)
    spread = max(-math.log(debt_value / D) / T - r, 0.0)   # yield on the debt minus the risk-free rate
    return {"asset_value": V, "asset_vol": sigma_V, "d1": d1, "d2": d2,
            "distance_to_default": d2, "pd": pd_, "debt_value": debt_value,
            "expected_loss": expected_loss, "recovery": 1 - expected_loss / pd_ if pd_ > 0 else 1.0,
            "spread": spread, "leverage": D / V, "iterations": iteration}


def default_point(liabilities: float, current: float | None, rule: str = "kmv") -> float:
    """The debt level that counts as 'default'. "kmv": short-term liabilities plus half of the
    long-term ones (long-term debt isn't due within the year). "total": all liabilities."""
    if rule == "total" or current is None or not np.isfinite(current) or current > liabilities:
        return liabilities
    return current + 0.5 * (liabilities - current)


VOL_METHODS = {   # key: (label, description)
    "1y": ("1 year", "Standard deviation of the last 252 daily returns. Reacts to the past year only."),
    "3y": ("3 years", "Standard deviation of the last 756 daily returns. Steadier; slower to notice change."),
    "ewma": ("EWMA (recent-weighted)", "RiskMetrics: each day's weight shrinks by λ = 0.94 per day back, so the "
                                       "last month or two count most. Reacts fastest to calm or stormy spells."),
}
EWMA_LAMBDA = 0.94


def equity_volatility(closes: pd.DataFrame, window: int = 252, method: str = "window") -> pd.Series:
    """Annualized volatility of daily log returns.
    method "window": the plain standard deviation of the last `window` days.
    method "ewma": exponentially weighted (RiskMetrics):  σ²_t = λ·σ²_(t-1) + (1-λ)·r²_(t-1).
    Unrolled, day k back gets weight (1-λ)·λ^k: with λ = 0.94 the last 20 days carry about 70%."""
    logret = np.log(closes / closes.shift(1))
    if method == "ewma":
        var = (logret ** 2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean().iloc[-1]
        return np.sqrt(var * 252)
    return logret.iloc[-window:].std() * math.sqrt(252)


def volatility_by_method(closes: pd.DataFrame, method: str = "1y") -> pd.Series:
    if method == "1y":
        return equity_volatility(closes, 252)
    if method == "3y":
        return equity_volatility(closes, 756)
    if method == "ewma":
        return equity_volatility(closes, method="ewma")
    raise ValueError(f"Unknown volatility method {method!r} (choices: {', '.join(VOL_METHODS)})")


def vol_sensitivity(price_history: pd.Series, market_cap: float, debt_point: float,
                    r: float = 0.04, T: float = 1.0) -> pd.DataFrame:
    """The same company under each volatility estimate, everything else held fixed: how much does
    this ONE assumption move the answer? (A sensitivity analysis, routine in model validation.)"""
    rows = []
    frame = price_history.to_frame("p").dropna()
    for key, (label, _) in VOL_METHODS.items():
        vol = float(volatility_by_method(frame, key)["p"])
        try:
            m = merton_solve(market_cap, vol, debt_point, r, T)
            rows.append({"volatility estimate": label, "equity_vol_%": 100 * vol, "asset_vol_%": 100 * m["asset_vol"],
                         "distance_to_default": m["distance_to_default"], "pd_%": 100 * m["pd"]})
        except (ValueError, ArithmeticError):
            rows.append({"volatility estimate": label, "equity_vol_%": 100 * vol})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- a whole stock list
def merton_table(tickers, closes: pd.DataFrame, r: float = 0.04, T: float = 1.0, rule: str = "kmv",
                 vol_method: str = "1y", lgd: float = LGD_BASEL, loan: float = 1000.0) -> pd.DataFrame:
    """Merton estimates for every ticker with the data needed. Rows sorted riskiest first.
    The last columns ask: "if I lent `loan` dollars to each company for T years, what's my
    expected loss?"  EL = PD × LGD × EAD (the standard bank formula)."""
    import sec_data

    tickers = [t for t in tickers if t in closes.columns]
    sheet = sec_data.latest_balance_sheet(tickers)
    vol = volatility_by_method(closes[tickers], vol_method)
    price = closes[tickers].ffill().iloc[-1]
    try:
        from news import sector_of
        sectors = sector_of(tickers)
    except Exception:
        sectors = {}
    rows = []
    for t in tickers:
        row = {"ticker": t, "sector": sectors.get(t, ""), "price": float(price[t]),
               "equity_vol_%": 100 * float(vol[t]) if pd.notna(vol[t]) else np.nan, "note": ""}
        b = sheet.loc[t] if t in sheet.index else None
        shares = b["shares"] if b is not None else np.nan
        if sec_data.is_demo() and b is not None and not np.isfinite(shares) and np.isfinite(b["equity"]):
            shares = 2 * b["equity"] / float(price[t])          # practice data: market cap = 2× book
        liab = b["liabilities"] if b is not None else np.nan
        if b is not None and not np.isfinite(liab) and np.isfinite(b["assets"]) and np.isfinite(b["equity"]):
            liab = b["assets"] - b["equity"]
        if not (np.isfinite(shares) and np.isfinite(liab) and np.isfinite(row["equity_vol_%"])):
            row["note"] = "missing SEC data (share count or liabilities)"
            rows.append(row)
            continue
        E = shares * row["price"]
        D = default_point(liab, b["liabilities_current"], rule)
        dates = [b.get(f"{f}_date") for f in ("liabilities", "assets", "equity")]
        dates = [d for d in dates if d is not None and pd.notna(d)]
        row.update({"market_cap_$bn": E / 1e9, "debt_point_$bn": D / 1e9,
                    "balance_sheet_date": max(dates) if dates else pd.NaT})
        try:
            m = merton_solve(E, row["equity_vol_%"] / 100, D, r, T)
        except (ValueError, ArithmeticError) as e:
            row["note"] = str(e)
            rows.append(row)
            continue
        row.update({"asset_vol_%": 100 * m["asset_vol"], "leverage_%": 100 * m["leverage"],
                    "distance_to_default": m["distance_to_default"], "pd_%": 100 * m["pd"],
                    "spread_bp": 1e4 * m["spread"],
                    "expected_loss_$": m["pd"] * lgd * loan})
        notes = []
        if vol_method == "3y" and closes[t].iloc[-756:].notna().sum() < 700:
            notes.append(f"only {int(closes[t].iloc[-756:].notna().sum())} days of prices, not 3 years")
        if row["sector"] == "Financials":
            notes.append("financial company: deposits/reserves count as debt, so PD is overstated")
        book = b["equity"]
        if np.isfinite(book) and book > 0 and not 0.05 < E / book < 150:
            notes.append(f"market cap is {E / book:.0f}× book value: check the share count (stock split?)")
        row["note"] = "; ".join(notes)
        rows.append(row)
    cols = ["ticker", "sector", "price", "market_cap_$bn", "debt_point_$bn", "equity_vol_%", "asset_vol_%",
            "leverage_%", "distance_to_default", "pd_%", "spread_bp", "expected_loss_$",
            "balance_sheet_date", "note"]
    out = pd.DataFrame(rows).reindex(columns=cols)
    return out.sort_values("distance_to_default", na_position="last", kind="mergesort").reset_index(drop=True)
