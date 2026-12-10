"""
backtest.py — "test-run purchases" over the past.

Pretend you started with $X on some past date and did exactly what a strategy
said on every rebalance day. How much would you have now, and how does that
compare with just buying the S&P 500 (SPY) and holding it?

Rules the simulation follows, and why:
  * Decide at day T's close, trade at day T+1's OPEN: no peeking at the future.
  * Every trade pays a small cost (default 0.05%): real fills are never perfect
    (bid/ask spread, price moving while your order fills).
  * Rebalance every N trading days: trading daily mostly racks up costs.
  * Money is split by the sizing method (sizing.py): evenly, or less in jumpy stocks.
  * Adjustments smaller than 5% of a position are skipped: not worth the cost.
  * Fractional shares by default (most big brokers allow them); whole-shares
    mode shows what happens with a small budget and $400 stocks.
  * Optional monthly deposits ("Add each month"): on the first trading day of each month the
    money arrives and is spent at that day's open on whatever is furthest BELOW its target
    share (buying only). The yardsticks get the same deposits (more SPY / more of your list).
    Returns are then measured "time-weighted": each day's gain excludes that day's deposit, so
    adding money doesn't look like profit.
  * Optional "never sell": the strategy only ever buys, with the starting money and the
    deposits. Its preferences then steer only where NEW money goes, which keeps taxes as low
    as plain buy-and-hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

import sizing
from strategies import BENCHMARK, Strategy


@dataclass
class BacktestResult:
    equity: pd.Series          # strategy account value at each day's close
    benchmark: pd.Series       # SPY buy-and-hold account value
    values_benchmark: pd.Series  # your filtered stock list, bought evenly and held
    trades: pd.DataFrame       # every simulated buy/sell
    final_holdings: dict       # ticker -> shares at the end
    final_cash: float
    deposits: pd.Series | None = None              # money added on each day (None = no deposits)
    benchmark_trades: pd.DataFrame | None = None   # the yardsticks' purchases (only with deposits)
    values_benchmark_trades: pd.DataFrame | None = None

    @property
    def money_in(self) -> float:
        """Everything put in: the starting amount plus all deposits."""
        return float(self.equity.iloc[0]) + (float(self.deposits.sum()) if self.deposits is not None else 0.0)


def run_backtest(opens, closes, cash, strategy: Strategy, start, end=None, rebalance_days=None,
                 cost_bps=5.0, fractional=True, benchmark=BENCHMARK, prepared=None,
                 sizing_method="equal", vol=None, monthly=0.0, never_sell=False) -> BacktestResult:
    """Simulate following `strategy` from `start` to `end` with `cash` dollars.

    `monthly`: dollars added on the first trading day of each month. `never_sell`: only ever buy.
    `prepared` and `vol` let walk-forward and luck tests reuse tables instead of recomputing them.
    """
    rebalance_days = rebalance_days or strategy.default_rebalance_days
    universe = [c for c in closes.columns if c != benchmark]
    uni_closes = closes[universe]
    if prepared is None:
        prepared = strategy.prepare(uni_closes)
    if vol is None and sizing_method != "equal":
        vol = sizing.volatility(uni_closes)

    # Can't decide anything until there's enough PRICE history for the long-term average.
    # (If a strategy's other data, like SEC earnings dates, starts later, it simply holds cash
    # until then. That way every strategy starts on the same day and can be compared fairly.)
    ready = prepared["trend_avg"].notna().any(axis=1)
    first_ready = ready[ready].index.min()
    if pd.isna(first_ready):
        raise ValueError("Not enough price history yet. Choose an earlier start date.")
    first_day = max(first_ready, pd.Timestamp(start))
    days = closes.index[closes.index >= first_day]
    if end is not None:
        days = days[days <= pd.Timestamp(end)]
    if len(days) < 2:
        raise ValueError("The test period is too short.")

    cost = cost_bps / 10_000
    cash_left = float(cash)
    shares: dict[str, float] = {}
    trades = []
    equity = []
    pending_targets = None
    deposits = deposit_schedule(days, monthly)
    col = {t: j for j, t in enumerate(closes.columns)}
    close_rows = closes.loc[days].to_numpy(dtype=float)   # plain numbers: much faster than looking up by name

    for i, day in enumerate(days):
        # 0) New money arrives at the open on the first trading day of the month
        added = float(deposits.iloc[i]) if deposits is not None else 0.0
        cash_left += added
        # 1) Carry out yesterday's decision at today's open
        if pending_targets is not None:
            trade = buy_only if never_sell else rebalance
            cash_left = trade(day, pending_targets, opens.loc[day], cash_left, shares, trades, cost, fractional)
            pending_targets = None
        elif added > 0 and i > 0:
            # No rebalance today: spend the deposit on what's furthest below target, decided at
            # yesterday's close (no peeking)
            wanted = strategy.targets(uni_closes, prepared, days[i - 1], sizing_method, vol)
            cash_left = buy_only(day, wanted, opens.loc[day], cash_left, shares, trades, cost, fractional)

        # 2) Value the account at today's close
        row = close_rows[i]
        value = cash_left + sum(q * row[col[t]] for t, q in shares.items())
        equity.append((day, value))

        # 3) On rebalance days, decide what to hold tomorrow (using data up to today only)
        if i % rebalance_days == 0 and i < len(days) - 1:
            pending_targets = strategy.targets(uni_closes, prepared, day, sizing_method, vol)

    equity = pd.Series(dict(equity), name="Strategy")
    import universe as universe_module   # (the name `universe` is used for the stock list here)
    start_members = universe_module.members_on(universe, days[1])
    trades = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    if deposits is None:
        bench = buy_and_hold(opens, closes, days, cash, cost, fractional, benchmark)
        values_bench = equal_weight_hold(opens, closes, days, cash, start_members, cost, fractional)
        return BacktestResult(equity, bench, values_bench, trades, dict(shares), cash_left)
    bench, bench_trades = hold_with_deposits(opens, closes, days, cash, [benchmark], deposits, cost, fractional,
                                             f"{benchmark} buy & hold")
    values_bench, values_trades = hold_with_deposits(opens, closes, days, cash, start_members, deposits, cost,
                                                     fractional, "Your list, evenly")
    return BacktestResult(equity, bench, values_bench, trades, dict(shares), cash_left,
                          deposits.rename("deposits"), bench_trades, values_trades)


TRADE_COLUMNS = ["date", "action", "ticker", "shares", "price", "value"]


def deposit_schedule(days, monthly) -> pd.Series | None:
    """Money added on each day: `monthly` on the first trading day of each new month (not the
    very first day, when the starting amount goes in). None when there are no deposits."""
    if not monthly:
        return None
    months = pd.Series(days.to_period("M"), index=days)
    first_of_month = months.ne(months.shift())
    first_of_month.iloc[0] = False
    return pd.Series(np.where(first_of_month, float(monthly), 0.0), index=days)


def buy_only(day, targets, open_prices, cash_left, shares, trades, cost, fractional):
    """Spend available cash WITHOUT selling anything: money goes first to the holdings furthest
    below their target share, then (if any is left) in proportion to the targets.
    Returns the new cash balance."""
    if not isinstance(targets, dict):
        targets = {t: 1 / len(targets) for t in targets} if targets else {}

    def price(t):
        p = open_prices.get(t, float("nan"))
        return float("nan") if p is None else float(p)

    targets = {t: w for t, w in targets.items() if w > 0 and not math.isnan(price(t))}
    if not targets or cash_left < 1.0:
        return cash_left
    held = sum(q * price(t) for t, q in shares.items() if not math.isnan(price(t)))
    account = cash_left + held
    keep_cash = account * max(0.0, 1 - sum(targets.values()))     # a target below 100% means "keep some cash"
    spend = cash_left - keep_cash
    if spend < 1.0:
        return cash_left
    gaps = {t: max(0.0, w * account - shares.get(t, 0.0) * price(t)) for t, w in targets.items()}
    total_gap = sum(gaps.values())
    if total_gap >= spend:
        plan = {t: spend * g / total_gap for t, g in gaps.items()}
    else:
        weight_sum = sum(targets.values())
        plan = {t: gaps[t] + (spend - total_gap) * w / weight_sum for t, w in targets.items()}
    for t, amount in plan.items():
        if amount < 1.0:
            continue
        fill = price(t) * (1 + cost)
        qty = amount / fill
        if not fractional:
            qty = math.floor(qty)
        qty = min(qty, cash_left / fill)
        if qty <= 0:
            continue
        cash_left -= qty * fill
        shares[t] = shares.get(t, 0.0) + qty
        trades.append((day.date(), "BUY", t, qty, fill, qty * fill))
    return cash_left


def hold_with_deposits(opens, closes, days, cash, tickers, deposits, cost, fractional, name):
    """A yardstick with monthly deposits: buy `tickers` in equal amounts on the first trading
    day, then put each deposit into them in equal amounts too. Never sells.
    Returns (account value each day, the purchases)."""
    tickers = [t for t in tickers if t in opens.columns]
    open_arr = opens.loc[days, tickers].to_numpy(dtype=float)
    bought = np.zeros((len(days), len(tickers)))       # shares bought on each day
    cash_after = np.zeros(len(days))                   # cash left at each day's close
    trades = []
    cash_left = float(cash)
    for i, day in enumerate(days):
        cash_left += float(deposits.iloc[i])
        if i >= 1 and cash_left >= 1.0:
            row = open_arr[i]
            ok = ~np.isnan(row)
            if ok.any():
                fill = row[ok] * (1 + cost)
                q = (cash_left / ok.sum()) / fill
                if not fractional:
                    q = np.floor(q)
                bought[i, ok] = q
                spent = q * fill
                cash_left -= float(spent.sum())
                for t, qty, f, v in zip(np.array(tickers)[ok], q, fill, spent):
                    if qty > 0:
                        trades.append((day.date(), "BUY", t, float(qty), float(f), float(v)))
        cash_after[i] = cash_left
    # value = shares held so far x latest known close (vectorized: fast even for 500 stocks)
    held = np.cumsum(bought, axis=0)
    filled = closes.loc[days, tickers].ffill().fillna(0.0).to_numpy(dtype=float)
    values = (held * filled).sum(axis=1) + cash_after
    return pd.Series(values, index=days, name=name), pd.DataFrame(trades, columns=TRADE_COLUMNS)


def rebalance(day, targets, open_prices, cash_left, shares, trades, cost, fractional):
    """Move the account toward the target mix. Returns the new cash balance.

    `targets` is {ticker: share of the account}, e.g. {"AAPL": 0.5, "KO": 0.5}. Shares may add up
    to less than 1; the rest stays in cash. (A plain list means equal shares.)
    `shares` is changed in place, and each trade is appended to `trades`.
    """
    if not isinstance(targets, dict):
        targets = {t: 1 / len(targets) for t in targets} if targets else {}

    def price(t):
        p = open_prices.get(t, float("nan"))
        return float("nan") if p is None else float(p)

    tradable = [t for t in set(shares) | set(targets) if not math.isnan(price(t))]
    targets = {t: w for t, w in targets.items() if t in tradable and w > 0}
    account = cash_left + sum(q * price(t) for t, q in shares.items() if t in tradable)
    target_values = {t: account * w for t, w in targets.items()}

    def min_trade(t):  # skip adjustments under 5% of a position: not worth the cost
        return max(1.0, 0.05 * target_values.get(t, 0.0))

    def wanted_shares(t):
        if t not in targets:
            return 0.0
        q = target_values[t] / price(t)
        return q if fractional else math.floor(q)

    # Sell first, so the cash is available for buying
    for t in sorted(shares):
        if t not in tradable:
            continue
        excess = shares[t] - wanted_shares(t)
        fully_exiting = t not in targets
        if excess > 1e-9 and (fully_exiting or excess * price(t) >= min_trade(t)):
            fill = price(t) * (1 - cost)
            cash_left += excess * fill
            shares[t] -= excess
            trades.append((day.date(), "SELL", t, excess, fill, excess * fill))  # full precision (taxes need it)
            if shares[t] <= 1e-9:
                del shares[t]

    for t in targets:
        missing = wanted_shares(t) - shares.get(t, 0.0)
        if missing <= 1e-9 or missing * price(t) < min_trade(t):
            continue
        fill = price(t) * (1 + cost)
        qty = min(missing, cash_left / fill)
        if not fractional:
            qty = math.floor(qty)
        if qty <= 0:
            continue
        cash_left -= qty * fill
        shares[t] = shares.get(t, 0.0) + qty
        trades.append((day.date(), "BUY", t, qty, fill, qty * fill))
    return cash_left


def buy_and_hold(opens, closes, days, cash, cost, fractional, ticker=BENCHMARK):
    """Spend all the cash on `ticker` when the strategy makes its first trade, then hold."""
    buy_day = days[1]
    fill = opens.at[buy_day, ticker] * (1 + cost)
    qty = cash / fill
    if not fractional:
        qty = math.floor(qty)
    leftover = cash - qty * fill
    values = closes.loc[days, ticker] * qty + leftover
    values.loc[days[0]] = cash  # nothing bought yet on day one
    return values.rename(f"{ticker} buy & hold")


def equal_weight_hold(opens, closes, days, cash, tickers, cost, fractional):
    """The values-aligned yardstick: buy every stock in YOUR (filtered) list in equal amounts on
    the strategy's first trading day, then hold. No skill involved, so if a strategy can't beat
    this, its stock-picking isn't adding anything."""
    buy_day = days[1]
    prices = opens.loc[buy_day, [t for t in tickers if t in opens.columns]].dropna()
    each = cash / len(prices)
    qty = {}
    for t, p in prices.items():
        q = each / (p * (1 + cost))
        qty[t] = q if fractional else math.floor(q)
    leftover = cash - sum(q * prices[t] * (1 + cost) for t, q in qty.items())
    values = sum(closes.loc[days, t].ffill() * q for t, q in qty.items()) + leftover
    values.loc[days[0]] = cash
    return values.rename("Your list, evenly")


def growth_index(series: pd.Series, deposits: pd.Series | None = None) -> pd.Series:
    """What $1 invested the whole time became, day by day (deposits left out). Without deposits
    this is just the account value divided by the starting value."""
    if deposits is None:
        return series / float(series.iloc[0])
    flows = deposits.reindex(series.index).fillna(0.0)
    daily = ((series - flows) / series.shift(1)).iloc[1:].fillna(1.0)
    return pd.concat([pd.Series([1.0], index=series.index[:1]), daily.cumprod()]).rename(series.name)


def metrics(series: pd.Series, deposits: pd.Series | None = None) -> dict:
    """Numbers that describe an account-value history.

    With `deposits` (money added each day), returns are TIME-WEIGHTED: each day's change leaves
    out that day's deposit, so adding money never counts as profit. "total_return" is then how
    much $1 kept invested the whole time would have grown, and "money_in"/"profit" are dollars."""
    start_value, end_value = float(series.iloc[0]), float(series.iloc[-1])
    years = max((series.index[-1] - series.index[0]).days / 365.25, 1e-9)
    if deposits is not None:
        flows = deposits.reindex(series.index).fillna(0.0)
        daily = ((series - flows) / series.shift(1) - 1).iloc[1:].dropna()
        growth = (1 + daily).cumprod()
        growth = pd.concat([pd.Series([1.0], index=series.index[:1]), growth])
        money_in = start_value + float(flows.sum())
    else:
        daily = series.pct_change().dropna()
        growth = series / start_value
        money_in = start_value
    std = daily.std()
    total = float(growth.iloc[-1]) - 1
    return {
        "start": start_value,
        "end": end_value,
        "money_in": money_in,
        "profit": end_value - money_in,
        "total_return": total,
        "cagr": (1 + total) ** (1 / years) - 1,
        "max_drawdown": float((growth / growth.cummax() - 1).min()),
        "volatility": float(std * np.sqrt(252)) if len(daily) > 1 else 0.0,
        # Sharpe ratio: average return per unit of bumpiness. Higher = smoother gains.
        "sharpe": float(daily.mean() / std * np.sqrt(252)) if len(daily) > 1 and std > 0 else 0.0,
    }


def summarize(series: pd.Series, deposits: pd.Series | None = None) -> dict:
    """The same numbers, formatted for people."""
    m = metrics(series, deposits)
    out = {"Start value": f"${m['start']:,.2f}"}
    if deposits is not None:
        out["Money put in (total)"] = f"${m['money_in']:,.2f}"
    out.update({
        "End value": f"${m['end']:,.2f}",
        **({"Profit": f"${m['profit']:,.2f}"} if deposits is not None else {}),
        "Total return" + (" (per $ invested)" if deposits is not None else ""): f"{m['total_return'] * 100:+.1f}%",
        "Per year (CAGR)": f"{m['cagr'] * 100:+.1f}%",
        "Worst drop (max drawdown)": f"{m['max_drawdown'] * 100:.1f}%",
        "Volatility (per year)": f"{m['volatility'] * 100:.1f}%",
        "Sharpe ratio": f"{m['sharpe']:.2f}",
    })
    return out
