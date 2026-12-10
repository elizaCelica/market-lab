"""
analysis.py — comparing strategies, and walk-forward testing.

WHY WALK-FORWARD?
If you try 12 different settings on the last 3 years and keep the best one,
the "best" result is partly luck: you've fitted the past. Walk-forward
testing copies what you'd actually experience in real life:

    |---- tune on 2 years ----|-- trade 6 months --|
              |---- tune on 2 years ----|-- trade 6 months --|
                        |---- tune on 2 years ----|-- trade 6 months --|

Each time, the settings are picked using ONLY the past, then used on the next
stretch they've never seen. Stitching those "unseen" stretches together gives
an honest estimate. Comparing it with the hindsight-best result (settings
chosen with full knowledge of the whole period) shows how much of the
backtest was really just fitting the past.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

import numpy as np

import sizing
from backtest import buy_and_hold, equal_weight_hold, metrics, run_backtest
from strategies import BENCHMARK, RandomPicks, Strategy


# ---------------------------------------------------------------- compare
def compare_strategies(opens, closes, cash, strategies: list[Strategy], start, end=None,
                       cost_bps=5.0, fractional=True, rebalance_days=None, sizing_method="equal", tax=None,
                       monthly=0.0, never_sell=False):
    """Run several strategies over the same period. Returns (equity table, metrics table).
    With `tax` (a taxes.TaxSettings), the table also gets "after_tax_end": the value if you
    cashed out on the last day and paid the estimated capital-gains tax.
    `monthly` / `never_sell`: see run_backtest (every strategy and yardstick gets the same deposits)."""
    from taxes import after_tax_strategy, after_tax_yardsticks

    curves, trade_counts, bench, values_bench, after_tax, first_trade = {}, {}, None, None, {}, {}
    last_result = None
    for s in strategies:
        try:
            r = run_backtest(opens, closes, cash, s, start, end=end, cost_bps=cost_bps, fractional=fractional,
                             rebalance_days=rebalance_days, sizing_method=sizing_method, monthly=monthly,
                             never_sell=never_sell)
        except ValueError:
            continue  # e.g. not enough history for this strategy's settings
        last_result = r
        label = s.beginner_name if s.beginner_name == s.name else f"{s.beginner_name} ({s.name})"
        curves[label] = r.equity
        trade_counts[label] = len(r.trades)
        first_trade[label] = pd.Timestamp(r.trades["date"].min()) if len(r.trades) else None
        bench, values_bench = r.benchmark, r.values_benchmark
        if tax is not None:
            after_tax[label] = after_tax_strategy(r, closes, tax).value_after_tax
    if not curves:
        raise ValueError("None of the strategies could run over this period.")
    equity = pd.DataFrame(curves)
    equity[values_bench.name] = values_bench
    equity[bench.name] = bench
    equity = equity.dropna()  # keep only the days all of them cover

    deposits = last_result.deposits.reindex(equity.index) if last_result.deposits is not None else None
    table = pd.DataFrame({col: metrics(equity[col], deposits) for col in equity.columns}).T
    table["trades"] = [trade_counts.get(c, 1) for c in table.index]
    table["first_trade"] = [first_trade.get(c) for c in table.index]
    if tax is not None:
        av, ab = after_tax_yardsticks(last_result, closes, tax)
        after_tax[values_bench.name], after_tax[bench.name] = av.value_after_tax, ab.value_after_tax
        table["after_tax_end"] = [after_tax.get(c) for c in table.index]
    return equity, table


# ---------------------------------------------------------------- walk-forward
@dataclass
class WalkForwardResult:
    windows: pd.DataFrame          # one row per tune/trade window
    out_of_sample: pd.Series       # stitched account value from the "unseen" stretches only
    benchmark: pd.Series           # SPY buy & hold over the same days
    hindsight: pd.Series           # best single setting chosen with full hindsight
    hindsight_settings: str
    candidates_tried: int


def settings_grid(strategy: Strategy) -> list[Strategy]:
    """Every combination of each setting's `grid` values (settings without a grid stay fixed)."""
    names = [p.name for p in strategy.params]
    options = [p.grid or (strategy.values[p.name],) for p in strategy.params]
    return [strategy.with_values(**dict(zip(names, combo))) for combo in itertools.product(*options)]


def walk_forward(opens, closes, cash, strategy: Strategy, start, end=None, train_months=24,
                 test_months=6, rebalance_days=None, cost_bps=5.0, fractional=True,
                 progress=None, sizing_method="equal") -> WalkForwardResult:
    """`start` is the first day of the first trading (test) window. Prices must be loaded from
    at least `train_months` + warm-up before it.
    `progress(fraction, message)` is an optional callback (the GUI uses it for a progress bar)."""
    universe = [c for c in closes.columns if c != BENCHMARK]
    candidates = settings_grid(strategy)
    prepared = [c.prepare(closes[universe]) for c in candidates]   # computed once, reused everywhere
    last_day = closes.index[-1] if end is None else min(closes.index[-1], pd.Timestamp(end))
    vol = sizing.volatility(closes[universe]) if sizing_method != "equal" else None
    kwargs = dict(rebalance_days=rebalance_days, cost_bps=cost_bps, fractional=fractional,
                  sizing_method=sizing_method, vol=vol)

    # Build the list of windows first so progress can be reported
    windows = []
    test_start = pd.Timestamp(start)
    while test_start < last_day:
        test_end = min(test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1), last_day)
        windows.append((test_start - pd.DateOffset(months=train_months), test_start - pd.Timedelta(days=1),
                        test_start, test_end))
        test_start = test_end + pd.Timedelta(days=1)

    rows, pieces, capital = [], [], float(cash)
    steps = len(windows) * len(candidates) + len(candidates)
    done = 0

    for train_start, train_end, test_start, test_end in windows:
        # 1) Tune: score every candidate on the training stretch only
        scored = []
        for cand, prep in zip(candidates, prepared):
            try:
                r = run_backtest(opens, closes, 1000, cand, train_start, end=train_end, prepared=prep, **kwargs)
                m = metrics(r.equity)
                scored.append((m["sharpe"], m["total_return"], cand, prep))
            except ValueError:
                pass
            done += 1
            if progress:
                progress(done / steps, f"Tuning for {test_start.date()} – {test_end.date()}")
        if not scored:
            continue
        sharpe, train_ret, best, best_prep = max(scored, key=lambda x: x[0])

        # 2) Trade: use the chosen settings on the next, unseen stretch
        try:
            test = run_backtest(opens, closes, capital, best, test_start, end=test_end, prepared=best_prep, **kwargs)
        except ValueError:
            continue
        pieces.append(test.equity)
        test_ret = test.equity.iloc[-1] / test.equity.iloc[0] - 1
        spy = closes[BENCHMARK].loc[test.equity.index]
        rows.append({
            "tuned on": f"{train_start.date()} → {train_end.date()}",
            "traded": f"{test_start.date()} → {test_end.date()}",
            "settings chosen": best.describe(),
            "tuning Sharpe": round(sharpe, 2),
            "tuning return %": round(train_ret * 100, 1),
            "traded return %": round(test_ret * 100, 1),
            f"{BENCHMARK} return %": round((spy.iloc[-1] / spy.iloc[0] - 1) * 100, 1),
        })
        capital = float(test.equity.iloc[-1])

    if not pieces:
        raise ValueError("Not enough history for walk-forward testing. Choose an earlier start date.")
    oos = pd.concat(pieces)
    oos = oos[~oos.index.duplicated()].rename("Walk-forward (honest)")
    days = oos.index
    bench = buy_and_hold(opens, closes, days, cash, cost_bps / 10_000, fractional)

    # 3) The hindsight comparison: best single setting over the whole period
    best_h, best_curve = None, None
    for cand, prep in zip(candidates, prepared):
        try:
            r = run_backtest(opens, closes, cash, cand, days[0], end=days[-1], prepared=prep, **kwargs)
            if best_curve is None or metrics(r.equity)["sharpe"] > metrics(best_curve)["sharpe"]:
                best_h, best_curve = cand, r.equity
        except ValueError:
            pass
        done += 1
        if progress:
            progress(min(done / steps, 1.0), "Finding the hindsight-best settings")

    return WalkForwardResult(
        windows=pd.DataFrame(rows),
        out_of_sample=oos,
        benchmark=bench,
        hindsight=best_curve.rename("Hindsight-best (too optimistic)"),
        hindsight_settings=best_h.describe(),
        candidates_tried=len(candidates),
    )


# ---------------------------------------------------------------- luck test ("monkeys")
@dataclass
class LuckTestResult:
    strategy_end: float            # what your strategy ended with
    monkey_ends: pd.Series         # what each random picker ended with
    beat_pct: float                # % of monkeys your strategy beat
    strategy_curve: pd.Series
    monkey_median_curve: pd.Series

    def verdict(self) -> str:
        """Plain-language reading of the result."""
        p = self.beat_pct
        if p >= 95:
            return ("Hard to explain by luck alone: it beat 95%+ of random pickers. Still, check the "
                    "walk-forward test, since tuned settings can fool this test too.")
        if p >= 75:
            return ("Better than most random pickers, but not convincingly. A fair share of monkeys "
                    "did as well or better.")
        if p >= 40:
            return "About what random picking gets. In this test, the strategy's rules didn't add much."
        return "Worse than most random pickers. The rules may be hurting, or this period just didn't suit them."


def luck_test(opens, closes, cash, strategy: Strategy, start, end=None, runs=200, rebalance_days=None,
              cost_bps=5.0, fractional=True, sizing_method="equal", progress=None, seed=0,
              monthly=0.0, never_sell=False) -> LuckTestResult:
    """Run `runs` random pickers that hold the same number of stocks, trade on the same schedule,
    pay the same costs, and choose from the same stock list, then see where your strategy lands.

    The idea: if a strategy only matches what monkeys get, its result was mostly luck.
    """
    rebalance_days = rebalance_days or strategy.default_rebalance_days
    universe = [c for c in closes.columns if c != BENCHMARK]
    vol = sizing.volatility(closes[universe]) if sizing_method != "equal" else None
    # Monkeys get the same deposits and the same never-sell rule, so only the picking differs
    kwargs = dict(end=end, rebalance_days=rebalance_days, cost_bps=cost_bps, fractional=fractional,
                  sizing_method=sizing_method, vol=vol, monthly=monthly, never_sell=never_sell)

    mine = run_backtest(opens, closes, cash, strategy, start, **kwargs)
    # Start the monkeys on the exact same day as the strategy, for a fair race
    first_day = mine.equity.index[0]
    # Monkeys hold as many stocks as the strategy typically does (checked about once a month)
    prepared = strategy.prepare(closes[universe])
    typical = np.mean([len(strategy.picks(closes[universe], prepared, d)) for d in mine.equity.index[::21]])
    holdings = max(1, round(typical) or strategy.values.get("top_n", 3))

    ends, curves = {}, []
    for i in range(runs):
        monkey = RandomPicks(top_n=holdings, seed=seed + i)
        r = run_backtest(opens, closes, cash, monkey, first_day, **kwargs)
        ends[i] = r.equity.iloc[-1]
        curves.append(r.equity)
        if progress:
            progress((i + 1) / runs, f"Monkey {i + 1} of {runs}")

    ends = pd.Series(ends, name="monkey end values")
    strategy_end = float(mine.equity.iloc[-1])
    return LuckTestResult(
        strategy_end=strategy_end,
        monkey_ends=ends,
        beat_pct=float((ends < strategy_end).mean() * 100),
        strategy_curve=mine.equity,
        monkey_median_curve=pd.concat(curves, axis=1).median(axis=1).rename("Typical monkey (median)"),
    )


# ---------------------------------------------------------------- how many stocks to hold?
def holdings_sweep(opens, closes, cash, strategy: Strategy, start, counts=(1, 2, 3, 5, 8, 10, 15, 20),
                   starts=4, spacing_months=3, rebalance_days=None, cost_bps=5.0, fractional=True,
                   sizing_method="equal", tax=None, progress=None) -> pd.DataFrame:
    """Try the same strategy holding different numbers of stocks.

    Why several start dates: with few holdings, results depend a lot on luck of timing. Starting
    the same test 3, 6 and 9 months later shows how much the result swings. A setting that's
    good from every start is more trustworthy than one that was great from one lucky start.

    Returns one row per holdings count with the median result across start dates, the worst
    drop seen, and the spread between the best and worst start ("timing luck").
    """
    from taxes import after_tax_strategy

    universe = [c for c in closes.columns if c != BENCHMARK]
    vol = sizing.volatility(closes[universe]) if sizing_method != "equal" else None
    rows, done = [], 0
    total_steps = len(counts) * starts
    for n in counts:
        s = strategy.with_values(top_n=min(n, strategy.params_max("top_n")))
        results = []
        for k in range(starts):
            s0 = pd.Timestamp(start) + pd.DateOffset(months=k * spacing_months)
            try:
                r = run_backtest(opens, closes, cash, s, s0, rebalance_days=rebalance_days, cost_bps=cost_bps,
                                 fractional=fractional, sizing_method=sizing_method, vol=vol)
            except ValueError:
                continue
            m = metrics(r.equity)
            years = max((r.equity.index[-1] - r.equity.index[0]).days / 365.25, 1e-9)
            after = after_tax_strategy(r, closes, tax).value_after_tax if (tax is not None and tax.taxed) else m["end"]
            results.append({"cagr": m["cagr"], "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"],
                            "after_tax_cagr": (after / cash) ** (1 / years) - 1, "trades": len(r.trades)})
            done += 1
            if progress:
                progress(done / total_steps, f"Holding {n} stock{'s' if n > 1 else ''}: start {k + 1} of {starts}")
        if not results:
            continue
        df = pd.DataFrame(results)
        rows.append({
            "holdings": n,
            "per_year_median": df["cagr"].median(),
            "after_tax_per_year_median": df["after_tax_cagr"].median(),
            "sharpe_median": df["sharpe"].median(),
            "worst_drop": df["max_drawdown"].min(),
            "timing_luck": df["cagr"].max() - df["cagr"].min(),
            "trades_median": df["trades"].median(),
            "starts_tested": len(df),
        })
    return pd.DataFrame(rows)


def sweep_verdict(table: pd.DataFrame) -> str:
    """Plain-language reading of a holdings sweep."""
    if table.empty:
        return "Not enough data to compare."
    best = table.loc[table["sharpe_median"].idxmax()]
    steady = table.loc[table["timing_luck"].idxmin()]
    three = table[table["holdings"] == 3]
    text = (f"The best balance of return and bumpiness (highest median Sharpe) came from holding "
            f"**{int(best['holdings'])}**. The most consistent across start dates (smallest timing luck) was "
            f"**{int(steady['holdings'])}**.")
    if len(three):
        t = three.iloc[0]
        text += (f" Holding 3: {t['per_year_median'] * 100:+.1f}% a year (median), worst drop "
                 f"{t['worst_drop'] * 100:.0f}%, results swung {t['timing_luck'] * 100:.0f} points between start dates.")
    return text
