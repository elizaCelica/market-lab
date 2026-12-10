"""
main.py — the command-line version of Market Lab. (For the GUI, run:  streamlit run app.py)

  python main.py backtest --cash 500                      # test run over the last 3 years
  python main.py backtest --strategy dip --cash 500       # ...with the Buy-the-dip strategy
  python main.py suggest  --cash 500 [--save]             # today's picks (+ save as paper purchase)
  python main.py check                                    # how are my paper purchases doing?
  python main.py compare  --cash 500                      # both strategies vs SPY, same period
  python main.py walkforward --strategy momentum          # honest tune-then-trade test
  python main.py luck --strategy momentum                 # race against random pickers
  python main.py daily                                    # advance the daily paper accounts (= daily_run.py)
  python main.py holdings --strategy quality              # how many stocks should it hold?
  python main.py account                                  # today's orders for your real account
  python main.py risk --never-sell --monthly 200         # VaR/ES, VaR backtests, is the result real?
  python main.py risk --portfolio account --horizon 10    # ...for your real holdings, 10-day horizon
  python main.py credit --universe sp500                  # Merton default probabilities
  python main.py sec-download --universe sp500            # get SEC data once, politely, outside the app
  python main.py congress-download                        # House stock-trade disclosures (Copy Congress)
  python main.py senate-download                          # Senate stock-trade disclosures (Copy Congress)
  python main.py news-download                            # USA/world news tone by sector (News tilt)
  python main.py reddit-download                          # r/wallstreetbets chatter (Reddit crowd)
  python main.py alpaca --budget 500                      # preview orders for your Alpaca paper account
  python main.py alpaca --budget 500 --submit             # ...and send them

Defaults (amount, strategy, sizing, filters, stock list...) come from my_settings.toml.

Change strategy settings with --set, e.g.  --set lookback=126 --set top_n=5
Add --demo to any command to use made-up prices (works offline).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import ledger
import settings
import sizing
from analysis import compare_strategies, luck_test, walk_forward
from taxes import TaxSettings, after_tax_hold, after_tax_strategy, after_tax_yardsticks
from backtest import run_backtest, summarize
from data import history_start as warmup_start, load_prices
from screens import ValuesFilter, apply_filter, lookup_profiles, needs_lookup
from strategies import BENCHMARK, STRATEGIES, UNIVERSE, make_strategy

HERE = Path(__file__).parent
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)


# ---------------------------------------------------------------- helpers
USER, SETTINGS_ERROR = settings.load()
settings.configure_sec(USER)
if SETTINGS_ERROR:
    print(SETTINGS_ERROR)


def strategy_from(args, key=None):
    """The strategy with [params] from my_settings.toml, then any --set overrides on top."""
    key = key or args.strategy
    base, warn = settings.build_strategy(key, USER)
    if warn:
        print(warn)
    values = dict(base.values)
    if key == args.strategy:
        for item in args.set or []:
            k, _, v = item.partition("=")
            values[k.strip()] = int(v)
    return make_strategy(key, **values)


def tax_from(args) -> TaxSettings:
    t = TaxSettings.from_settings(USER)
    if args.account:
        t.account = args.account
    return t


def tickers_from(args):
    """The stock list after the exclusion screens (and your own exclude list)."""
    import universe as universe_module

    if args.tickers:
        tickers, known = [t.strip().upper() for t in args.tickers.split(",")], {}
        universe_module.set_membership(None)
    else:
        tickers, known, note = settings.stock_universe(USER, args.demo, args.universe)
        universe_module.set_membership(known if (args.universe == "sp500" and not args.demo) else None)
        if note and not getattr(args, "_shown_note", False):
            print(note)
            args._shown_note = True
    base = settings.values_filter(USER)
    vf = ValuesFilter(no_weapons=base.no_weapons and not args.allow_weapons,
                      strict_funds=base.strict_funds and not args.lenient_funds,
                      always_exclude=base.always_exclude + tuple(
                          t.strip().upper() for t in (args.exclude or "").split(",") if t.strip()))
    unknown = [t for t in needs_lookup(tickers) if t not in known]
    profiles = {**known, **(lookup_profiles(unknown) if (unknown and not args.demo) else {})}
    kept, excluded = apply_filter(tickers, vf, profiles)
    if not excluded.empty and not getattr(args, "_shown_filter", False):
        print(f"Exclusions ({vf.describe()}) removed: "
              + ", ".join(f"{r.ticker} ({r.category})" for r in excluded.itertuples()))
        args._shown_filter = True
    if not kept:
        raise ValueError("Every ticker was filtered out by the exclusions.")
    return kept


def default_start(args):
    return pd.Timestamp(args.start) if getattr(args, "start", None) else \
        pd.Timestamp.today().normalize() - pd.DateOffset(years=3)


def tag(args):
    return "  (DEMO PRICES)" if args.demo else ""


# ---------------------------------------------------------------- commands
def cmd_backtest(args):
    s = strategy_from(args)
    start = default_start(args)
    opens, closes = load_prices(tickers_from(args) + [BENCHMARK], warmup_start(start, s.warmup_days), args.demo)
    r = run_backtest(opens, closes, args.cash, s, start, rebalance_days=args.rebalance_days,
                     cost_bps=args.cost_bps, fractional=not args.whole_shares, sizing_method=args.sizing,
                     monthly=args.monthly, never_sell=args.never_sell)
    dep = r.deposits

    print(f"\nTest run: ${args.cash:,.2f}" + (f" plus ${args.monthly:,.2f} a month" if dep is not None else "")
          + (" (never selling)" if args.never_sell else "")
          + f" from {r.equity.index[0].date()} to {r.equity.index[-1].date()}{tag(args)}")
    print(f"{s.beginner_name} ({s.name}): {s.describe()}, rebalance every "
          f"{args.rebalance_days or s.default_rebalance_days} trading days, {args.cost_bps} bps cost per trade, "
          f"money split: {sizing.METHODS[args.sizing][0].lower()}\n")
    table = pd.DataFrame({"Strategy": summarize(r.equity, dep), "Your list, evenly": summarize(r.values_benchmark, dep),
                          f"{BENCHMARK} buy & hold": summarize(r.benchmark, dep)})
    table.loc["Number of trades"] = [str(len(r.trades)), "1" if dep is None else str(len(r.values_benchmark_trades)),
                                     "1" if dep is None else str(len(r.benchmark_trades))]
    print(table.to_string())

    tax = tax_from(args)
    if tax.taxed:
        a = after_tax_strategy(r, closes, tax)
        av, ab = after_tax_yardsticks(r, closes, tax)
        print(f"\nIf you cashed out at the end ({tax.describe()}):")
        print(f"  Strategy:          ${a.value_after_tax:,.2f}  (est. tax ${a.total_tax:,.2f}; short-term gains "
              f"${a.short_term_gains:,.2f}, long-term ${a.long_term_gains:,.2f}, {a.wash_sales} wash sale(s))")
        print(f"  Your list, evenly: ${av.value_after_tax:,.2f}  (est. tax ${av.total_tax:,.2f})")
        print(f"  {BENCHMARK} buy & hold:   ${ab.value_after_tax:,.2f}  (est. tax ${ab.total_tax:,.2f})")
        print("  A learning estimate, not tax advice.")

    last = r.equity.index[-1]
    print("\nHoldings at the end:")
    for t, q in sorted(r.final_holdings.items()):
        print(f"  {t:6s} {q:10.4f} shares  ≈ ${q * closes.at[last, t]:,.2f}")
    print(f"  cash   ${r.final_cash:,.2f}")
    if len(r.trades):
        print("\nLast 10 simulated trades:")
        print(r.trades.tail(10).round({"shares": 4, "price": 2, "value": 2}).to_string(index=False))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    r.trades.to_csv(out / "backtest_trades.csv", index=False)
    pd.concat([r.equity, r.values_benchmark, r.benchmark], axis=1).to_csv(out / "backtest_equity.csv")
    print(f"\nFull trade list and daily values saved in {out}/")


def cmd_suggest(args):
    s = strategy_from(args)
    today = pd.Timestamp.today().normalize()
    _, closes = load_prices(tickers_from(args), warmup_start(today, s.warmup_days), args.demo)
    day = closes.index[-1]
    vol = sizing.volatility(closes) if args.sizing != "equal" else None
    table = s.rank(closes, s.prepare(closes), day, args.sizing, vol)

    print(f"\n{s.beginner_name} ({s.name}) — ranking as of the close on {day.date()}{tag(args)}:\n")
    shown = pd.DataFrame({
        "price": table["price"].map("${:,.2f}".format),
        s.signal_label: table["signal_%"].map(s.signal_format.format),
        "pick": [f"BUY {w * 100:.0f}%" if p else "" for p, w in zip(table["picked"], table["weight"])],
        "why": table["reason"],
    })
    print(shown.to_string())

    plan = ledger.plan_purchase(table, args.cash, args.whole_shares)
    if plan.empty:
        print("\nNothing qualifies today, so the strategy would hold cash.")
        return
    print(f"\nTest-run purchase with ${args.cash:,.2f}:")
    for _, p in plan.iterrows():
        note = "  (can't afford 1 whole share)" if p["shares"] == 0 else ""
        print(f"  BUY {p['shares']:10.4f} {p['ticker']:6s} @ ${p['price']:,.2f}  = ${p['cost']:,.2f}{note}")
    print(f"  Leftover cash: ${args.cash - plan['cost'].sum():,.2f}")
    print("  (Prices are the last close. A real order fills at whatever the price is when you buy.)")
    if args.save:
        batch = ledger.save_batch(plan, day, s.beginner_name, args.demo)
        print(f"\nSaved as paper purchase '{batch}'. Run `python main.py check` later.")


def cmd_risk(args):
    """VaR/ES for today's portfolio, VaR model backtests, and significance of the backtest."""
    import real_account
    import risk
    import significance
    from analysis import settings_grid

    s = strategy_from(args)
    start = default_start(args)
    opens, closes = load_prices(tickers_from(args) + [BENCHMARK], warmup_start(start, s.warmup_days), args.demo)
    r = run_backtest(opens, closes, args.cash, s, start, rebalance_days=args.rebalance_days,
                     cost_bps=args.cost_bps, fractional=not args.whole_shares, sizing_method=args.sizing,
                     monthly=args.monthly, never_sell=args.never_sell)
    if args.portfolio == "account":
        acct = real_account.load()
        holdings, cash, label = acct.shares(), acct.cash, "your account"
    else:
        holdings, cash, label = dict(r.final_holdings), r.final_cash, f"{s.beginner_name} at the end of the backtest"
    holdings = {t: q for t, q in holdings.items() if q > 0}
    if not holdings:
        raise ValueError("No holdings to analyze.")
    _, long = load_prices(sorted(holdings), "2007-06-01", args.demo)
    long = long.ffill(limit=5)
    weights = risk.portfolio_weights(holdings, long.iloc[-1], cash)
    value = sum(q * float(long.iloc[-1][t]) for t, q in holdings.items()) + cash
    pnl = risk.historical_simulation(weights, long, args.days)
    print(f"\nRisk report for {label}: ${value:,.2f}{tag(args)}")
    print(f"Historical simulation over the last {len(pnl)} trading days, {args.horizon}-day horizon\n")
    print(risk.risk_table(pnl, (0.95, 0.975, 0.99), value, args.horizon).round(2).to_string(index=False))
    print("\nWhere the risk comes from (normal VaR 99%, Euler allocation):")
    print(risk.var_contributions(weights, long, 0.99, args.days).round(2).to_string())
    print("\nStress test (real crashes replayed on today's weights):")
    print(risk.stress_test(weights, long).round(1).to_string(index=False))

    series = (risk.daily_returns(r.equity, r.deposits) if args.portfolio == "strategy"
              else risk.historical_simulation(weights, long, None))
    print(f"\nVaR backtest at 99%, 250-day window ({len(series)} days of "
          + ("actual strategy returns):" if args.portfolio == "strategy" else "hypothetical P&L):"))
    print(risk.compare_backtests(series, 0.99, 250).round(3).to_string(index=False))

    if args.portfolio == "strategy":
        rep = significance.report(series, risk.daily_returns(r.benchmark, r.deposits),
                                  n_trials=len(settings_grid(s)))
        c = rep["capm"]
        print("\nIs the result real?")
        print(f"  Sharpe {rep['sharpe']:.2f} (95% CI {rep['sharpe_low']:.2f} to {rep['sharpe_high']:.2f}); "
              f"P(true Sharpe > 0) = {rep['psr_vs_0']:.0%}; P(> S&P 500's {rep['market_sharpe']:.2f}) = "
              f"{rep['psr_vs_market']:.0%}")
        if "deflated" in rep:
            d = rep["deflated"]
            print(f"  Deflated Sharpe ({d['trials']} settings tried, luck hurdle {d['luck_hurdle']:.2f}): "
                  f"{d['deflated_sharpe']:.0%}")
        print(f"  Annual return {rep['annual_return']:+.1%} (95% bootstrap CI {rep['annual_return_low']:+.1%} to "
              f"{rep['annual_return_high']:+.1%}); edge over S&P 500 {rep['excess_vs_market']:+.1%} per year "
              f"(CI {rep['excess_low']:+.1%} to {rep['excess_high']:+.1%})")
        print(f"  CAPM: alpha {c['alpha_annual']:+.2%}/yr (t = {c['alpha_t']:.2f}, p = {c['alpha_p']:.3f}), "
              f"beta {c['beta']:.2f} (se {c['beta_se']:.2f}), R² {c['r2']:.2f}")


def cmd_credit(args):
    """Merton default probabilities for the stock list (or your holdings)."""
    import credit
    import real_account
    import sec_data

    names = sorted(real_account.load().shares()) if args.held else tickers_from(args)
    if not names:
        raise ValueError("No companies to look at.")
    _, closes = load_prices(names, (pd.Timestamp.today() - pd.DateOffset(years=4)).strftime("%Y-%m-%d"), args.demo)
    sec_data.set_demo(args.demo)
    t = credit.merton_table(names, closes, r=args.rate / 100, T=args.years, rule=args.debt, vol_method=args.vol)
    pd.set_option("display.width", 200)
    cols = ["ticker", "market_cap_$bn", "debt_point_$bn", "equity_vol_%", "asset_vol_%", "leverage_%",
            "distance_to_default", "pd_%", "spread_bp", "note"]
    print(f"\nMerton model, {args.years}-year horizon, risk-free rate {args.rate}%, {args.vol} volatility{tag(args)}")
    print(t[cols].head(args.top).round({"market_cap_$bn": 1, "debt_point_$bn": 1, "equity_vol_%": 1,
                                         "asset_vol_%": 1, "leverage_%": 1, "distance_to_default": 2,
                                         "pd_%": 4, "spread_bp": 1}).to_string(index=False))
    print("\nPD = N(-d2), a risk-neutral probability: best for ranking companies. Not investment advice.")


def cmd_check(args):
    book = ledger.load_ledger(args.demo)
    if book.empty:
        print("No paper purchases yet. Make one with:  python main.py suggest --cash 500 --save")
        return
    _, closes = load_prices(sorted(set(book["ticker"])) + [BENCHMARK],
                            book["date"].min() - pd.Timedelta(days=10), args.demo)
    positions, batches = ledger.evaluate(book, closes)
    print(f"\nPaper purchases valued at the close on {closes.index[-1].date()}{tag(args)}:\n")
    print(batches.round(2).to_string(index=False))
    print("\nEach stock:")
    shown = positions.drop(columns=["batch"]).copy()
    shown["date"] = shown["date"].dt.date
    print(shown.round(4).to_string(index=False))


def cmd_compare(args):
    start = default_start(args)
    strategies = [strategy_from(args, k) for k in STRATEGIES]
    warm = max(s.warmup_days for s in strategies)
    opens, closes = load_prices(tickers_from(args) + [BENCHMARK], warmup_start(start, warm), args.demo)
    tax = tax_from(args)
    _, table = compare_strategies(opens, closes, args.cash, strategies, start, cost_bps=args.cost_bps,
                                  fractional=not args.whole_shares, sizing_method=args.sizing,
                                  tax=tax if tax.taxed else None, monthly=args.monthly, never_sell=args.never_sell)
    print(f"\nSame ${args.cash:,.2f}" + (f" plus ${args.monthly:,.2f} a month" if args.monthly else "")
          + (" (never selling)" if args.never_sell else "") + f", same period, from {start.date()}{tag(args)}:\n")
    if args.monthly:
        print("(returns are per dollar invested: deposits left out; end value includes them)")
    shown = pd.DataFrame({
        "end value": table["end"].map("${:,.2f}".format),
        "total return": (table["total_return"] * 100).map("{:+.1f}%".format),
        "per year": (table["cagr"] * 100).map("{:+.1f}%".format),
        "worst drop": (table["max_drawdown"] * 100).map("{:.1f}%".format),
        "Sharpe": table["sharpe"].map("{:.2f}".format),
        "trades": table["trades"],
    })
    if "after_tax_end" in table:
        shown.insert(1, "after tax", table["after_tax_end"].map("${:,.2f}".format))
        print(f"(after tax = cashed out at the end; {tax.describe()}; an estimate, not tax advice)")
    print(shown.to_string())


def cmd_walkforward(args):
    s = strategy_from(args)
    start = default_start(args)
    load_from = warmup_start(start - pd.DateOffset(months=args.train_months), s.warmup_days)
    opens, closes = load_prices(tickers_from(args) + [BENCHMARK], load_from, args.demo)

    def progress(frac, msg):
        print(f"\r  {frac * 100:5.1f}%  {msg:60s}", end="", flush=True)

    r = walk_forward(opens, closes, args.cash, s, start, train_months=args.train_months,
                     test_months=args.test_months, cost_bps=args.cost_bps,
                     fractional=not args.whole_shares, progress=progress, sizing_method=args.sizing)
    print(f"\n\nWalk-forward: {s.beginner_name}, tried {r.candidates_tried} setting combinations each time{tag(args)}\n")
    print(r.windows.to_string(index=False))
    print()
    table = pd.DataFrame({
        "Walk-forward (honest)": summarize(r.out_of_sample),
        "Hindsight-best": summarize(r.hindsight),
        f"{BENCHMARK} buy & hold": summarize(r.benchmark),
    })
    print(table.to_string())
    print(f"\nHindsight-best settings: {r.hindsight_settings}")
    print("The gap between 'hindsight-best' and 'walk-forward' is roughly how much a normal backtest flatters you.")


def cmd_alpaca(args):
    import broker_alpaca as ba

    s = strategy_from(args)
    client = ba.get_client()
    info = ba.account_summary(client)
    print("\nAlpaca PAPER account (fake money):")
    for k, v in info.items():
        print(f"  {k}: {v:,.2f}" if isinstance(v, float) else f"  {k}: {v}")

    today = pd.Timestamp.today().normalize()
    tickers = tickers_from(args)
    _, closes = load_prices(tickers, warmup_start(today, s.warmup_days), demo=False)
    vol = sizing.volatility(closes) if args.sizing != "equal" else None
    picks = s.targets(closes, s.prepare(closes), closes.index[-1], args.sizing, vol)
    current = ba.positions(client)
    plan = ba.plan_orders(picks, args.budget, current, managed=tickers)

    print(f"\n{s.beginner_name} picks today: "
          + (", ".join(f"{t} ({w * 100:.0f}%)" for t, w in picks.items()) or "none (hold cash)"))
    if not plan:
        print("Nothing to change. The account already matches the picks.")
        return
    print(f"Planned orders (budget ${args.budget:,.2f}):")
    for o in plan:
        print(f"  {o.side:5s} {o.ticker:6s} ≈ ${o.dollars:,.2f}   {o.why}")
    if not args.submit:
        print("\nPreview only. Add --submit to send these to your paper account.")
        return
    if not info["Market open now"]:
        print("\nNote: the market is closed, so the orders will wait and fill at the next open.")
    for line in ba.submit_orders(client, plan):
        print("  " + line)


def cmd_luck(args):
    s = strategy_from(args)
    start = default_start(args)
    opens, closes = load_prices(tickers_from(args) + [BENCHMARK], warmup_start(start, s.warmup_days), args.demo)

    def progress(frac, msg):
        print(f"\r  {frac * 100:5.1f}%  {msg:40s}", end="", flush=True)

    r = luck_test(opens, closes, args.cash, s, start, runs=args.runs, cost_bps=args.cost_bps,
                  fractional=not args.whole_shares, sizing_method=args.sizing, progress=progress,
                  monthly=args.monthly, never_sell=args.never_sell)
    q = r.monkey_ends.quantile([0.05, 0.5, 0.95])
    print(f"\n\nLuck test: {s.beginner_name} vs {args.runs} random pickers{tag(args)}")
    print(f"  Your strategy ended at:  ${r.strategy_end:,.2f}")
    print(f"  Monkeys: middle 90% ended between ${q[0.05]:,.2f} and ${q[0.95]:,.2f} (typical ${q[0.5]:,.2f})")
    print(f"  Your strategy beat {r.beat_pct:.0f}% of them.")
    print(f"  {r.verdict()}")


def cmd_holdings(args):
    from analysis import holdings_sweep, sweep_verdict

    s = strategy_from(args)
    start = default_start(args) - pd.DateOffset(months=9)
    tickers = tickers_from(args)
    opens, closes = load_prices(tickers + [BENCHMARK], warmup_start(start, s.warmup_days), args.demo)
    counts = [n for n in (1, 2, 3, 5, 8, 10, 15, 20, 30) if n <= max(3, len(tickers))]

    def progress(frac, msg):
        print(f"\r  {frac * 100:5.1f}%  {msg:45s}", end="", flush=True)

    table = holdings_sweep(opens, closes, args.cash, s, start, counts=counts, cost_bps=args.cost_bps,
                           fractional=not args.whole_shares, sizing_method=args.sizing, tax=tax_from(args),
                           progress=progress)
    print(f"\n\nHow many stocks should {s.beginner_name} hold? (median of 4 start dates){tag(args)}\n")
    shown = table.copy()
    for c in ("per_year_median", "after_tax_per_year_median", "worst_drop", "timing_luck"):
        shown[c] = (shown[c] * 100).map("{:+.1f}".format)
    shown["sharpe_median"] = shown["sharpe_median"].map("{:.2f}".format)
    print(shown.to_string(index=False))
    print("\n" + sweep_verdict(table).replace("**", ""))


def cmd_account(args):
    import real_account as ra

    acct = ra.load()
    if not acct.lots and not acct.cash:
        print("No real account set up yet. Enter your holdings in the app's 'Account' tab.")
        return
    s, warn = settings.build_strategy(acct.strategy_key, USER)
    tickers = tickers_from(args)
    held = sorted(acct.shares())
    today = pd.Timestamp.today().normalize()
    _, closes = load_prices(sorted(set(tickers) | set(held)), warmup_start(today, s.warmup_days), args.demo)
    managed = [t for t in tickers if t in closes.columns]
    status = ra.trade_day_status(acct, closes.index, ra.schedule_days(acct, s))
    print(f"\nYour real account follows {s.beginner_name}. {status['why']}{tag(args)}")
    if not status["trade_day"] and not args.anyway:
        print(f"Not a trade day. Next: about {status['next'].date()}. (Add --anyway to see the plan.)")
        return
    vol = sizing.volatility(closes[managed]) if args.sizing != "equal" else None
    plan = ra.plan_trades(acct, s, closes[managed], tax_from(args), args.sizing, vol, args.cost_bps)
    if plan.orders.empty:
        print("No orders needed: the account already matches.")
    else:
        print("\nOrders to place (sells first):")
        print(plan.orders.round({"shares": 4, "est_price": 2, "dollars": 2, "est_tax": 2}).to_string(index=False))
    for _, h in plan.held_back.iterrows():
        print(f"Held back: {h['ticker']}: {h['why']}")
    print("\nRecord the trades in the app after placing them. Estimates only, not tax or investment advice.")


def cmd_sec_download(args):
    """Fill the SEC cache in one go, at a polite pace, so the app doesn't have to."""
    import sec_data

    if args.demo:
        print("Practice data makes up its own SEC data, so there's nothing to download.")
        return
    sec_data.set_demo(False)
    tickers = tickers_from(args)
    today = pd.Timestamp.today().normalize()
    start = today - pd.DateOffset(years=args.years)
    minutes = len(tickers) * sec_data.MIN_SECONDS_BETWEEN_REQUESTS * 1.5 / 60
    print(f"Getting SEC data for {len(tickers)} stocks, about 4 requests per second (the SEC allows 10).")
    print(f"First time: roughly {max(1, round(minutes))}-{max(2, round(minutes * 2))} minutes. "
          "Already-saved companies are skipped. It's safe to stop (Ctrl+C) and run again later.\n")
    sec_data.release_dates(tickers, start, today)
    sec_data.fundamentals(tickers, pd.bdate_range(start, today))
    for w in sec_data.warnings():
        print("Note:", w)
    print("\nDone. The app will use the saved data.")


def cmd_congress_download(args):
    """Download the House's stock-trade disclosures once (later runs only add what's new)."""
    import congress

    if args.demo:
        print("Practice data makes up its own Congress trades, so there's nothing to download.")
        return
    congress.sec_data.set_demo(False)
    print("Downloading House stock-trade disclosures from the House Clerk (free, official), about 2 per second.")
    print("The first time this is thousands of small PDFs and can take an hour or two. It's safe to stop "
          "(Ctrl+C) and run again later: it continues where it left off.\n")
    try:
        result = congress.update(args.years)
    except KeyboardInterrupt:
        print("\nStopped. Everything read so far is saved; run the same command to continue.")
        return
    info = congress.coverage()
    print(f"\nDone: {result['new_trades']} new stock trades found.")
    if info:
        print(f"Saved: {info['trades']:,} trades by {info['members']} members, filed "
              f"{info['first'].date()} to {info['last'].date()}. Median delay from trade to disclosure: "
              f"{info['median_delay_days']:.0f} days. Unreadable (scanned paper) filings skipped: "
              f"{info['unreadable']}.")


def cmd_senate_download(args):
    """Download Senators' stock-trade disclosures from the Senate eFD site (later runs add what's new)."""
    import senate

    if args.demo:
        print("Practice data makes up its own Congress trades, so there's nothing to download.")
        return
    senate.sec_data.set_demo(False)
    print("Downloading Senators' stock-trade reports from efdsearch.senate.gov, about 1 request every 3 seconds.")
    print("By continuing you accept the site's terms: these reports may not be used for commercial purposes, "
          "credit ratings or fundraising (personal learning is fine).")
    print("Safe to stop (Ctrl+C) and run again later: finished reports are remembered.\n")
    try:
        result = senate.update(args.years)
    except KeyboardInterrupt:
        print("\nStopped. Everything read so far is saved; run the same command to continue.")
        return
    except senate.SenateDataError as e:
        print(f"\n{e}")
        return
    info = senate.coverage()
    print(f"\nDone: {result['new_trades']} new stock trades found.")
    if info:
        print(f"Saved: {info['trades']:,} Senate stock trades by {info['members']} senators, filed "
              f"{info['first'].date()} to {info['last'].date()}. Scanned paper reports skipped: {info['paper']}.")


def cmd_reddit_download(args):
    """Download r/wallstreetbets daily top-50 tickers (comments and mood) from tradestie.com."""
    import reddit

    if args.demo:
        print("Practice data makes up its own Reddit chatter, so there's nothing to download.")
        return
    reddit.sec_data.set_demo(False)
    print("Downloading r/wallstreetbets daily top-50 tickers from tradestie.com (data from tradestie.com).")
    print("Safe to stop (Ctrl+C) and run again later: finished days are kept.\n")
    try:
        reddit.update()
    except KeyboardInterrupt:
        print("\nStopped. Finished days are saved; run the same command to continue.")
    except reddit.RedditDataError as e:
        print(f"\n{e}")
    info = reddit.coverage()
    if info:
        print(f"\nSaved: {info['days']:,} days with data, {info['first'].date()} to {info['last'].date()}, "
              f"{info['tickers']:,} different tickers.")


def cmd_news_download(args):
    """Download the USA/world news gauge (two quick files), then sector news from GDELT (slow)."""
    import news

    if args.demo:
        print("Practice data makes up its own news data, so there's nothing to download.")
        return
    news.sec_data.set_demo(False)
    print("1) The news gauge: USA economic news sentiment (San Francisco Fed) and world geopolitical risk.")
    news.fed_update()
    if args.gauge_only:
        print("\nSkipping sector news (--gauge-only).")
    else:
        print("\n2) Sector news from GDELT. GDELT is often very busy, so this part can take hours or days.")
        print("   Safe to stop (Ctrl+C) anytime: finished searches are kept, and News tilt already works "
              "on the news gauge alone.\n")
        try:
            news.update(args.years)
        except KeyboardInterrupt:
            print("\nStopped. Finished searches are saved; run the same command to continue.")
        except news.NewsDataError as e:
            print(f"\n{e}")
    info = news.coverage()
    print("\nSaved:")
    for key, src in news.FED_SOURCES.items():
        print(f"  {src['label']}: " + (f"through {info[key].date()}" if key in info else "not downloaded"))
    print(f"  Sector news: {info['sectors_ready']} of {info['sectors_total']} sectors complete"
          + ("" if info["sectors_ready"] == info["sectors_total"] else
             " (News tilt uses the news gauge alone until all are in)"))


def cmd_daily(args):
    import daily_run
    for line in daily_run.run(args.demo):
        print(line)


# ---------------------------------------------------------------- CLI wiring
def main():
    p = argparse.ArgumentParser(description="Market Lab: learn by testing simple trading strategies.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--demo", action="store_true", help="use made-up prices (offline)")
    g = USER["general"]
    common.add_argument("--strategy", choices=list(STRATEGIES),
                        default=g["strategy"] if g["strategy"] in STRATEGIES else "momentum",
                        help="momentum, dip, combo (Mix both), quality, drift (earnings), factors (all signals), "
                             "team (team of strategies), congress (Copy Congress), news (News tilt), reddit (Reddit crowd), "
                             "tilt (Tilted list), "
                             "mine (my_strategy.py)")
    common.add_argument("--sizing", choices=list(sizing.METHODS), default=g["sizing"],
                        help="equal, or inverse_vol (less money in jumpy stocks)")
    common.add_argument("--set", action="append", metavar="NAME=VALUE",
                        help="change a strategy setting, e.g. --set top_n=5 (repeatable)")
    common.add_argument("--tickers", help="comma-separated list instead of the default stock list")
    common.add_argument("--universe", choices=["custom", "sp500"], default=USER["stocks"].get("universe", "custom"),
                        help="custom = your list in my_settings.toml, sp500 = every S&P 500 company")
    common.add_argument("--whole-shares", action="store_true", help="no fractional shares")
    common.add_argument("--exclude", help="comma-separated tickers to always leave out")
    common.add_argument("--allow-weapons", action="store_true", help="turn off the weapons/defense screen")
    common.add_argument("--lenient-funds", action="store_true",
                        help="keep broad funds (IWM, QQQ...) that hold some defense companies")
    common.add_argument("--cost-bps", type=float, default=float(g["cost_bps"]),
                        help="cost per trade in basis points (5 = 0.05%%)")
    common.add_argument("--cash", type=float, default=float(g["amount"]))
    common.add_argument("--monthly", type=float, default=0.0, help="backtest/compare: add this much every month")
    common.add_argument("--never-sell", action="store_true", help="backtest/compare: only ever buy")
    common.add_argument("--account", choices=["taxable", "retirement"],
                        help="tax treatment (default from [taxes] in my_settings.toml)")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backtest", parents=[common], help="test-run a strategy on past prices")
    b.add_argument("--start", help="start date YYYY-MM-DD (default: 3 years ago)")
    b.add_argument("--rebalance-days", type=int, help="trade every N trading days (default depends on strategy)")
    b.set_defaults(func=cmd_backtest)

    g = sub.add_parser("suggest", parents=[common], help="what would it buy today?")
    g.add_argument("--save", action="store_true", help="record as a paper purchase")
    g.set_defaults(func=cmd_suggest)

    sub.add_parser("check", parents=[common], help="how are my paper purchases doing?").set_defaults(func=cmd_check)

    c = sub.add_parser("compare", parents=[common], help="both strategies vs SPY over the same period")
    c.add_argument("--start", help="start date YYYY-MM-DD (default: 3 years ago)")
    c.set_defaults(func=cmd_compare)

    w = sub.add_parser("walkforward", parents=[common], help="honest tune-then-trade testing")
    w.add_argument("--start", help="first trading-window date (default: 3 years ago)")
    w.add_argument("--train-months", type=int, default=24)
    w.add_argument("--test-months", type=int, default=6)
    w.set_defaults(func=cmd_walkforward)

    lk = sub.add_parser("luck", parents=[common], help="race the strategy against random pickers")
    lk.add_argument("--start", help="start date YYYY-MM-DD (default: 3 years ago)")
    lk.add_argument("--runs", type=int, default=int(USER["luck_test"]["runs"]))
    lk.set_defaults(func=cmd_luck)

    sub.add_parser("daily", parents=[common], help="advance the daily paper accounts").set_defaults(func=cmd_daily)

    sd = sub.add_parser("sec-download", parents=[common], help="download SEC data once, politely")
    sd.add_argument("--years", type=int, default=6, help="how many years of earnings dates to cover")
    sd.set_defaults(func=cmd_sec_download)

    cd = sub.add_parser("congress-download", parents=[common], help="download House trade disclosures once")
    cd.add_argument("--years", type=int, default=11, help="how many years back (filings start around 2014)")
    cd.set_defaults(func=cmd_congress_download)

    sd = sub.add_parser("senate-download", parents=[common], help="download Senate trade disclosures once")
    sd.add_argument("--years", type=int, default=11, help="how many years back")
    sd.set_defaults(func=cmd_senate_download)

    rd = sub.add_parser("reddit-download", parents=[common], help="download r/wallstreetbets chatter once")
    rd.set_defaults(func=cmd_reddit_download)

    nd = sub.add_parser("news-download", parents=[common], help="download daily news tone by sector once")
    nd.add_argument("--years", type=int, default=10, help="how many years back (GDELT starts in 2017)")
    nd.add_argument("--gauge-only", action="store_true", help="only the USA/world news gauge (skip slow GDELT)")
    nd.set_defaults(func=cmd_news_download)

    h = sub.add_parser("holdings", parents=[common], help="how many stocks should the strategy hold?")
    h.add_argument("--start", help="last of the 4 start dates (default: 3 years ago)")
    h.set_defaults(func=cmd_holdings)

    rk = sub.add_parser("risk", parents=[common], help="VaR, Expected Shortfall, VaR backtests, significance")
    rk.add_argument("--start", help="backtest start date YYYY-MM-DD (default: 3 years ago)")
    rk.add_argument("--rebalance-days", type=int)
    rk.add_argument("--portfolio", choices=["strategy", "account"], default="strategy",
                    help="the backtest's final holdings, or your real account")
    rk.add_argument("--days", type=int, default=500, help="history for the historical simulation")
    rk.add_argument("--horizon", type=int, default=1, help="days (10 = the regulatory horizon)")
    rk.set_defaults(func=cmd_risk)

    cr = sub.add_parser("credit", parents=[common], help="Merton default probabilities from stock prices")
    cr.add_argument("--held", action="store_true", help="only the stocks in your real account")
    cr.add_argument("--rate", type=float, default=4.0, help="risk-free rate in %% (default 4)")
    cr.add_argument("--years", type=float, default=1.0, help="horizon in years")
    cr.add_argument("--debt", choices=["kmv", "total"], default="kmv", help="debt point rule")
    cr.add_argument("--top", type=int, default=30, help="show the N riskiest")
    cr.add_argument("--vol", choices=["1y", "3y", "ewma"], default="1y", help="equity volatility estimate")
    cr.set_defaults(func=cmd_credit)

    ac = sub.add_parser("account", parents=[common], help="today's orders for your real account")
    ac.add_argument("--anyway", action="store_true", help="show the plan even if it's not a trade day")
    ac.set_defaults(func=cmd_account)

    a = sub.add_parser("alpaca", parents=[common], help="sync picks to an Alpaca paper account")
    a.add_argument("--budget", type=float, required=True, help="dollars of the paper account to manage")
    a.add_argument("--submit", action="store_true", help="actually send the orders (paper only)")
    a.set_defaults(func=cmd_alpaca)

    args = p.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
