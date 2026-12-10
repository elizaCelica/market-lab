"""
daily_run.py — advance every daily paper account by one trading day.

Run it by hand:          python daily_run.py
Try it with fake data:   python daily_run.py --demo
Run it automatically every weekday evening:  ./schedule_daily.sh install

Which strategies and how much pretend money: see [daily] in my_settings.toml.
Each run adds one line per strategy to logs/daily.log.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import paper_account
import real_account
import settings
from data import history_start, load_prices
from screens import apply_filter, lookup_profiles, needs_lookup
from strategies import BENCHMARK, STRATEGIES

LOG = Path(__file__).parent / "logs" / "daily.log"


def refresh_downloads(keys, demo: bool) -> list[str]:
    """Top up the downloaded data (Congress trades, news tone) that today's strategies use.
    Only new filings / the current year are fetched, so this is quick after the first download."""
    lines = []
    if demo:
        return lines
    if "congress" in keys:
        import congress
        try:
            n = congress.update(years=2, progress=lambda m: None)["new_trades"]
            lines.append(f"Congress trades: {n} new House trades added.")
            if congress.SENATE_TRADES_FILE.exists():
                import senate
                n = senate.update(years=1, progress=lambda m: None)["new_trades"]
                lines.append(f"Congress trades: {n} new Senate trades added.")
        except Exception as e:
            lines.append(f"Congress trades: couldn't update ({e}); using saved data.")
    if "reddit" in keys:
        import reddit
        try:
            n = reddit.update(progress=lambda m: None)["days"]
            lines.append(f"Reddit chatter: {n} new days added.")
        except Exception as e:
            lines.append(f"Reddit chatter: couldn't update ({e}); using saved data.")
    if "news" in keys:
        import news
        try:
            news.fed_update(progress=lambda m: None)
            lines.append("News gauge: updated.")
        except Exception as e:
            lines.append(f"News gauge: couldn't update ({e}); using saved data.")
        try:
            # GDELT sector news: one quick try per search, no long waits (it continues tomorrow if busy)
            news.update(years=2, progress=lambda m: None, patient=False)
        except Exception as e:
            lines.append(f"Sector news: GDELT busy ({e}); will try again tomorrow.")
    return lines


def run(demo: bool = False) -> list[str]:
    s, err = settings.load()
    settings.configure_sec(s)
    lines = [err] if err else []
    tickers, profiles, note = settings.stock_universe(s, demo)
    import universe as universe_module
    universe_module.set_membership(profiles if (s["stocks"].get("universe") == "sp500" and not demo) else None)
    if note and "Couldn't" in note:
        lines.append(note)
    unknown = [t for t in needs_lookup(tickers) if t not in profiles]
    if unknown and not demo:
        profiles = {**profiles, **lookup_profiles(unknown)}
    tickers, excluded = apply_filter(tickers, settings.values_filter(s), profiles)

    strategies = []
    for key in s["daily"]["strategies"]:
        if key not in STRATEGIES:
            lines.append(f"Skipping unknown strategy '{key}' (choices: {', '.join(STRATEGIES)})")
            continue
        strat, warn = settings.build_strategy(key, s)
        if warn:
            lines.append(warn)
        strategies.append(strat)
    if not strategies:
        return lines + ["No strategies to run. Check [daily] strategies in my_settings.toml."]

    acct = real_account.load() if real_account.ACCOUNT_FILE.exists() else None
    acct_strategy = None
    if acct and (acct.lots or acct.cash or acct.monthly_amount) and acct.strategy_key in STRATEGIES:
        acct_strategy = real_account.account_strategy(acct, settings.build_strategy(acct.strategy_key, s)[0])
    in_use = {st.key for st in strategies} | ({acct_strategy.key} if acct_strategy else set())
    lines += refresh_downloads(in_use, demo)
    warm = max(st.warmup_days for st in strategies + ([acct_strategy] if acct_strategy else []))
    today = __import__("pandas").Timestamp.today().normalize()
    _, closes = load_prices(tickers + [BENCHMARK], history_start(today, warm), demo=demo)
    for strat in strategies:
        try:
            lines.append(paper_account.run_day(strat, closes, float(s["daily"]["budget"]),
                                               sizing_method=s["general"]["sizing"],
                                               cost_bps=float(s["general"]["cost_bps"]), demo=demo))
        except Exception as e:  # one strategy failing shouldn't stop the others
            lines.append(f"{strat.beginner_name}: failed ({type(e).__name__}: {e})")

    if acct_strategy and acct.mode == "monthly":
        status = real_account.monthly_status(acct, closes.index)
        if status["buy_day"]:
            msg = (f"Monthly buy day: add ${acct.monthly_amount:,.0f} and buy this month's picks. "
                   "Open Market Lab > Account.")
            lines.append("Your real account: " + msg)
            if status["day_of_month"] <= 3 and s["notifications"].get("trade_day", True) and not demo:
                real_account.notify(msg)   # the first 3 trading days only, so it doesn't nag all month
        else:
            lines.append(f"Your real account: {status['why']} Next: about {status['next'].date()}.")
    elif acct_strategy:
        status = real_account.trade_day_status(acct, closes.index, real_account.schedule_days(acct, acct_strategy))
        if status["trade_day"]:
            msg = (f"Trade day for your real account ({acct_strategy.beginner_name}). "
                   "Open Market Lab > Account to see the orders.")
            lines.append("Your real account: " + msg)
            if s["notifications"].get("trade_day", True) and not demo:
                real_account.notify(msg)
        else:
            lines.append(f"Your real account: not a trade day ({status['why']}) Next: about {status['next'].date()}.")
    return lines


def main():
    demo = "--demo" in sys.argv
    stamp = time.strftime("%Y-%m-%d %H:%M")
    try:
        lines = run(demo)
    except Exception as e:
        lines = [f"Daily run failed: {type(e).__name__}: {e}"]
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        for line in lines:
            f.write(f"{stamp}{' [demo]' if demo else ''}  {line}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
