"""
app.py — the Market Lab GUI.  Start it with:   python -m streamlit run app.py

Streamlit re-runs this whole script from top to bottom every time you click
or change something. That's why there are no callbacks: each widget simply
returns its current value, and the page is redrawn from those values.
Slow things (downloading prices) are wrapped in @st.cache_data so a re-run
reuses the earlier result instead of downloading again.

Layout of this file:
  1. helpers
  2. sidebar: settings -> builds `strategy`, `tickers`, `start`, `cash`, `sizing_method`...
  3. one function per tab (tab_picks, tab_test_run, ...)
  4. the bottom draws the tabs

Beginner mode: plain-language results, a few simple controls.
Advanced mode: every setting, full tables, walk-forward testing, Alpaca paper trading.
Your defaults live in my_settings.toml (or use "Save as my defaults" in the sidebar).
"""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

import ledger
import paper_account
import real_account
import settings
import sizing
import strategies as strategies_module
from analysis import compare_strategies, holdings_sweep, luck_test, settings_grid, sweep_verdict, walk_forward
from backtest import growth_index, metrics, run_backtest, summarize
from data import history_start, load_prices
from glossary import GLOSSARY
from screens import ValuesFilter, apply_filter, lookup_profiles, needs_lookup
import congress
import credit
import news
import reddit
import risk
import significance
from strategies import BENCHMARK, NEEDS_DOWNLOAD, NEEDS_SEC, STRATEGIES, make_strategy
from taxes import TaxSettings, after_tax_hold, after_tax_strategy, after_tax_yardsticks

STYLE = """
<style>
  /* Numbers line up in columns (tabular figures), like a spreadsheet */
  [data-testid="stMetricValue"], [data-testid="stDataFrame"], td { font-variant-numeric: tabular-nums; }
  [data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 600; }
  [data-testid="stMetricLabel"] p { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em;
                                    color: #5b6472; }
  h3 { font-weight: 600; letter-spacing: -0.01em; }
  .stAppDeployButton { display: none; }
</style>
"""

st.set_page_config(page_title="Market Lab", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
TODAY = pd.Timestamp.today().normalize()
MONEY = st.column_config.NumberColumn(format="$%.2f")
PCT = st.column_config.NumberColumn(format="%.1f%%")


# ================================================================ 1. helpers
@st.cache_data(ttl=3600, show_spinner="Getting prices...")
def get_prices(tickers: tuple, start: str, demo: bool):
    return load_prices(list(tickers), start, demo=demo)


@st.cache_data(ttl=86400, show_spinner="Checking what these tickers are...")
def cached_profiles(tickers: tuple):
    return lookup_profiles(list(tickers))


def money(x):
    return f"${x:,.2f}"


def pct(x):
    return f"{x * 100:+.1f}%"


class Stop(Exception):
    """Raised to end one tab early without stopping the rest of the page."""


def fail(e):
    st.error(f"Couldn't finish that: {e}")
    raise Stop


def section(tab, fn):
    """Draw one tab. If something goes wrong there, show the error and keep the other tabs working."""
    with tab:
        try:
            fn()
        except Stop:
            pass
        except Exception as e:  # unexpected problems: show them instead of a blank tab
            st.exception(e)


def strategy_label(key, advanced):
    cls = STRATEGIES[key]
    if advanced and cls.name != cls.beginner_name:
        return f"{cls.name} ({cls.beginner_name})"
    return cls.beginner_name


# ================================================================ 2. sidebar
user, settings_error = settings.load()
settings.configure_sec(user)
import sec_data  # noqa: E402
sec_data.clear_warnings()
my_strategy_error = strategies_module.load_my_strategy(reload=True)  # picks up edits to my_strategy.py
g = user["general"]

st.sidebar.title("Market Lab")
if settings_error:
    st.sidebar.error(settings_error)
if my_strategy_error:
    st.sidebar.warning(f"my_strategy.py has a problem, so “My strategy” is hidden until it's fixed:\n\n"
                       f"`{my_strategy_error}`")

advanced = st.sidebar.toggle("Advanced mode", value=False,
                             help="Beginner mode keeps things simple. Advanced shows every setting and extra tools.")
demo = st.sidebar.toggle("Practice data (offline)", value=False,
                         help="Use made-up prices. Handy for trying things without internet. Results mean nothing.")
cash = st.sidebar.number_input("Amount to test with ($)", min_value=10.0, max_value=10_000_000.0,
                               value=float(g["amount"]), step=50.0)
monthly = st.sidebar.number_input("Add each month ($)", min_value=0.0, max_value=1_000_000.0, value=0.0, step=25.0,
                                  help="Backtests and Compare add this on the first trading day of every month, "
                                       "and the yardsticks get the same deposits. 0 = one starting amount only.")
never_sell = st.sidebar.checkbox("Never sell (new money only)", value=False,
                                 help="The strategy only ever buys: its choices steer where the starting money "
                                      "and each deposit go, but nothing is ever sold. Keeps taxes as low as "
                                      "buy-and-hold. Best with 'Add each month'.")

keys = list(STRATEGIES)
default_key = g["strategy"] if g["strategy"] in keys else keys[0]
strategy_key = st.sidebar.radio("Strategy", keys, index=keys.index(default_key),
                                format_func=lambda k: strategy_label(k, advanced))
base, settings_warning = settings.build_strategy(strategy_key, user)
if settings_warning:
    st.sidebar.warning(settings_warning)
st.sidebar.caption(base.advanced_summary if advanced else base.beginner_summary)

sizing_keys = list(sizing.METHODS)
sizing_method = st.sidebar.radio(
    "Split the money", sizing_keys, index=sizing_keys.index(g["sizing"]) if g["sizing"] in sizing_keys else 0,
    format_func=lambda k: sizing.METHODS[k][0],
    help="Evenly, or put less money into stocks whose price jumps around a lot (see sizing.py).")

universe_keys = ["custom", "sp500"]
saved_universe = user["stocks"].get("universe", "custom")
universe_kind = st.sidebar.radio(
    "Stocks to choose from", universe_keys, index=universe_keys.index(saved_universe) if saved_universe in
    universe_keys else 0, format_func=lambda k: {"custom": f"My list ({len(user['stocks']['list'])})",
                                                  "sp500": "S&P 500 (about 500)"}[k],
    help="More stocks gives strategies more to choose from. The first S&P 500 download takes a minute or two.")
universe_note_slot = st.sidebar.empty()   # filled in below, once the list is loaded, so the note sits right here

if advanced:
    with st.sidebar.expander("Strategy settings", expanded=True):
        values = {}
        for p in base.params:
            if p.min == 0 and p.max == 1:   # on/off settings show as checkboxes
                values[p.name] = int(st.checkbox(p.label, value=bool(base.values[p.name]), help=p.help))
            else:
                values[p.name] = st.slider(p.label, p.min, p.max, int(base.values[p.name]), help=p.help)
        rebalance_days = st.slider("Trade every N trading days", 1, 63, base.default_rebalance_days,
                                   help="1 = daily, 5 = weekly, 21 = monthly, 63 = quarterly. "
                                        "More trading means more costs.")
    with st.sidebar.expander("Test settings"):
        start = pd.Timestamp(st.date_input(
            "Start date", (TODAY - pd.DateOffset(years=int(g["years"]))).date(),
            min_value=pd.Timestamp("2005-01-01").date(), max_value=TODAY.date()))
        cost_bps = st.slider("Cost per trade (basis points)", 0.0, 50.0, float(g["cost_bps"]), 0.5,
                             help="5 bps = 0.05%. Covers the bid/ask spread and slippage.")
        whole_shares = st.checkbox("Whole shares only", value=bool(g["whole_shares"]))
        ticker_text = st.text_area("My list", ", ".join(user["stocks"]["list"]), height=110,
                                   disabled=universe_kind != "custom",
                                   help="Comma-separated tickers, used when 'My list' is chosen above.")
        custom_list = [t.strip().upper() for t in ticker_text.split(",") if t.strip()]
        luck_runs = st.slider("Luck test: number of monkeys", 50, 1000, int(user["luck_test"]["runs"]), 50)
    strategy = make_strategy(strategy_key, **values)
else:
    year_options = [1, 2, 3, 5, 10]
    years = st.sidebar.select_slider("Test over the last", options=year_options,
                                     value=int(g["years"]) if int(g["years"]) in year_options else 3,
                                     format_func=lambda y: f"{y} year{'s' if y > 1 else ''}")
    start = TODAY - pd.DateOffset(years=years)
    st.sidebar.markdown("**Extra safety rules**")
    use_regime = st.sidebar.checkbox("Go to cash when the market is falling", value=bool(base.regime_filter),
                                     help="Holds cash whenever your stock list as a whole is below its "
                                          "long-term average. Aims to dodge crashes; sometimes misses rebounds.")
    use_earnings = st.sidebar.checkbox("Avoid stocks with earnings coming up",
                                       value=bool(base.avoid_earnings_days),
                                       help="Skips stocks expected to report earnings within about 5 trading "
                                            "days, since earnings news makes prices jump unpredictably.")
    strategy = base.with_values(regime_filter=int(use_regime),
                                avoid_earnings_days=(base.avoid_earnings_days or 5) if use_earnings else 0)
    rebalance_days, cost_bps, whole_shares = None, float(g["cost_bps"]), bool(g["whole_shares"])
    custom_list = [t.upper() for t in user["stocks"]["list"]]
    luck_runs = int(user["luck_test"]["runs"])

tickers, known_profiles, universe_note = settings.stock_universe(
    {**user, "stocks": {**user["stocks"], "list": custom_list}}, demo, universe_kind)
import universe as universe_module  # noqa: E402
universe_module.set_membership(known_profiles if (universe_kind == "sp500" and not demo) else None)
if universe_module.membership_active():
    universe_note += (" Point-in-time: each stock only counts from the date it joined the index. "
                      "(Companies that left the index are still missing.)")
if universe_note:
    universe_note_slot.caption(universe_note)

# ---- SEC data: some strategies and the earnings filter need it (free, but the SEC wants a contact)
uses_sec = (strategy_key in NEEDS_SEC or bool(strategy.avoid_earnings_days)
            or (strategy_key == "tilt" and strategy.values.get("factor") == 1))
if uses_sec and not demo and "@" not in user["sec"].get("contact", ""):
    with st.sidebar.container(border=True):
        st.warning("This needs free SEC data. The SEC asks every user for a name and email.")
        contact = st.text_input("Your name and email", placeholder="Your Name you@example.com")
        if st.button("Save SEC contact") and "@" in contact:
            settings.save({**user, "sec": {"contact": contact.strip()}})
            st.rerun()

# ---- downloaded data: Copy Congress and News tilt get theirs with a one-time command
def has_download(key: str) -> bool:
    if demo:
        return True
    if key == "congress":
        return congress.TRADES_FILE.exists() or congress.SENATE_TRADES_FILE.exists()
    return reddit.has_data() if key == "reddit" else news.has_data()


if strategy_key in NEEDS_DOWNLOAD:
    command, what = NEEDS_DOWNLOAD[strategy_key]
    if not has_download(strategy_key):
        st.sidebar.warning(f"**{strategy.beginner_name}** needs {what} downloaded once. In Terminal, in your "
                           f"market-lab folder, run:\n\n`{command}`\n\nThen click Rerun. (The daily auto-run "
                           "keeps it up to date after that.)")
    elif not demo and strategy_key == "congress":
        info = congress.coverage()
        if info:
            delay = info["median_delay_days"]
            by = info.get("by_chamber", {})
            st.sidebar.caption(f"Disclosures: {by.get('house', 0):,} House and {by.get('senate', 0):,} Senate stock "
                               f"trades ({info['members']} members), "
                               f"filed through {info['last'].date()}. Typical wait from trade to disclosure: "
                               f"{delay:.0f} days." if delay is not None else "")
    elif not demo and strategy_key == "reddit":
        info = reddit.coverage()
        if info:
            st.sidebar.caption(f"r/wallstreetbets top-50 tickers per day, {info['first'].date()} to "
                               f"{info['last'].date()} ({info['days']:,} days; data from tradestie.com). Days before "
                               "that have no chatter, so the strategy holds cash until then. Picks only from your "
                               "stock list.")
    elif not demo and strategy_key == "news":
        info = news.coverage()
        parts = [f"{news.FED_SOURCES[k]['label']} through {info[k].date()}" for k in news.FED_SOURCES if k in info]
        sectors = (f"Sector news: all {info['sectors_total']} sectors downloaded, so the sector tilt is on."
                   if info["sectors_ready"] == info["sectors_total"] else
                   f"Sector news: {info['sectors_ready']} of {info['sectors_total']} sectors downloaded. Until all "
                   "are in, News tilt picks the strongest stocks overall and uses the news gauge for cash. "
                   "`python main.py news-download` keeps filling them in.")
        st.sidebar.caption("News gauge: " + "; ".join(parts) + ". " + sectors)

# ---- exclusion screens: remove companies/funds you don't want to own, before anything else sees them
v = user["values"]
st.sidebar.markdown("**Exclusions**")
no_weapons = st.sidebar.checkbox("Skip weapons and defense companies", value=bool(v["skip_weapons"]),
                                 help="A negative screen, as used in sustainable investing. The list and the "
                                      "reasons are in screens.py.")
strict, custom = bool(v["strict_funds"]), tuple(v["always_exclude"])
if advanced:
    strict = st.sidebar.checkbox("Also skip broad funds that hold some defense companies", value=strict,
                                 disabled=not no_weapons, help="For example IWM and QQQ.")
    custom_text = st.sidebar.text_input("Always exclude these tickers", ", ".join(custom),
                                        help="Comma-separated, e.g. MSFT, AMZN")
    custom = tuple(t.strip().upper() for t in custom_text.split(",") if t.strip())
values_filter = ValuesFilter(no_weapons, strict, custom)
unknown = [t for t in needs_lookup(tickers) if t not in known_profiles]
profiles = {**known_profiles, **(cached_profiles(tuple(unknown)) if (unknown and not demo) else {})}
tickers, excluded = apply_filter(tickers, values_filter, profiles)
if not excluded.empty:
    with st.sidebar.expander(f"Filtered out ({len(excluded)})"):
        for _, row in excluded.iterrows():
            st.caption(f"**{row['ticker']}**: {row['reason']}")
if not tickers:
    st.error("Every stock in the list was filtered out. Add more tickers in Advanced mode → Test settings.")
    st.stop()

saved_tax = TaxSettings.from_settings(user)
with st.sidebar.expander("Taxes"):
    account_labels = {"taxable": "Regular brokerage account (taxed)",
                      "retirement": "Retirement account (IRA/401k: no tax on trades)"}
    account = st.radio("Account type", list(account_labels), format_func=account_labels.get,
                       index=0 if saved_tax.account != "retirement" else 1)
    st_rate, lt_rate, state_rate = (saved_tax.short_term_rate * 100, saved_tax.long_term_rate * 100,
                                    saved_tax.state_rate * 100)
    if advanced and account == "taxable":
        st_rate = st.number_input("Short-term rate % (= your income tax rate)", min_value=0.0, max_value=60.0,
                                  value=float(st_rate), step=1.0)
        lt_rate = st.number_input("Long-term rate % (0, 15 or 20 by income)", min_value=0.0, max_value=40.0,
                                  value=float(lt_rate), step=1.0)
        state_rate = st.number_input("State rate % on capital gains", min_value=0.0, max_value=20.0,
                                     value=float(state_rate), step=0.5)
    elif account == "taxable":
        st.caption(f"Using {st_rate:g}% short-term, {lt_rate:g}% long-term"
                   + (f", {state_rate:g}% state" if state_rate else "") + ". Change these in Advanced mode "
                   "or my_settings.toml.")
    st.caption("A learning estimate, not tax advice.")
tax_settings = TaxSettings(account, st_rate / 100, lt_rate / 100, state_rate / 100)

st.sidebar.divider()
if st.sidebar.button("Save as my defaults", help="Writes these choices to my_settings.toml."):
    new = dict(user)
    new["general"] = {"amount": cash, "strategy": strategy_key, "sizing": sizing_method,
                      "years": g["years"] if advanced else years, "cost_bps": cost_bps,
                      "whole_shares": whole_shares}
    new["values"] = {"skip_weapons": no_weapons, "strict_funds": strict,
                     "always_exclude": list(custom)}
    new["stocks"] = {"universe": universe_kind, "list": custom_list}
    new["taxes"] = {"account": account, "short_term_rate": st_rate, "long_term_rate": lt_rate,
                    "state_rate": state_rate}
    changed = {k: val for k, val in strategy.values.items() if val != STRATEGIES[strategy_key]().values[k]}
    new["params"] = {**(user.get("params") or {}), strategy_key: changed}
    if advanced:
        new["luck_test"] = {"runs": luck_runs}
    settings.save(new)
    st.sidebar.success("Saved to my_settings.toml.")
st.sidebar.caption("The app never places real orders. Backtests and paper trades use no money.")
if demo:
    st.warning("Practice data is on: these prices are made up, so the results mean nothing.")

tab_names = ["Picks", "Backtest", "Compare", "Luck test", "Portfolio size", "Risk", "Credit",
             "Paper trades", "Account", "Glossary"]
if advanced:
    tab_names += ["Walk-forward", "Alpaca paper"]
tabs = st.tabs(tab_names)


def backtest_prices(warmup_days):
    """Prices for the test period, plus SPY, plus enough history before it for the signals."""
    return get_prices(tuple(tickers + [BENCHMARK]), str(history_start(start, warmup_days).date()), demo)


@st.cache_data(ttl=3600, show_spinner="Running the backtest...", max_entries=6)
def _cached_backtest(key, values, tickers_, start_s, cash_, rebalance_days_, cost_bps_, fractional, sizing_,
                     monthly_, never_sell_, demo_):
    strat = make_strategy(key, **dict(values))
    opens, closes = get_prices(tuple(list(tickers_) + [BENCHMARK]),
                               str(history_start(pd.Timestamp(start_s), strat.warmup_days).date()), demo_)
    return run_backtest(opens, closes, cash_, strat, pd.Timestamp(start_s), rebalance_days=rebalance_days_,
                        cost_bps=cost_bps_, fractional=fractional, sizing_method=sizing_, monthly=monthly_,
                        never_sell=never_sell_)


def sidebar_backtest():
    """The backtest for the sidebar's settings. Cached, so the Backtest and Risk tabs share one run."""
    return _cached_backtest(strategy_key, tuple(sorted(strategy.values.items())), tuple(tickers),
                            str(start.date()), cash, rebalance_days, cost_bps, not whole_shares, sizing_method,
                            monthly, never_sell, demo)


# ================================================================ 3. tabs
def tab_picks():
    try:
        _, closes = get_prices(tuple(tickers), str(history_start(TODAY, strategy.warmup_days).date()), demo)
        day = closes.index[-1]
        vol = sizing.volatility(closes) if sizing_method != "equal" else None
        table = strategy.rank(closes, strategy.prepare(closes), day, sizing_method, vol)
        plan = ledger.plan_purchase(table, cash, whole_shares)
    except Exception as e:
        fail(e)

    st.subheader(f"Today's picks: {strategy.beginner_name}, {money(cash)}")
    st.caption(f"Based on closing prices from {day.date()}. A real order would fill at whatever the price "
               f"is when you buy. Money split: {sizing.METHODS[sizing_method][0].lower()}. "
               f"Exclusions: {values_filter.describe()}.")

    if plan.empty:
        st.info("Nothing qualifies today, so this strategy would keep the money in cash. "
                "That's a real decision too: sitting out is part of the strategy.")
    else:
        cols = st.columns(len(plan))
        for col, (_, p) in zip(cols, plan.iterrows()):
            with col:
                st.metric(p["ticker"], money(p["cost"]), help=f"{p['shares']:.4f} shares at {money(p['price'])}")
                st.caption(table.at[p["ticker"], "reason"])
        leftover = cash - plan["cost"].sum()
        if leftover > 0.01:
            st.caption(f"Kept in cash: {money(leftover)}")
        if st.button("Save as a paper purchase", type="primary",
                     help="Records this as a pretend purchase so you can see later how it did."):
            ledger.save_batch(plan, day, strategy.beginner_name, demo)
            st.success("Saved. Check the **Paper trades** tab in a few days to see how it's doing.")

    if advanced:
        st.markdown("#### Full ranking")
        signal_col = strategy.signal_label + (" %" if strategy.signal_unit == "%" else "")
        shown = table.rename(columns={"signal_%": signal_col})
        shown["weight"] = shown["weight"] * 100
        st.dataframe(shown, column_config={"price": MONEY, "200d_avg": MONEY, "weight": PCT,
                                           signal_col: PCT if strategy.signal_unit == "%" else
                                           st.column_config.NumberColumn(format="%.2f"), "dip_%": PCT,
                                           "sector_rank": st.column_config.NumberColumn(format="%.0f"),
                                           "news_gauge": st.column_config.NumberColumn(format="%+.2f"),
                                           "mood": st.column_config.NumberColumn(format="%+.2f"),
                                           "hit_rate_%": PCT, "crowd_ok": None,
                                           "quality_pct": st.column_config.NumberColumn(format="%.0f"),
                                           "momentum_%": PCT, "earnings_in_days": st.column_config.NumberColumn(
                                               "earnings in (days)", format="%.0f"),
                                           "score": st.column_config.NumberColumn(format="%.4f")})
        st.markdown("#### Purchase plan")
        st.dataframe(plan, hide_index=True, column_config={"price": MONEY, "cost": MONEY})
    else:
        with st.expander("Why not the others?"):
            others = table[~table["picked"]][["reason"]].rename(columns={"reason": "Reason"})
            if len(others) > 30:
                st.caption(f"The 30 closest of {len(others)} (turn on Advanced mode to see all):")
            st.dataframe(others.head(30))


def tab_test_run():
    try:
        opens, closes = backtest_prices(strategy.warmup_days)
        r = sidebar_backtest()
    except Exception as e:
        fail(e)

    dep = r.deposits
    ms, mb, mv = metrics(r.equity, dep), metrics(r.benchmark, dep), metrics(r.values_benchmark, dep)
    first, last = r.equity.index[0].date(), r.equity.index[-1].date()
    st.subheader(f"Backtest: {strategy.beginner_name}, {money(cash)}"
                 + (f", plus {money(monthly)} a month" if dep is not None else "")
                 + (" (never selling)" if never_sell else ""))
    if dep is None:
        st.write(
            f"If you had started with **{money(cash)}** on **{first}** and followed every suggestion, "
            f"you'd have **{money(ms['end'])}** by {last} (**{pct(ms['total_return'])}**). "
            f"Buying every stock on your list in equal amounts and doing nothing would have given "
            f"**{money(mv['end'])}** (**{pct(mv['total_return'])}**), and the S&P 500 **{money(mb['end'])}** "
            f"(**{pct(mb['total_return'])}**)."
        )
        change = lambda m: pct(m["total_return"])
    else:
        st.write(
            f"Starting with **{money(cash)}** on **{first}** and adding **{money(monthly)}** at the start of "
            f"every month, you'd have put in **{money(ms['money_in'])}** by {last}. Following every suggestion "
            f"would have grown that to **{money(ms['end'])}**. Putting the same money into every stock on your "
            f"list evenly gives **{money(mv['end'])}**, and into the S&P 500 **{money(mb['end'])}**."
        )
        st.caption("With monthly deposits, the percentages are “per dollar invested” (time-weighted): each "
                   "day's deposit is left out, so adding money never counts as a gain.")
        change = lambda m: f"{'+' if m['profit'] >= 0 else '-'}{money(abs(m['profit']))} profit"
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Strategy ended at", money(ms["end"]), change(ms))
    c2.metric("Your list, evenly", money(mv["end"]), change(mv),
              help="Every stock you allow, bought in equal amounts on day one and held"
                   + (" (each deposit split evenly too)" if dep is not None else "") + ". No picking at all.")
    c3.metric("S&P 500", money(mb["end"]), change(mb))
    c4.metric("Worst drop along the way", f"{ms['max_drawdown'] * 100:.1f}%",
              help="The biggest fall from a high point to a low point" +
                   (", per dollar invested (deposits left out)." if dep is not None else "."))
    c5.metric("Pretend trades", f"{len(r.trades)}")

    chart = pd.concat([r.equity.rename("Strategy"), r.values_benchmark, r.benchmark.rename("S&P 500")], axis=1)
    if dep is not None:
        chart["Money put in"] = cash + dep.cumsum()
    st.line_chart(chart, y_label="Account value ($)")

    if tax_settings.taxed:
        a = after_tax_strategy(r, closes, tax_settings)
        av, ab = after_tax_yardsticks(r, closes, tax_settings)
        st.markdown("##### After taxes, if you cashed out at the end")
        t1, t2, t3 = st.columns(3)
        t1.metric("Strategy after tax", money(a.value_after_tax), f"tax {money(a.total_tax)}", delta_color="off")
        t2.metric("Your list, evenly, after tax", money(av.value_after_tax), f"tax {money(av.total_tax)}",
                  delta_color="off")
        t3.metric("S&P 500 after tax", money(ab.value_after_tax), f"tax {money(ab.total_tax)}", delta_color="off")
        gains_total = a.short_term_gains + a.long_term_gains
        if a.short_term_gains > 0 and gains_total > 0:
            st.caption(f"{a.short_term_gains / gains_total * 100:.0f}% of the strategy's gains were short-term "
                       f"(held a year or less), taxed at your income rate. Buy-and-hold pays nothing until it "
                       f"sells, and then usually the lower long-term rate."
                       + (f" {a.wash_sales} sale(s) were wash sales (loss deferred)." if a.wash_sales else ""))
        st.caption("Negative tax means losses would lower the tax on your other income. "
                   "A learning estimate, not tax advice.")
        if advanced and len(a.by_year):
            with st.expander("Estimated tax by year"):
                st.dataframe(a.by_year, hide_index=True, column_config={
                    c: MONEY for c in ("short_term", "long_term", "deducted_from_income", "carried_forward", "tax")})

    if ms["end"] > max(mb["end"], mv["end"]):
        st.info("The strategy beat both yardsticks in this test. Before trusting it, try the **Luck test** tab "
                "and remember that backtests flatter strategies (see Glossary: survivorship bias, overfitting).",
                )
    elif ms["end"] < mv["end"]:
        st.info("Simply holding your whole list did better than picking from it. That's common: "
                "most stock-picking doesn't beat doing nothing, after costs.")
    else:
        st.info("Mixed result: it beat one yardstick but not the other.")

    if advanced:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Numbers")
            st.dataframe(pd.DataFrame({"Strategy": summarize(r.equity, dep), "Your list, evenly": summarize(
                r.values_benchmark, dep), "SPY buy & hold": summarize(r.benchmark, dep)}))
        with right:
            st.markdown("#### Drawdown (how far below its last high)")
            grown = [(n, growth_index(c, dep)) for n, c in
                     [("Strategy", r.equity), ("Your list", r.values_benchmark), ("SPY", r.benchmark)]]
            dd = pd.concat([(g / g.cummax() - 1).rename(n) for n, g in grown], axis=1) * 100
            st.line_chart(dd, y_label="% below high")
        st.markdown("#### Every pretend trade")
        st.dataframe(r.trades, hide_index=True, column_config={"price": MONEY, "value": MONEY})
        st.download_button("Download trades (CSV)", r.trades.to_csv(index=False), "backtest_trades.csv")
    else:
        with st.expander("See every pretend trade"):
            st.dataframe(r.trades, hide_index=True, column_config={"price": MONEY, "value": MONEY})


def tab_compare():
    st.subheader("All strategies against the benchmarks, same money and period")
    try:
        strats = [strategy if k == strategy_key else settings.build_strategy(k, user)[0] for k in STRATEGIES]
        opens, closes = backtest_prices(max(s.warmup_days for s in strats))
        eq, table = compare_strategies(opens, closes, cash, strats, start, cost_bps=cost_bps,
                                       fractional=not whole_shares, sizing_method=sizing_method,
                                       tax=tax_settings if tax_settings.taxed else None,
                                       monthly=monthly, never_sell=never_sell)
    except Exception as e:
        fail(e)

    st.line_chart(eq, y_label="Account value ($)")
    if monthly:
        st.caption(f"Everyone starts with {money(cash)} and adds {money(monthly)} each month"
                   + (", and no strategy ever sells" if never_sell else "") + ". “total return %” and “per year %” "
                   "are per dollar invested (deposits left out); “end value” includes the deposits.")
    late = [(name, d) for name, d in table["first_trade"].items()
            if d is not None and pd.notna(d) and (d - eq.index[0]).days > 45]
    if late:
        st.caption("Started late because their data begins later, so they held cash until then: "
                   + "; ".join(f"**{n}** (first trade {d.date()})" for n, d in late)
                   + ". For SEC-based strategies, run `python main.py sec-download --universe sp500 --years 11` "
                     "to get older earnings dates.")
    missing = [k for k in NEEDS_DOWNLOAD if k in STRATEGIES and not has_download(k)]
    if missing:
        st.caption("Not included until their data is downloaded: " + "; ".join(
            f"**{STRATEGIES[k].beginner_name}** (`{NEEDS_DOWNLOAD[k][0]}`)" for k in missing) + ".")
    taxed = "after_tax_end" in table
    ranked = table.sort_values("after_tax_end" if taxed else "end", ascending=False)
    if taxed:
        st.caption(f"Ranked by value after tax if cashed out at the end ({tax_settings.describe()}). "
                   "A learning estimate, not tax advice.")
    if advanced:
        shown = pd.DataFrame({
            "end value": ranked["end"], **({"after tax": ranked["after_tax_end"]} if taxed else {}),
            "total return %": ranked["total_return"] * 100,
            "per year %": ranked["cagr"] * 100, "worst drop %": ranked["max_drawdown"] * 100,
            "volatility %": ranked["volatility"] * 100, "Sharpe": ranked["sharpe"], "trades": ranked["trades"],
        })
        st.dataframe(shown, column_config={"end value": MONEY, "after tax": MONEY, "total return %": PCT,
                                           "per year %": PCT,
                                           "worst drop %": PCT, "volatility %": PCT,
                                           "Sharpe": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Sidebar settings apply to the selected strategy; the others use their defaults "
                   "(or [params] from my_settings.toml).")
    else:
        for place, (name, row) in enumerate(ranked.iterrows(), start=1):
            medal = f"{place}."
            after = f", **{money(row['after_tax_end'])} after tax**" if taxed else ""
            st.write(f"{medal} **{name}**: {money(row['end'])} ({pct(row['total_return'])}){after}, "
                     f"worst drop {row['max_drawdown'] * 100:.1f}%")
        st.caption("“Your list, evenly” and the S&P 500 involve no picking at all. A strategy only earns "
                   "its keep if it beats them. A higher end value with a much bigger worst drop isn't "
                   "always better: could you have stuck with it?")


def tab_luck():
    st.subheader("Luck test: strategy against random portfolios")
    st.write(
        f"This races “{strategy.beginner_name}” against **{luck_runs} random pickers**. Each one holds the "
        "same number of stocks, trades on the same schedule, pays the same costs and chooses from the same "
        "list, but picks **at random**. If your strategy lands in the middle of the pack, its result was "
        "mostly luck."
    )
    st.caption("One difference: monkeys always stay fully invested. A strategy that sits in cash during a "
               "rising market will look worse here, and one that dodged a crash will look better.")
    key = ("luck", strategy_key, strategy.describe(), str(start.date()), cash, sizing_method, luck_runs,
           tuple(tickers), demo, rebalance_days, cost_bps, whole_shares, monthly, never_sell)
    if monthly or never_sell:
        st.caption("The monkeys get the same "
                   + ("monthly deposits" if monthly else "") + (" and " if monthly and never_sell else "")
                   + ("never-sell rule" if never_sell else "") + ", so only the picking differs.")
    if st.button(f"Run the luck test ({luck_runs} random portfolios)", type="primary"):
        bar = st.progress(0.0, text="Releasing the monkeys...")
        try:
            opens, closes = backtest_prices(strategy.warmup_days)
            st.session_state["luck"] = (key, luck_test(
                opens, closes, cash, strategy, start, runs=luck_runs, rebalance_days=rebalance_days,
                cost_bps=cost_bps, fractional=not whole_shares, sizing_method=sizing_method,
                monthly=monthly, never_sell=never_sell,
                progress=lambda f, m: bar.progress(f, text=m)))
        except Exception as e:
            fail(e)
        bar.empty()

    saved = st.session_state.get("luck")
    if not saved or saved[0] != key:
        st.caption("Settings changed or not run yet. Click the button above.")
        return
    res = saved[1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Your strategy ended at", money(res.strategy_end))
    c2.metric("Typical monkey ended at", money(float(res.monkey_ends.median())))
    c3.metric("Monkeys your strategy beat", f"{res.beat_pct:.0f}%")
    st.info(res.verdict())

    # Histogram: how many monkeys ended in each range, with your strategy's range marked.
    # The index is the dollar amount at the middle of each range (a NUMBER, so the chart keeps
    # the bars in order; text labels like "$1,018-1,103" would get sorted alphabetically).
    bins = pd.cut(res.monkey_ends, bins=20)
    counts = bins.value_counts().sort_index()
    middles = pd.Index([round(iv.mid) for iv in counts.index], name="Ending value ($)")
    yours = [res.strategy_end in iv for iv in counts.index]
    hist = pd.DataFrame({"Monkeys": [0 if y else c for c, y in zip(counts, yours)],
                         "Monkeys in your strategy's range": [c if y else 0 for c, y in zip(counts, yours)]},
                        index=middles)
    st.bar_chart(hist, x_label="Ending value ($), middle of each range", y_label="Number of monkeys", stack=True)
    if not any(yours):
        st.caption(f"Your strategy ({money(res.strategy_end)}) finished outside every monkey's range.")
    with st.expander("Your strategy vs. the typical monkey over time"):
        st.line_chart(pd.concat([res.strategy_curve.rename("Your strategy"), res.monkey_median_curve], axis=1),
                      y_label="Account value ($)")


def tab_paper():
    st.subheader("Paper trades")
    st.markdown("##### One-off paper purchases")
    book = ledger.load_ledger(demo)
    if book.empty:
        st.info("None yet. Go to **Picks** and click **Save as a paper purchase**.")
    else:
        try:
            _, closes_l = get_prices(tuple(sorted(set(book["ticker"])) + [BENCHMARK]),
                                     str((book["date"].min() - pd.Timedelta(days=10)).date()), demo)
            positions, batches = ledger.evaluate(book, closes_l)
        except Exception as e:
            fail(e)
        total_cost, total_now = batches["cost"].sum(), batches["value_now"].sum()
        spy_now = batches[f"{BENCHMARK} same money"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Pretend money put in", money(total_cost))
        c2.metric("Worth now", money(total_now), pct(total_now / total_cost - 1))
        c3.metric("Same money in the S&P 500", money(spy_now), pct(spy_now / total_cost - 1))
        st.caption(f"Valued at the close on {closes_l.index[-1].date()}.")
        if advanced:
            st.dataframe(batches, hide_index=True, column_config={
                "cost": MONEY, "value_now": MONEY, "gain_%": PCT,
                f"{BENCHMARK} same money": MONEY, f"{BENCHMARK} gain_%": PCT})
            st.dataframe(positions.drop(columns=["batch"]), hide_index=True, column_config={
                "price": MONEY, "price_now": MONEY, "cost": MONEY, "value_now": MONEY,
                "gain_$": MONEY, "gain_%": PCT})
        else:
            for _, b in batches.iterrows():
                st.write(f"**{b['prices from']}**, {b['strategy']}: put {money(b['cost'])} into "
                         f"{b['stocks']} → now **{money(b['value_now'])}** ({b['gain_%']:+.1f}%). "
                         f"The S&P 500 would be {money(b[f'{BENCHMARK} same money'])} "
                         f"({b[f'{BENCHMARK} gain_%']:+.1f}%).")
        with st.expander("Start over"):
            sure = st.checkbox("Yes, delete all my one-off paper purchases" + (" (practice data)" if demo else ""))
            if st.button("Delete paper purchases", disabled=not sure):
                ledger.clear_ledger(demo)
                st.rerun()

    st.divider()
    st.markdown("##### Daily paper accounts (automatic track record)")
    daily = user["daily"]
    st.write(f"Each strategy in my_settings.toml → [daily] ({', '.join(daily['strategies'])}) gets its own "
             f"pretend account starting with {money(float(daily['budget']))}. Every weekday evening it "
             "follows its strategy for one more day. Over weeks, this builds an honest track record: no "
             "hindsight, no tuning to the past.")
    if st.button("▶ Run today's update now", help="Same as running  python daily_run.py"):
        import daily_run
        with st.spinner("Updating paper accounts..."):
            for line in daily_run.run(demo):
                st.write("• " + line)
    any_account = False
    for key in daily["strategies"]:
        hist = paper_account.history_frame(key, demo)
        if hist is None:
            continue
        any_account = True
        last = hist.iloc[-1]
        name = STRATEGIES[key].beginner_name if key in STRATEGIES else key
        st.markdown(f"**{name}**: {money(last['value'])} "
                    f"({pct(last['value'] / float(daily['budget']) - 1)} since {hist.index[0].date()}, "
                    f"{len(hist)} trading day{'s' if len(hist) != 1 else ''}). Holding: {last['holdings']}")
        if len(hist) > 1:
            st.line_chart(hist[["value", "list_value", "spy_value"]].rename(columns={
                "value": name, "list_value": "Your list, evenly", "spy_value": "S&P 500"}),
                y_label="Account value ($)", height=220)
    if not any_account:
        st.caption("No daily accounts yet. Click the button above to start them today.")
    with st.expander("Make it run automatically every weekday"):
        st.markdown(
            "In Terminal, in the market-lab folder:\n"
            "```bash\n./schedule_daily.sh install\n```\n"
            "It runs at 5:30 PM on weekdays (if the Mac is asleep then, it runs when it wakes). "
            "`./schedule_daily.sh status` shows whether it's on, `./schedule_daily.sh uninstall` turns it off. "
            "Results are in `logs/daily.log`.")
    with st.expander("Reset a daily account"):
        k = st.selectbox("Which one", daily["strategies"])
        sure = st.checkbox("Yes, delete its history")
        if st.button("Reset account", disabled=not sure):
            paper_account.reset(k, demo)
            st.rerun()


def tab_how_many():
    st.subheader(f"Portfolio size: how many stocks should {strategy.beginner_name} hold?")
    if "top_n" not in strategy.values:
        st.info(f"“{strategy.beginner_name}” holds your whole list, so there's no number of stocks to choose. "
                "Try different **Tilt strength** values in the Compare tab instead.")
        return
    st.write(
        "Holding few stocks puts all your eggs in a few baskets: big wins *and* big losses depend on "
        "just a few companies. Holding many spreads the risk, but dilutes the strategy's best ideas. "
        "This test tries different numbers, each from **4 different start dates** (3 months apart), "
        "so one lucky start can't decide the answer."
    )
    counts = [n for n in (1, 2, 3, 5, 8, 10, 15, 20, 30) if n <= max(3, len(tickers))]
    if len(tickers) <= 20:
        st.caption(f"Your list has {len(tickers)} stocks after filters, so holding most of them is close "
                   "to simply holding your whole list. The S&P 500 option gives this test more room.")
    key = ("sweep", strategy_key, strategy.describe(), str(start.date()), cash, sizing_method, tuple(tickers),
           demo, rebalance_days, cost_bps, whole_shares, tax_settings.describe())
    if st.button("▶ Compare holding 1 to " + str(counts[-1]) + " stocks", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            sweep_start = start - pd.DateOffset(months=9)   # 4 starts, 3 months apart, ending at your start date
            opens, closes = get_prices(tuple(tickers + [BENCHMARK]),
                                       str(history_start(sweep_start, strategy.warmup_days).date()), demo)
            st.session_state["sweep"] = (key, holdings_sweep(
                opens, closes, cash, strategy, sweep_start, counts=counts, rebalance_days=rebalance_days,
                cost_bps=cost_bps, fractional=not whole_shares, sizing_method=sizing_method,
                tax=tax_settings, progress=lambda f, m: bar.progress(f, text=m)))
        except Exception as e:
            fail(e)
        bar.empty()
    saved = st.session_state.get("sweep")
    if not saved or saved[0] != key:
        st.caption("Settings changed or not run yet. Click the button above (takes a little while).")
        return
    table = saved[1]
    st.info(sweep_verdict(table))
    chart = table.set_index("holdings")[["per_year_median", "after_tax_per_year_median", "worst_drop"]] * 100
    chart.columns = ["Per year (median)", "Per year after tax", "Worst drop"]
    st.line_chart(chart, y_label="%", x_label="Stocks held")
    st.dataframe(table.assign(**{c: table[c] * 100 for c in ("per_year_median", "after_tax_per_year_median",
                                                              "worst_drop", "timing_luck")}),
                 hide_index=True, column_config={
                     "per_year_median": st.column_config.NumberColumn("per year (median) %", format="%.1f"),
                     "after_tax_per_year_median": st.column_config.NumberColumn("after tax %", format="%.1f"),
                     "sharpe_median": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                     "worst_drop": st.column_config.NumberColumn("worst drop %", format="%.0f"),
                     "timing_luck": st.column_config.NumberColumn("timing luck (pts)", format="%.1f"),
                 })
    st.caption("“Timing luck” = how far apart the best and worst start dates ended up, in yearly % points. "
               "Big numbers mean the result depends a lot on when you happened to start. To use a different "
               "number: Advanced mode → Strategy settings → Stocks to hold, then Save as my defaults.")


def monthly_section(acct):
    """Step 3 for the monthly, never-sell account."""
    plan_strategy = real_account.account_strategy(acct, strategy)
    if not acct.monthly_amount and not acct.cash:
        st.info("Set how much you'll add each month in step 2, then save.")
        return
    if plan_strategy.values != strategy.values:
        st.caption(f"Using this account's saved settings: {plan_strategy.describe()} "
                   "(the sidebar shows different ones).")
    if universe_kind != "sp500":
        st.caption("Your luck tests used the S&P 500 list. Pick **S&P 500** under *Stocks to choose from* "
                   "so the real account buys from the same list.")
    held = sorted(acct.shares())
    try:
        _, closes = get_prices(tuple(sorted(set(tickers) | set(held))),
                               str(history_start(TODAY, plan_strategy.warmup_days).date()), demo)
    except Exception as e:
        fail(e)
    prices = closes.iloc[-1]
    managed = [t for t in tickers if t in closes.columns]
    status = real_account.monthly_status(acct, closes.index)
    invested = sum(q * float(prices.get(t)) for t, q in acct.shares().items() if pd.notna(prices.get(t)))
    paid = sum(float(l["shares"]) * float(l["cost_per_share"]) for l in acct.lots)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks are worth", money(invested))
    c2.metric("Paid for them", money(paid), help="What your lots cost. The gap is your unrealized gain "
                                                 "or loss, untaxed until you sell.")
    c3.metric("Cash", money(acct.cash))
    c4.metric("Buy day?", "Yes" if status["buy_day"] else "Done this month",
              help=status["why"] + ("" if status["buy_day"] else f" Next: about {status['next'].date()}."))
    st.caption(f"Prices from the close on {closes.index[-1].date()}. {status['why']}"
               + ("" if status["buy_day"] else f" Next purchase: about {status['next'].date()}."))

    lots = acct.lots_frame()
    if len(lots):
        by_stock = lots.assign(paid=lots["shares"] * lots["cost_per_share"]).groupby("ticker").agg(
            shares=("shares", "sum"), paid=("paid", "sum"))
        by_stock["worth_now"] = by_stock["shares"] * by_stock.index.map(prices)
        by_stock["gain"] = by_stock["worth_now"] - by_stock["paid"]
        by_stock["share_of_stocks_%"] = 100 * by_stock["worth_now"] / by_stock["worth_now"].sum()
        with st.expander("What you own, by stock"):
            st.dataframe(by_stock.sort_values("worth_now", ascending=False), column_config={
                "shares": st.column_config.NumberColumn(format="%.4f"), "paid": MONEY, "worth_now": MONEY,
                "gain": MONEY, "share_of_stocks_%": st.column_config.NumberColumn(format="%.1f%%")})
            top = by_stock["share_of_stocks_%"].max()
            if top > 25:
                st.caption(f"Your biggest stock is {top:.0f}% of what you own. Never-sell lets winners grow "
                           "big; that's how it won in the tests, and also why it swings harder.")

    show = status["buy_day"] or st.checkbox("Show what this month's buys would be anyway")
    if not show:
        st.success(f"Nothing to do. Next purchase: about {status['next'].date()}.")
        return
    deposit = st.number_input("Money you're adding this time ($)", min_value=0.0, value=float(acct.monthly_amount),
                              step=25.0, help="Your account's cash is spent too. If this month's money is "
                                              "already counted in Cash (step 1), set this to 0.")
    try:
        vol = sizing.volatility(closes[managed]) if sizing_method != "equal" else None
        plan = real_account.plan_monthly(acct, plan_strategy, closes[managed], deposit, sizing_method, vol,
                                          cost_bps)
    except Exception as e:
        fail(e)
    if plan.orders.empty:
        if not plan.target_weights:
            st.warning("The strategy says hold cash right now (e.g. the market-trend filter is on and the "
                       "market is falling). Keep the money as cash; next month's buys will use it.")
        else:
            st.info("Not enough money to place any buy of $1 or more.")
        return
    st.markdown("#### This month's buys")
    st.write(f"Spend **{money(plan.orders['dollars'].sum())}** across **{len(plan.orders)}** stocks. "
             "No sells, ever.")
    st.dataframe(plan.orders[["ticker", "dollars", "shares", "est_price", "note"]], hide_index=True,
                 column_config={"dollars": st.column_config.NumberColumn("Buy this many dollars", format="$%.2f"),
                                "shares": st.column_config.NumberColumn("About this many shares", format="%.4f"),
                                "est_price": st.column_config.NumberColumn("Price (last close)", format="$%.2f")})
    st.caption("At your broker, place each one as a **buy in dollars** (not shares), market order, during "
               "market hours. Prices move, so the shares you get will differ a little; fix them in step 1 "
               "afterwards using the confirmations.")
    st.divider()
    done = st.checkbox("I placed these buys at my broker")
    if st.button("Record this month's buys", disabled=not done):
        real_account.record_monthly(acct, plan.orders, closes.index[-1], deposit)
        real_account.save(acct)
        st.rerun()
    st.caption("Get a Mac notification on the first trading day of each month: turn on the daily run "
               "(see Paper trades) and keep trade_day = true under [notifications] in my_settings.toml.")


def tab_real_account():
    st.subheader("Account: what to buy, and when")
    st.caption("The app doesn't connect to your broker: you enter what you own, it tells you what to do, and "
               "you place the orders yourself. Everything stays on your Mac (real_account.json). "
               "Estimates only, not tax or investment advice.")
    acct = real_account.load()
    if acct.strategy_key != strategy_key:
        st.warning(f"Your account follows **{strategy_label(acct.strategy_key, advanced) if acct.strategy_key in STRATEGIES else acct.strategy_key}**, "
                   f"but **{strategy.beginner_name}** is selected in the sidebar.")
        if st.button(f"Switch my account to {strategy.beginner_name}"):
            acct.strategy_key = strategy_key
            real_account.save(acct)
            st.rerun()
        return

    # ---- 1. holdings
    with st.expander("1. What you own", expanded=not acct.lots and not acct.cash):
        st.write("Add one row per purchase (a *lot*): ticker, shares, price you paid per share, and the date. "
                 "Dates matter for taxes. Your broker's website lists these under cost basis or lots.")
        edited = st.data_editor(acct.lots_frame(), num_rows="dynamic", key="lots_editor", column_config={
            "ticker": st.column_config.TextColumn("Ticker"),
            "shares": st.column_config.NumberColumn("Shares", format="%.4f", min_value=0.0),
            "cost_per_share": st.column_config.NumberColumn("Price paid per share", format="$%.2f", min_value=0.0),
            "bought": st.column_config.DateColumn("Date bought")})
        cash_in = st.number_input("Cash in the account ($)", min_value=0.0, value=float(acct.cash), step=50.0)
        if st.button("Save holdings"):
            acct.set_lots(edited)
            acct.cash = cash_in
            real_account.save(acct)
            st.success("Saved.")
        up = st.file_uploader("Or import a CSV with columns: ticker, shares, cost_per_share, bought", type="csv")
        st.download_button("Download a template CSV", "ticker,shares,cost_per_share,bought\nKO,2.5,61.20,2026-03-02\n",
                           "holdings_template.csv")
        if up is not None:
            try:
                imported = real_account.lots_from_csv(up)
                st.dataframe(imported, hide_index=True)
                if st.button("Use these holdings (replaces the table above)"):
                    acct.set_lots(imported)
                    real_account.save(acct)
                    st.rerun()
            except Exception as e:
                st.error(str(e))

    # ---- 2. how to trade
    with st.expander("2. How you want to trade", expanded=acct.mode == "monthly" and not acct.monthly_amount):
        mode = st.radio("How this account works", ["monthly", "rebalance"],
                        index=0 if acct.mode == "monthly" else 1, format_func={
                            "monthly": "Monthly: add money, buy this month's top picks, never sell",
                            "rebalance": "Rebalance: buy AND sell on a schedule to match the strategy"}.get,
                        help="Monthly is the never-sell setup that held up in the luck test. It never sells, "
                             "so it never triggers tax until you decide to sell.")
        monthly_amount = acct.monthly_amount
        if mode == "monthly":
            monthly_amount = st.number_input("Money you'll add each month ($)", min_value=0.0,
                                             value=float(acct.monthly_amount or 100.0), step=25.0)
            st.caption(f"Saving locks in today's sidebar settings for this account: **{strategy.beginner_name}**, "
                       f"{strategy.describe()}. Change the sidebar and save again to change them.")
        else:
            method = st.radio("When selling part of a position, sell...", ["fifo", "hifo"],
                              index=0 if acct.lot_method == "fifo" else 1, format_func={
                                  "fifo": "The oldest shares first (the usual default)",
                                  "hifo": "The shares that cost the most first (usually less tax; ask your "
                                          "broker to use 'highest cost' or 'specific lot' selling)"}.get)
            tax_aware = st.checkbox("Tax-aware: hold winners that turn long-term soon", value=acct.tax_aware,
                                    disabled=not tax_settings.taxed)
            wait_days = st.slider("...if they turn long-term within (days)", 5, 90, int(acct.wait_days),
                                  disabled=not (tax_aware and tax_settings.taxed))
            sched = st.slider("Trade every N trading days (0 = the strategy's default)", 0, 63,
                              int(acct.rebalance_days),
                              help=f"{strategy.beginner_name}'s default is {strategy.default_rebalance_days}. "
                                   "Trading less often means fewer short-term gains.")
        whole = st.checkbox("My broker only allows whole shares", value=acct.whole_shares,
                            help="Leave this off at Fidelity or Schwab: both sell slices of a share for $1+.")
        last = st.date_input("Date of your last strategy purchase (blank = never)",
                             value=pd.Timestamp(acct.last_trade).date() if acct.last_trade else None)
        if st.button("Save trading choices"):
            acct.mode, acct.whole_shares = mode, whole
            acct.last_trade = str(last) if last else ""
            if mode == "monthly":
                acct.monthly_amount = float(monthly_amount)
                acct.strategy_values = dict(strategy.values)
            else:
                acct.lot_method, acct.tax_aware, acct.wait_days = method, tax_aware, wait_days
                acct.rebalance_days = sched
            real_account.save(acct)
            st.success("Saved.")

    if acct.mode == "monthly":
        monthly_section(acct)
        return
    if not acct.lots and not acct.cash:
        st.info("Start by entering what you own (or just your cash) in step 1.")
        return

    # ---- 3. today
    held = sorted(acct.shares())
    try:
        _, closes = get_prices(tuple(sorted(set(tickers) | set(held))),
                               str(history_start(TODAY, strategy.warmup_days).date()), demo)
    except Exception as e:
        fail(e)
    prices = closes.iloc[-1]
    managed = [t for t in tickers if t in closes.columns]
    outside = [t for t in held if t not in managed]
    days = real_account.schedule_days(acct, strategy)
    status = real_account.trade_day_status(acct, closes.index, days)
    value = acct.cash + sum(q * float(prices.get(t)) for t, q in acct.shares().items() if pd.notna(prices.get(t)))

    c1, c2, c3 = st.columns(3)
    c1.metric("Account value", money(value))
    c2.metric("Cash", money(acct.cash))
    c3.metric("Trade day?", "Yes, today" if status["trade_day"] else "No",
              help=status["why"] + ("" if status["trade_day"] else f" Next: about {status['next'].date()}."))
    st.caption(f"Prices from the close on {closes.index[-1].date()}. {status['why']}"
               + ("" if status["trade_day"] else f" Next trade day: about {status['next'].date()}."))
    if outside:
        st.caption(f"Left alone (not in the strategy's stock list or filtered out): {', '.join(outside)}.")

    lots = acct.lots_frame()
    if len(lots):
        lots["price_now"] = lots["ticker"].map(prices)
        lots["gain"] = (lots["price_now"] - lots["cost_per_share"]) * lots["shares"]
        held_days = (closes.index[-1] - lots["bought"]).dt.days
        lots["term"] = ["long" if d > 365 else "short" for d in held_days]
        lots["days_to_long_term"] = [max(0, 366 - d) for d in held_days]
        with st.expander("Your lots right now"):
            st.dataframe(lots, hide_index=True, column_config={
                "cost_per_share": MONEY, "price_now": MONEY, "gain": MONEY,
                "bought": st.column_config.DateColumn("bought")})

    show = status["trade_day"] or st.checkbox("Show what the strategy would do anyway (even though it's not a trade day)")
    if not show:
        st.success(f"Nothing to do today. Next trade day: about {status['next'].date()}.")
        return
    try:
        vol = sizing.volatility(closes[managed]) if sizing_method != "equal" else None
        plan = real_account.plan_trades(acct, strategy, closes[managed], tax_settings, sizing_method, vol, cost_bps)
    except Exception as e:
        fail(e)

    if plan.orders.empty and plan.held_back.empty:
        st.success("Your account already matches the strategy. No orders needed.")
    if not plan.orders.empty:
        st.markdown("#### Orders to place")
        st.dataframe(plan.orders, hide_index=True, column_config={
            "shares": st.column_config.NumberColumn(format="%.4f"), "est_price": MONEY, "dollars": MONEY,
            "est_tax": MONEY})
        sells = plan.orders[plan.orders["action"] == "SELL"]
        if tax_settings.taxed and len(sells):
            st.caption(f"Estimated tax on these sales: {money(sells['est_tax'].sum())} (each sale on its own; "
                       "your yearly total also depends on your other gains and losses). Place sells first, "
                       "then buys with the cash they free up.")
    if not plan.held_back.empty:
        st.markdown("#### Held back to save tax")
        for _, h in plan.held_back.iterrows():
            st.write(f"• **{h['ticker']}**: {h['why']}")
    if not plan.sale_details.empty:
        with st.expander("Tax details for each sale"):
            st.dataframe(plan.sale_details, hide_index=True, column_config={"gain": MONEY, "est_tax": MONEY})

    if not plan.orders.empty:
        st.divider()
        done = st.checkbox("I placed these orders at my broker")
        if st.button("Record these trades", disabled=not done,
                     help="Updates your holdings at the estimated prices. Edit step 1 afterwards if your "
                          "actual prices differed."):
            real_account.record_trades(acct, plan.orders, closes.index[-1])
            real_account.save(acct)
            st.rerun()
    st.caption("Get a Mac notification on trade days: turn on the daily run (see Paper trades) and keep "
               "trade_day = true under [notifications] in my_settings.toml.")


@st.cache_data(ttl=3600, show_spinner="Estimating confidence intervals...")
def cached_significance(r, m, n_trials):
    return significance.report(r, m, n_trials=n_trials)


@st.cache_data(ttl=86400, show_spinner="Reading balance sheets and solving the Merton model...")
def cached_merton(names, closes, r, T, rule, lgd, vol_method, demo_):
    import sec_data
    sec_data.set_demo(demo_)
    return credit.merton_table(list(names), closes, r=r, T=T, rule=rule, lgd=lgd, vol_method=vol_method)


def risk_portfolio(source, r):
    """(holdings, cash, label) for the portfolio the Risk tab looks at."""
    if source == "account":
        acct = real_account.load()
        return acct.shares(), acct.cash, "your account"
    return {t: q for t, q in r.final_holdings.items() if q > 0}, r.final_cash, "the backtest's final portfolio"


def tab_risk():
    st.subheader("Risk report")
    st.caption("How much the portfolio could lose (Value at Risk and Expected Shortfall), how well each "
               "VaR model would have held up, and whether the backtest's result is statistically "
               "meaningful. Learning estimates, not advice.")
    source = st.radio("Portfolio", ["strategy", "account"], horizontal=True, key="risk_source",
                      format_func={"strategy": f"{strategy.beginner_name}: end of backtest",
                                   "account": "My account (Account tab)"}.get)
    try:
        r = sidebar_backtest()
    except Exception as e:
        fail(e)
    holdings, cash_now, label = risk_portfolio(source, r)
    if not holdings:
        st.info("No holdings to analyze yet. Record your purchases in the Account tab first."
                if source == "account" else "The backtest ended fully in cash.")
        return
    try:
        _, long_closes = get_prices(tuple(sorted(holdings)), "2007-06-01", demo)
    except Exception as e:
        fail(e)
    long_closes = long_closes.ffill(limit=5)
    prices = long_closes.iloc[-1]
    weights = risk.portfolio_weights(holdings, prices, cash_now)
    value = sum(q * float(prices[t]) for t, q in holdings.items() if t in prices.index) + cash_now

    # ---- 1. today's portfolio
    st.markdown("#### 1. Loss estimates for today's portfolio")
    c1, c2 = st.columns(2)
    days = c1.select_slider("History used (trading days)", [250, 500, 750, 1000], value=500,
                            help="Historical simulation: today's holdings, replayed over each of these past days.")
    horizon = c2.radio("Horizon", [1, 10], horizontal=True, format_func=lambda h: f"{h} day" + ("s" if h > 1 else ""),
                       help="10 days is the regulatory horizon. Scaled with the square-root-of-time rule.")
    try:
        pnl = risk.historical_simulation(weights, long_closes, days)
        table = risk.risk_table(pnl, (0.95, 0.975, 0.99), value, horizon)
    except ValueError as e:
        fail(e)
    hist = table[table["method"] == "Historical"].set_index("level")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Portfolio value", money(value))
    m2.metric(f"VaR 99%, {horizon}d", money(hist.loc["99.0%", "VaR_$"]),
              help="Historical method: a loss exceeded on about 1 day in 100.")
    m3.metric(f"ES 97.5%, {horizon}d", money(hist.loc["97.5%", "ES_$"]),
              help="Average loss on the worst 2.5% of days. Basel's FRTB rules use this measure.")
    m4.metric("Worst day in sample", f"{pnl.min() * 100:.2f}%", help=str(pnl.idxmin().date()))
    if pnl.attrs.get("left_out"):
        st.caption(f"Left out (not enough history): {', '.join(pnl.attrs['left_out'])}. "
                   f"Coverage: {pnl.attrs['coverage'] * 100:.0f}% of the stock value.")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(table, hide_index=True, column_config={
            "VaR_%": st.column_config.NumberColumn("VaR %", format="%.2f"),
            "ES_%": st.column_config.NumberColumn("ES %", format="%.2f"), "VaR_$": MONEY, "ES_$": MONEY})
        shape = risk.describe_returns(pnl)
        st.caption(f"Daily returns over the window: skewness {shape['skewness']:+.2f}, excess kurtosis "
                   f"{shape['excess_kurtosis']:.1f} (0 for a bell curve), Jarque-Bera p = "
                   f"{shape['jarque_bera_p']:.3g}. " + ("Fat tails: the normal method will understate "
                                                       "extreme losses." if shape['jarque_bera_p'] < 0.05 else
                                                       "No strong evidence against a bell curve."))
    with right:
        import altair as alt
        var99 = -float(hist.loc["99.0%", "VaR_%"]) / math.sqrt(horizon)    # the 1-day historical VaR, as a return
        days_df = pd.DataFrame({"ret": pnl.to_numpy() * 100})
        bars = alt.Chart(days_df).mark_bar(color="#1F3A5F").encode(
            x=alt.X("ret:Q", bin=alt.Bin(maxbins=40), title="Daily return (%)"),
            y=alt.Y("count():Q", title="Days"))
        rule = alt.Chart(pd.DataFrame({"x": [var99]})).mark_rule(color="#B42318", strokeDash=[4, 3]).encode(
            x="x:Q", tooltip=[alt.Tooltip("x:Q", title="1-day VaR 99% (%)", format=".2f")])
        st.altair_chart((bars + rule).properties(height=260))
        st.caption("Red dashed line: 1-day historical VaR at 99%. About 1% of days fall to its left.")

    with st.expander("Formulas"):
        st.latex(r"\text{VaR}_\alpha = -q_{1-\alpha}(R) \qquad \text{ES}_\alpha = -E[R \mid R \le q_{1-\alpha}]")
        st.latex(r"\text{Normal: } \text{VaR}_\alpha = -(\mu + z_{1-\alpha}\sigma),\quad "
                 r"\text{ES}_\alpha = -\left(\mu - \sigma\frac{\varphi(z_{1-\alpha})}{1-\alpha}\right)")
        st.latex(r"\text{Cornish-Fisher: } z_{cf} = z + \tfrac{(z^2-1)S}{6} + \tfrac{(z^3-3z)K}{24} "
                 r"- \tfrac{(2z^3-5z)S^2}{36}")
        st.latex(r"h\text{-day} \approx \sqrt{h} \times 1\text{-day}")

    st.markdown("##### Where the risk comes from")
    contrib = risk.var_contributions(weights, long_closes, 0.99, days)
    if not contrib.empty:
        a, b = st.columns([3, 2])
        a.dataframe(contrib, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in contrib.columns})
        b.bar_chart(contrib[["weight_%", "share_of_risk_%"]].head(12), horizontal=True, height=300,
                    stack=False)
        st.caption(f"Normal-model VaR 99%: {contrib.attrs['portfolio_var_%']:.2f}% of the stock value. "
                   f"Holding these together instead of separately cuts it by "
                   f"{contrib.attrs['diversification_benefit_%']:.2f} points (diversification). Each "
                   "holding's contribution is its weight × its covariance with the portfolio ÷ the "
                   "portfolio's volatility (Euler allocation), so the contributions add up exactly.")

    st.markdown("##### Stress test: real crashes replayed on today's portfolio")
    st.dataframe(risk.stress_test(weights, long_closes), hide_index=True, column_config={
        "portfolio_%": st.column_config.NumberColumn("portfolio %", format="%+.1f"),
        "coverage_%": st.column_config.NumberColumn("coverage %", format="%.0f")})

    # ---- 2. model validation
    st.markdown("#### 2. Would these VaR models have worked? (backtesting)")
    st.caption("Every day, forecast VaR from the days before it only, then count the days the actual loss "
               "was worse (exceptions). A good 99% model has about 1 exception per 100 days, spread out. "
               + ("These are the strategy's actual daily returns over the backtest."
                  if source == "strategy" else
                  "These are today's holdings replayed over the full history (hypothetical P&L)."))
    c1, c2, c3 = st.columns(3)
    level = c1.selectbox("Confidence level", [0.99, 0.975, 0.95], format_func=lambda x: f"{x:.1%}")
    window = c2.selectbox("Estimation window (days)", [250, 500], help="250 = one year, the Basel minimum.")
    method = c3.selectbox("Model to chart", list(risk.METHODS), format_func=risk.METHOD_NAMES.get)
    series = (risk.daily_returns(r.equity, r.deposits) if source == "strategy"
              else risk.historical_simulation(weights, long_closes, None))
    try:
        summary = risk.compare_backtests(series, level, window)
        bt = risk.backtest_var(series, level, window, method)
    except ValueError as e:
        st.info(str(e))
        summary = None
    if summary is not None:
        st.dataframe(summary, hide_index=True, column_config={
            "expected": st.column_config.NumberColumn(format="%.1f"),
            "kupiec_p": st.column_config.NumberColumn("Kupiec p", format="%.3f"),
            "independence_p": st.column_config.NumberColumn("independence p", format="%.3f"),
            "cond_coverage_p": st.column_config.NumberColumn("cond. coverage p", format="%.3f")})
        tl = bt["traffic_light"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Exceptions", f"{bt['kupiec']['exceptions']} of {bt['kupiec']['days']} days",
                  f"expected {bt['kupiec']['expected']:.1f}", delta_color="off")
        k2.metric("Kupiec test", "reject" if bt["kupiec"]["reject_at_5%"] else "pass",
                  f"p = {bt['kupiec']['p_value']:.3f}", delta_color="off",
                  help="Is the exception rate consistent with the confidence level? p < 0.05 = no.")
        k3.metric("Basel traffic light (last 250 days)", tl["zone"].upper(),
                  f"{tl['exceptions']} exceptions" + (f", multiplier {tl['capital_multiplier']:.2f}"
                                                     if "capital_multiplier" in tl else ""), delta_color="off")
        chart = pd.DataFrame({"Daily return %": bt["table"]["return"] * 100,
                              f"-VaR {level:.1%} %": -bt["table"]["var"] * 100})
        st.line_chart(chart, height=280, y_label="%")
        st.caption("p-values: Kupiec tests the number of exceptions, Christoffersen's independence test "
                   "whether they bunch together, conditional coverage both at once. Basel zones for 250 days "
                   "at 99%: green 0-4, yellow 5-9, red 10+.")

    # ---- 3. significance
    if source != "strategy":
        return
    st.markdown("#### 3. Is the backtest result real, or luck?")
    strat_r = risk.daily_returns(r.equity, r.deposits)
    spy_r = risk.daily_returns(r.benchmark, r.deposits)
    trials = len(settings_grid(strategy))
    try:
        rep = cached_significance(strat_r, spy_r, trials)
    except ValueError as e:
        fail(e)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Sharpe ratio", f"{rep['sharpe']:.2f}", f"95% CI {rep['sharpe_low']:.2f} to {rep['sharpe_high']:.2f}",
              delta_color="off")
    s2.metric("P(true Sharpe > 0)", f"{rep['psr_vs_0'] * 100:.0f}%", help="Probabilistic Sharpe Ratio.")
    s3.metric("P(true Sharpe > S&P 500's)", f"{rep['psr_vs_market'] * 100:.0f}%",
              f"S&P 500 Sharpe {rep['market_sharpe']:.2f}", delta_color="off")
    if "deflated" in rep:
        d = rep["deflated"]
        s4.metric(f"Deflated, {trials} settings tried", f"{d['deflated_sharpe'] * 100:.0f}%",
                  f"luck hurdle Sharpe {d['luck_hurdle']:.2f}", delta_color="off",
                  help="Probability the true Sharpe beats the best you'd expect from this many "
                       "skill-less settings (Bailey & López de Prado).")
    else:
        s4.metric("Track record needed", f"{rep['min_track_record_days'] / 252:.1f} years"
                  if rep['min_track_record_days'] < 1e6 else "never")
    e1, e2 = st.columns(2)
    e1.metric("Annual return, 95% bootstrap interval",
              f"{rep['annual_return'] * 100:+.1f}%",
              f"95% CI {rep['annual_return_low'] * 100:+.1f}% to {rep['annual_return_high'] * 100:+.1f}%", delta_color="off")
    e2.metric("Average yearly edge over the S&P 500",
              f"{rep['excess_vs_market'] * 100:+.1f} pts",
              f"95% CI {rep['excess_low'] * 100:+.1f} to {rep['excess_high'] * 100:+.1f}", delta_color="off")
    c = rep["capm"]
    st.dataframe(pd.DataFrame({
        "estimate": [c["alpha_annual"] * 100, c["beta"], c["r2"], c["tracking_error"] * 100, c["information_ratio"]],
        "std. error": [c["alpha_se_annual"] * 100, c["beta_se"], None, None, None],
        "t-stat": [c["alpha_t"], c["beta_t_vs_1"], None, None, None],
        "p-value": [c["alpha_p"], None, None, None, None]},
        index=["alpha (% per year)", "beta (t-stat vs 1)", "R²", "tracking error (% per year)", "information ratio"]),
        column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("estimate", "std. error", "t-stat", "p-value")})
    verdict = ("The edge over the S&P 500 is statistically significant at 95%." if rep["excess_low"] > 0 else
               "The 95% interval for the edge over the S&P 500 includes zero: the data can't rule out luck.")
    st.caption(f"{verdict} CAPM regression of daily returns on the S&P 500 with Newey-West standard errors "
               f"(5 lags); intervals from a 21-day block bootstrap (2,000 resamples). Min. track record for "
               f"P(Sharpe > 0) of 95%: {rep['min_track_record_days'] / 252:.1f} years.")


def tab_credit():
    st.subheader("Credit risk: Merton model")
    st.write("A company's stock behaves like a call option on its assets, with the debt as the strike price: "
             "if the assets fall below the debt, shareholders get nothing. Solving that relationship for "
             "the hidden asset value and volatility gives each company's **distance to default** and a "
             "**default probability**, from its stock price, its volatility and its balance sheet.")
    if not demo and "@" not in user["sec"].get("contact", ""):
        st.info("This needs balance sheets from the SEC, which asks for a contact. Add one under [sec] in "
                "my_settings.toml (or pick a strategy that uses SEC data and fill in the box that appears).")
        return
    held = sorted(real_account.load().shares())
    c1, c2, c3, c4, c5 = st.columns(5)
    scope = c1.radio("Companies", ["list", "held"], format_func={
        "list": f"Stock list ({len(tickers)})", "held": f"My holdings ({len(held)})"}.get)
    rate = c2.number_input("Risk-free rate (%)", 0.0, 10.0, 4.0, 0.25,
                           help="Roughly the 1-year US Treasury yield. Check the current rate.") / 100
    T = c3.selectbox("Horizon (years)", [1, 2, 5])
    rule = c4.radio("Debt counted", ["kmv", "total"], format_func={
        "kmv": "Short-term + ½ long-term", "total": "All liabilities"}.get,
                    help="KMV's 'default point': long-term debt isn't due within the horizon.")
    lgd = c5.slider("Loss given default (%)", 10, 90, 45, help="Basel's standard for senior unsecured loans: 45%.") / 100
    vol_method = st.radio("Equity volatility from", list(credit.VOL_METHODS), horizontal=True,
                          format_func=lambda k: credit.VOL_METHODS[k][0],
                          help=" ".join(f"{v[0]}: {v[1]}" for v in credit.VOL_METHODS.values()))
    names = held if scope == "held" else tickers
    if not names:
        st.info("No holdings recorded yet.")
        return
    if not (st.button("Estimate default probabilities", type="primary") or st.session_state.get("credit_ran")):
        st.caption("The first run downloads recent balance sheets from the SEC (a minute or two), then reuses them.")
        return
    st.session_state["credit_ran"] = True
    try:
        _, closes = get_prices(tuple(names), str((TODAY - pd.DateOffset(years=4)).date()), demo)
        table = cached_merton(tuple(names), closes, rate, T, rule, lgd, vol_method, demo)
    except Exception as e:
        fail(e)
    ok = table.dropna(subset=["pd_%"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Companies estimated", f"{len(ok)} of {len(table)}")
    m2.metric("Median distance to default", f"{ok['distance_to_default'].median():.1f} σ" if len(ok) else "n/a")
    m3.metric(f"PD above 1% ({T}y)", f"{int((ok['pd_%'] > 1).sum())}")
    m4.metric("Expected loss, $1,000 to each", money(ok["expected_loss_$"].sum()) if len(ok) else "n/a",
              help=f"Sum of PD × LGD × $1,000 across the {len(ok)} companies (EL = PD × LGD × EAD).")
    st.dataframe(table, hide_index=True, column_config={
        "price": MONEY, "market_cap_$bn": st.column_config.NumberColumn("market cap $bn", format="%.1f"),
        "debt_point_$bn": st.column_config.NumberColumn("debt point $bn", format="%.1f"),
        "equity_vol_%": st.column_config.NumberColumn("equity vol %", format="%.1f"),
        "asset_vol_%": st.column_config.NumberColumn("asset vol %", format="%.1f"),
        "leverage_%": st.column_config.NumberColumn("leverage %", format="%.1f"),
        "distance_to_default": st.column_config.NumberColumn("distance to default", format="%.2f"),
        "pd_%": st.column_config.NumberColumn("PD %", format="%.4f"),
        "spread_bp": st.column_config.NumberColumn("spread bp", format="%.1f"),
        "expected_loss_$": st.column_config.NumberColumn("EL on $1,000", format="$%.2f"),
        "balance_sheet_date": st.column_config.DateColumn("balance sheet")})
    if len(ok):
        import altair as alt
        riskiest = ok.head(20)
        st.markdown("##### The 20 closest to default")
        st.altair_chart(alt.Chart(riskiest).mark_bar(color="#1F3A5F").encode(
            x=alt.X("distance_to_default:Q", title="Distance to default (standard deviations)"),
            y=alt.Y("ticker:N", sort="x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=[alt.Tooltip("ticker:N"), alt.Tooltip("distance_to_default:Q", format=".2f"),
                     alt.Tooltip("pd_%:Q", title="PD %", format=".2f"), alt.Tooltip("sector:N")],
        ).properties(height=24 * len(riskiest) + 30))
    if len(ok):
        st.markdown("##### Sensitivity: one assumption, three answers")
        pick = st.selectbox("Company", list(ok["ticker"]), help="Riskiest first.")
        row = ok.set_index("ticker").loc[pick]
        sens = credit.vol_sensitivity(closes[pick], row["market_cap_$bn"] * 1e9, row["debt_point_$bn"] * 1e9,
                                      rate, T)
        st.dataframe(sens, hide_index=True, column_config={
            "equity_vol_%": st.column_config.NumberColumn("equity vol %", format="%.1f"),
            "asset_vol_%": st.column_config.NumberColumn("asset vol %", format="%.1f"),
            "distance_to_default": st.column_config.NumberColumn("distance to default", format="%.2f"),
            "pd_%": st.column_config.NumberColumn("PD %", format="%.3f")})
        if sens["pd_%"].notna().sum() > 1:
            lo, hi = sens["pd_%"].min(), sens["pd_%"].max()
            st.caption(f"Same market value, same debt, same rate: only the volatility estimate changes, and "
                       f"{pick}'s default probability ranges from {lo:.2f}% to {hi:.2f}%. Volatility enters "
                       "twice: it divides the distance to default, and the −σ²/2 term lowers the assets' "
                       "expected growth.")
    with st.expander("The model, and its limits"):
        st.latex(r"E = V N(d_1) - D e^{-rT} N(d_2), \qquad \sigma_E E = N(d_1)\,\sigma_V V")
        st.latex(r"d_1 = \frac{\ln(V/D) + (r + \sigma_V^2/2)T}{\sigma_V\sqrt{T}}, \quad d_2 = d_1 - \sigma_V\sqrt{T},"
                 r"\quad PD = N(-d_2)")
        st.write("- E = market value of the stock (price × shares), σE = its volatility over the last year, "
                 "D = the debt point, r = risk-free rate. V and σV are solved for.\n"
                 "- N(−d2) is a *risk-neutral* probability: good for ranking companies, not a literal forecast. "
                 "Moody's KMV maps distance to default to real default rates using history instead.\n"
                 "- Banks and insurers count deposits and policy reserves as liabilities, which overstates "
                 "their risk, so Merton-style models usually leave them out.\n"
                 "- Share counts and liabilities come from the latest SEC filing; a stock split since then "
                 "would distort the market value (flagged in the notes).")



def tab_learn():
    st.subheader("Glossary")
    st.write("Tap any term to open it. These ideas matter more than any single strategy.")
    for term, text in GLOSSARY.items():
        with st.expander(term):
            st.write(text)


def tab_walk_forward():
    st.subheader("Walk-forward test: out-of-sample results only")
    st.write(
        "Each round, the app tries every combination of settings on the **past** stretch only, picks the "
        "best, then uses it on the **next** stretch it has never seen. Only those unseen stretches count. "
        "The gap between this and the *hindsight-best* line shows how much a normal backtest flatters you."
    )
    c1, c2 = st.columns(2)
    train_months = c1.slider("Tune on (months)", 6, 60, 24)
    test_months = c2.slider("Then trade for (months)", 1, 24, 6)
    grids = [f"{p.label.lower()}: {', '.join(map(str, p.grid))}" for p in strategy.params if p.grid]
    st.caption("Settings tried each round: " + ("; ".join(grids) or "none (this strategy has no grid)")
               + ". Other settings stay as in the sidebar. Add values to a setting's `grid` in the "
                 "strategy's code to try more.")

    wf_key = (strategy_key, strategy.describe(), str(start.date()), train_months, test_months, cash, demo,
              tuple(tickers), rebalance_days, cost_bps, whole_shares, sizing_method)
    if st.button("▶ Run walk-forward test", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        try:
            load_from = history_start(start - pd.DateOffset(months=train_months), strategy.warmup_days)
            opens_w, closes_w = get_prices(tuple(tickers + [BENCHMARK]), str(load_from.date()), demo)
            st.session_state["wf_key"] = wf_key
            st.session_state["wf"] = walk_forward(
                opens_w, closes_w, cash, strategy, start, train_months=train_months,
                test_months=test_months, rebalance_days=rebalance_days, cost_bps=cost_bps,
                fractional=not whole_shares, sizing_method=sizing_method,
                progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        except Exception as e:
            fail(e)
        bar.empty()

    wf = st.session_state.get("wf") if st.session_state.get("wf_key") == wf_key else None
    if wf is None:
        st.caption("Settings changed or not run yet. Click the button to run (takes a few seconds).")
        return
    curves = pd.concat([wf.out_of_sample, wf.hindsight, wf.benchmark.rename("SPY buy & hold")], axis=1)
    st.line_chart(curves, y_label="Account value ($)")
    st.dataframe(pd.DataFrame({"Walk-forward (honest)": summarize(wf.out_of_sample),
                               "Hindsight-best": summarize(wf.hindsight),
                               "SPY buy & hold": summarize(wf.benchmark)}))
    st.caption(f"Hindsight-best settings: {wf.hindsight_settings} "
               f"(chosen from {wf.candidates_tried} combinations with full knowledge of the period).")
    st.markdown("#### Round by round")
    st.dataframe(wf.windows, hide_index=True)


def tab_alpaca():
    import broker_alpaca as ba

    st.subheader("Alpaca paper trading")
    st.write("Sends the strategy's picks to a free **Alpaca paper account**: fake money, but real "
             "prices and real order fills. This app can only use paper accounts; it can't trade real money.")
    if demo:
        st.warning("Alpaca always uses real prices, even with Practice data on.")

    if not ba.keys_configured():
        st.markdown(
            "**Setup (one time):**\n"
            "1. Make a free account at alpaca.markets and open the **Paper Trading** dashboard.\n"
            "2. Generate API keys there.\n"
            "3. Paste them below. They're saved to a `.env` file in the market-lab folder, on your Mac only."
        )
        with st.form("keys"):
            k = st.text_input("API key ID")
            s = st.text_input("Secret key", type="password")
            if st.form_submit_button("Save keys") and k and s:
                ba.ENV_FILE.write_text(f"ALPACA_API_KEY={k.strip()}\nALPACA_SECRET_KEY={s.strip()}\n")
                st.rerun()
        return

    try:
        client = ba.get_client()
        info = ba.account_summary(client)
        current = ba.positions(client)
    except Exception as e:
        fail(e)
    c1, c2, c3 = st.columns(3)
    c1.metric("Paper cash", money(info["Cash"]))
    c2.metric("Paper total value", money(info["Total value (equity)"]))
    c3.metric("Market", "Open" if info["Market open now"] else "Closed")
    if current:
        st.dataframe(pd.DataFrame(current).T, column_config={"market_value": MONEY, "unrealized_pl": MONEY})

    budget = st.number_input("How much of the paper account should this strategy manage? ($)",
                             min_value=10.0, value=float(cash), step=50.0)
    plan_key = (strategy_key, strategy.describe(), budget, tuple(tickers), sizing_method)
    if st.button("Preview orders"):
        try:
            _, closes_a = get_prices(tuple(tickers), str(history_start(TODAY, strategy.warmup_days).date()), False)
            vol = sizing.volatility(closes_a) if sizing_method != "equal" else None
            targets = strategy.targets(closes_a, strategy.prepare(closes_a), closes_a.index[-1], sizing_method, vol)
            st.session_state["alpaca_plan"] = (targets, ba.plan_orders(targets, budget, current, tickers))
            st.session_state["alpaca_key"] = plan_key
        except Exception as e:
            fail(e)

    if "alpaca_plan" in st.session_state and st.session_state.get("alpaca_key") == plan_key:
        targets, plan = st.session_state["alpaca_plan"]
        st.write("Today's picks: **" + (", ".join(f"{t} ({w * 100:.0f}%)" for t, w in targets.items())
                                         or "none (hold cash)") + "**")
        if not plan:
            st.success("Nothing to change. The paper account already matches.")
        else:
            st.dataframe(pd.DataFrame([o.__dict__ for o in plan]), hide_index=True,
                         column_config={"dollars": MONEY})
            if not info["Market open now"]:
                st.caption("The market is closed, so orders will wait and fill at the next open.")
            ok = st.checkbox("I understand these are paper (fake-money) orders")
            if st.button("Send orders to paper account", type="primary", disabled=not ok):
                for line in ba.submit_orders(client, plan):
                    st.write("• " + line)
                del st.session_state["alpaca_plan"]


# ================================================================ 4. draw the page
section(tabs[0], tab_picks)
section(tabs[1], tab_test_run)
section(tabs[2], tab_compare)
section(tabs[3], tab_luck)
section(tabs[4], tab_how_many)
section(tabs[5], tab_risk)
section(tabs[6], tab_credit)
section(tabs[7], tab_paper)
section(tabs[8], tab_real_account)
section(tabs[9], tab_learn)
if advanced:
    section(tabs[10], tab_walk_forward)
    section(tabs[11], tab_alpaca)

# Messages from SEC downloads during this run (e.g. "paused, using saved data")
for msg in sec_data.warnings():
    st.sidebar.info(msg)
