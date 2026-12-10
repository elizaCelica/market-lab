"""
strategies.py — the "brains". Each strategy answers one question:
"Given prices up to today's close, what should I hold tomorrow, and how much of each?"

The strategies:
  * Ride the winners (momentum): stocks that rose a lot recently tend to keep
    rising for a while. Buy the strongest.
  * Buy the dip (mean reversion): stocks that dropped sharply over a few days
    tend to bounce back part of the way. Buy the biggest short-term drops,
    but only in stocks still in a long-term uptrend.
  * Mix both (combined): half the money follows each of the two above. They often
    do well at different times, so together the ride tends to be smoother.
  * Quality + momentum: profitable, steady, low-debt companies (from SEC filings) that are
    also rising.
  * Earnings drift: stocks that jumped on good earnings news tend to keep drifting up for weeks.
  * My strategy: yours to edit, in my_strategy.py.
  * Random picks (the "monkey"): not offered as a strategy, only used by the luck test.

Both main strategies use the same safety filter: skip anything below its
200-day average (a sign of a longer downtrend).

The golden rule: everything uses .shift() and .rolling(), which only look
backward, so a decision on day T never uses prices after day T.

HOW A STRATEGY IS BUILT (see my_strategy.py for a fully commented example)
  params         the settings (sliders in the app)
  _signals()     whole-history tables: "signal" (shown as %), "score" (higher = better),
                 "trend_avg" (the long-term average)
  _eligible()    the yes/no rule for each stock
  _skip_reason(), _picked_reason(), _runner_up_reason()  the plain-language explanations
Everything else (picking the top N, sizing, explanations, backtesting) is shared.

TWO OPTIONAL FILTERS EVERY STRATEGY GETS (sliders in Advanced mode, or [params] in my_settings.toml):
  regime_filter = 1        hold cash whenever your stock list as a whole is below its
                           long-term average (a market downtrend). Aims to dodge big crashes,
                           at the cost of sometimes missing the rebound.
  avoid_earnings_days = N  skip stocks whose next earnings release is expected within about N
                           trading days. Earnings news makes prices jump unpredictably.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

import congress
import events
import news
import reddit
import sec_data
import sizing
import universe

# A mix of large, heavily traded companies and broad funds. (Exclusion screens
# in screens.py can remove some of these; you can change the list in
# my_settings.toml.) Picking companies that are big *today* builds survivorship
# bias into backtests: we already know these did well. See README.
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "V",
    "UNH", "XOM", "JNJ", "PG", "HD", "COST", "KO", "QQQ", "IWM", "TLT", "GLD",
]
BENCHMARK = "SPY"  # S&P 500 fund: "what if I'd just bought the index?"


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: int
    min: int
    max: int
    help: str
    grid: tuple = ()      # values walk-forward testing tries (empty = keep the current value)
    window: bool = True   # True if it's a number of days of history (decides the warm-up period)


OVERLAY_PARAMS = [
    Param("regime_filter", "Market trend filter (cash in downtrends)", 0, 0, 1,
          "1 = hold cash whenever your stock list as a whole is below its long-term average.", (),
          window=False),
    Param("avoid_earnings_days", "Skip if earnings within (days)", 0, 0, 10,
          "Skip stocks whose next earnings release is expected within this many trading days. 0 = off.", (),
          window=False),
]
STANDARD_TABLES = ("signal", "score", "trend_avg", "eligible", "regime_ok", "earnings_days")


class Strategy:
    key = ""
    name = ""
    beginner_name = ""
    beginner_summary = ""
    advanced_summary = ""
    default_rebalance_days = 5
    params: list[Param] = []
    signal_label = "signal_%"
    signal_format = "{:+.1f}%"   # how the signal column is printed on the command line
    signal_scale = 100           # signal x this = the "signal_%" column (100 turns 0.05 into 5%)
    signal_unit = "%"            # shown after the signal's name in the app ("" for plain counts/scores)
    overlays = True   # gets the market-trend filter and earnings-avoidance settings

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.overlays and cls.params and not any(p.name == "regime_filter" for p in cls.params):
            cls.params = list(cls.params) + OVERLAY_PARAMS

    def __init__(self, **values):
        self.values = {p.name: p.default for p in self.params}
        unknown = set(values) - set(self.values)
        if unknown:
            raise ValueError(f"Unknown setting(s) for {self.name}: {', '.join(sorted(unknown))}")
        self.values.update({k: int(v) for k, v in values.items()})

    def __getattr__(self, item):  # lets code write strategy.top_n instead of strategy.values["top_n"]
        values = self.__dict__.get("values", {})
        if item in values:
            return values[item]
        raise AttributeError(item)

    def params_max(self, name: str) -> int:
        return next(p.max for p in self.params if p.name == name)

    def with_values(self, **changes) -> "Strategy":
        return type(self)(**{**self.values, **changes})

    def describe(self) -> str:
        return ", ".join(f"{p.label.lower()} {self.values[p.name]}" for p in self.params)

    @property
    def warmup_days(self) -> int:
        """Trading days of history needed before the first decision."""
        windows = [self.values[p.name] for p in self.params if p.window]
        return max(windows + [sizing.VOL_WINDOW]) + 5

    # ---- to be filled in by each strategy
    def _signals(self, closes: pd.DataFrame) -> dict:
        """Whole-history tables {"signal", "score", "trend_avg"}, using only backward-looking math."""
        raise NotImplementedError

    def _eligible(self, table) -> pd.Series:
        """True/False per stock: does it pass this strategy's rules?
        `table["above_trend"]` and `table["signal_%"]` are available. Write it with & | ~ and
        comparisons (not `and`/`if`) so it works on whole tables at once, which is what keeps it fast."""
        raise NotImplementedError

    def _skip_reason(self, row: pd.Series) -> str:
        return "Doesn't meet this strategy's rules."

    def _picked_reason(self, row: pd.Series) -> str:
        return f"Passes the rules and is among the top {self.top_n}."

    def _runner_up_reason(self) -> str:
        return f"Qualifies, but others scored higher. Only the top {self.top_n} are bought."

    # ---- shared logic
    def prepare(self, closes: pd.DataFrame) -> dict:
        """Compute every signal for every day at once. Doing this up front (instead of day by day)
        is what makes backtests fast. The same `_eligible` rule works on whole tables too.
        Extra tables returned by _signals (like "quality_pct") are passed to _eligible as well."""
        p = self._signals(closes)
        above = closes > p["trend_avg"]
        extras = {k: v for k, v in p.items() if k not in STANDARD_TABLES and isinstance(v, pd.DataFrame)}
        p["eligible"] = (self._eligible({"above_trend": above, "signal_%": p["signal"] * self.signal_scale,
                                            **extras})
                         & p["signal"].notna() & p["trend_avg"].notna())
        members = universe.membership_mask(closes)   # S&P 500: only stocks already in the index that day
        if members is not None:
            p["eligible"] = p["eligible"] & members
        return self._add_overlays(closes, p)

    def _add_overlays(self, closes, p):
        """Market-trend filter and earnings avoidance (only computed when switched on)."""
        if self.values.get("regime_filter"):
            p["regime_ok"] = events.market_trend_ok(closes, self.values.get("trend", 200))
        if self.values.get("avoid_earnings_days"):
            releases = sec_data.release_dates(list(closes.columns), closes.index[0], closes.index[-1])
            p["earnings_days"] = events.days_to_earnings(closes.index, releases, closes.columns)
            calendar_days = self.avoid_earnings_days * 7 / 5          # trading days -> calendar days
            soon = (p["earnings_days"] >= 0) & (p["earnings_days"] <= calendar_days)
            p["eligible"] = p["eligible"] & ~soon
        return p

    def _market_blocked(self, prepared, day) -> bool:
        return "regime_ok" in prepared and not bool(prepared["regime_ok"].loc[day])

    def picks(self, closes, prepared, day) -> list[str]:
        """Which tickers to hold (fast, used by backtests)."""
        if self._market_blocked(prepared, day):
            return []
        ok = prepared["eligible"].loc[day]
        scores = prepared["score"].loc[day][ok & closes.loc[day].notna()]
        return list(scores.sort_values(ascending=False, kind="mergesort").index[: self.top_n])

    def targets(self, closes, prepared, day, sizing_method="equal", vol=None) -> dict:
        """{ticker: share of the money}. Shares add up to 1, or less if part should stay in cash."""
        vol_row = vol.loc[day] if vol is not None else None
        return sizing.weights(self.picks(closes, prepared, day), vol_row, sizing_method)

    def rank(self, closes, prepared, day, sizing_method="equal", vol=None) -> pd.DataFrame:
        """The decision for one day, with an explanation for every stock."""
        columns = {
            "price": closes.loc[day],
            "signal_%": prepared["signal"].loc[day] * self.signal_scale,
            "score": prepared["score"].loc[day],
            "200d_avg": prepared["trend_avg"].loc[day],
        }
        for k, v in prepared.items():   # extra tables from _signals, e.g. "quality_pct"
            if k not in STANDARD_TABLES and isinstance(v, pd.DataFrame):
                columns[k] = v.loc[day]
        table = pd.DataFrame(columns).dropna(subset=["signal_%", "200d_avg", "price"])
        table["above_trend"] = table["price"] > table["200d_avg"]
        rules_ok = self._eligible(table)
        table["eligible"] = prepared["eligible"].loc[day].reindex(table.index).fillna(False).astype(bool)
        if "earnings_days" in prepared:
            table["earnings_in_days"] = prepared["earnings_days"].loc[day].reindex(table.index)
        table = table.sort_values("score", ascending=False, kind="mergesort")
        rules_ok = rules_ok.reindex(table.index)

        w = self.targets(closes, prepared, day, sizing_method, vol)
        blocked = self._market_blocked(prepared, day)
        table["picked"] = table.index.isin(list(w))
        table["weight"] = [w.get(t, 0.0) for t in table.index]
        reasons = []
        for t, row in table.iterrows():
            if row["picked"]:
                reasons.append(self._picked_reason(row))
            elif blocked and row["eligible"]:
                reasons.append("Qualifies, but the market trend filter is on and your list is in a downtrend, "
                               "so everything is in cash.")
            elif row["eligible"]:
                reasons.append(self._runner_up_reason())
            elif rules_ok[t] and not universe.members_on([t], day):
                reasons.append("Not in the S&P 500 yet on this date, so it can't be picked.")
            elif rules_ok[t]:
                reasons.append(f"Earnings expected in about {row.get('earnings_in_days', 0):.0f} days, "
                               "so it's skipped for now.")
            else:
                reasons.append(self._skip_reason(row))
        table["reason"] = reasons
        return table

    def _trend_avg(self, closes):
        return closes.rolling(self.trend, min_periods=self.trend).mean()


TREND = Param("trend", "Long-term average (days)", 200, 50, 300,
              "Skip stocks trading below their average price over this many days.", ())


class Momentum(Strategy):
    key = "momentum"
    name = "Momentum"
    beginner_name = "Ride the winners"
    beginner_summary = (
        "Buys the stocks that have gone up the most over the last few months, as long as they're "
        "still in a long-term uptrend. The idea: things that are rising often keep rising for a while."
    )
    advanced_summary = (
        "Cross-sectional momentum: rank by N-day return, require price > long-term SMA and positive "
        "return, hold the top N."
    )
    default_rebalance_days = 5
    params = [
        Param("lookback", "Momentum window (days)", 63, 10, 252,
              "How far back to measure the rise. 63 trading days is about 3 months.", (21, 63, 126)),
        TREND,
        Param("top_n", "Stocks to hold", 5, 1, 30, "How many stocks to hold. See the 'Portfolio size' tab.",
              (3, 5, 10), window=False),
    ]

    @property
    def signal_label(self):
        return f"{self.lookback}-day change"

    def _signals(self, closes):
        change = closes / closes.shift(self.lookback) - 1
        return {"signal": change, "score": change, "trend_avg": self._trend_avg(closes)}

    def _eligible(self, table):
        return table["above_trend"] & (table["signal_%"] > 0)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average (longer-term downtrend), so it's skipped."
        return f"Hasn't gone up over the last {self.lookback} days, so it's skipped."

    def _runner_up_reason(self):
        return f"Qualifies, but other stocks rose more. Only the top {self.top_n} are bought."

    def _picked_reason(self, row):
        return (f"Up {row['signal_%']:.1f}% over {self.lookback} days and above its long-term average, "
                f"one of the top {self.top_n}.")


class BuyTheDip(Strategy):
    key = "dip"
    name = "Mean reversion"
    beginner_name = "Buy the dip"
    beginner_summary = (
        "Buys solid stocks right after a sharp short drop, betting they'll bounce back part of the way. "
        "It only buys dips in stocks that are still in a long-term uptrend."
    )
    advanced_summary = (
        "Short-horizon mean reversion: rank by most negative N-day return among names above their "
        "long-term SMA, requiring a minimum drop; hold top N, rebalanced frequently."
    )
    default_rebalance_days = 3
    params = [
        Param("dip_days", "Dip window (days)", 5, 2, 20,
              "Measure the drop over this many trading days.", (3, 5, 10)),
        Param("min_drop_pct", "Minimum drop (%)", 3, 1, 15,
              "Only count it as a dip if it fell at least this much.", (2, 4), window=False),
        TREND,
        Param("top_n", "Stocks to hold", 3, 1, 30, "How many stocks to hold (at most; real dips are often rare).",
              (3, 5), window=False),
    ]

    @property
    def signal_label(self):
        return f"{self.dip_days}-day change"

    def _signals(self, closes):
        change = closes / closes.shift(self.dip_days) - 1
        return {"signal": change, "score": -change, "trend_avg": self._trend_avg(closes)}

    def _eligible(self, table):
        return table["above_trend"] & (table["signal_%"] <= -self.min_drop_pct)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average. A drop here may keep going, so it's skipped."
        return f"Hasn't dropped at least {self.min_drop_pct}% in {self.dip_days} days."

    def _runner_up_reason(self):
        return f"A real dip, but others dropped more. Only the top {self.top_n} are bought."

    def _picked_reason(self, row):
        return (f"Dropped {abs(row['signal_%']):.1f}% in {self.dip_days} days while still in a long-term "
                f"uptrend: a dip worth buying, by this strategy's logic.")


class Combined(Strategy):
    """Splits the money between Ride the winners and Buy the dip.

    If one half has nothing to buy, its share stays in cash. That's honest: the
    sub-strategy is saying "nothing good right now".
    """
    key = "combo"
    name = "Combined"
    beginner_name = "Mix both"
    beginner_summary = (
        "Puts half the money into 'Ride the winners' picks and half into 'Buy the dip' picks. "
        "The two often do well at different times, so mixing them can smooth out the ride."
    )
    advanced_summary = (
        "Static blend of the momentum and mean-reversion sleeves; each sleeve sized independently, "
        "an empty sleeve's allocation is held in cash."
    )
    default_rebalance_days = 3
    params = [
        Param("split_pct", "% in Ride the winners", 50, 0, 100,
              "The rest goes to Buy the dip.", (30, 50, 70), window=False),
        Param("lookback", "Momentum window (days)", 63, 10, 252, "Ride-the-winners window.", (21, 63, 126)),
        Param("dip_days", "Dip window (days)", 5, 2, 20, "Buy-the-dip window.", ()),
        Param("min_drop_pct", "Minimum drop (%)", 3, 1, 15, "Smallest drop that counts as a dip.", (),
              window=False),
        TREND,
        Param("top_n", "Stocks per half", 3, 1, 15, "How many stocks each half holds.", (), window=False),
    ]
    signal_label = "momentum"

    def parts(self):
        shared = dict(trend=self.trend, top_n=self.top_n, avoid_earnings_days=self.avoid_earnings_days)
        m = Momentum(lookback=self.lookback, **shared)
        d = BuyTheDip(dip_days=self.dip_days, min_drop_pct=self.min_drop_pct, **shared)
        return m, d   # the market-trend filter is applied once, to the mix as a whole

    def prepare(self, closes):
        m, d = self.parts()
        pm, pd_ = m.prepare(closes), d.prepare(closes)
        p = {"m": pm, "d": pd_, "signal": pm["signal"], "score": pm["score"],
             "trend_avg": pm["trend_avg"], "eligible": pm["eligible"] | pd_["eligible"]}
        if self.regime_filter:
            p["regime_ok"] = events.market_trend_ok(closes, self.trend)
        return p

    def _halves(self, closes, prepared, day, sizing_method, vol):
        m, d = self.parts()
        split = self.split_pct / 100
        wm = {t: v * split for t, v in m.targets(closes, prepared["m"], day, sizing_method, vol).items()}
        wd = {t: v * (1 - split) for t, v in d.targets(closes, prepared["d"], day, sizing_method, vol).items()}
        return wm, wd

    def targets(self, closes, prepared, day, sizing_method="equal", vol=None):
        if self._market_blocked(prepared, day):
            return {}
        wm, wd = self._halves(closes, prepared, day, sizing_method, vol)
        out = dict(wm)
        for t, v in wd.items():
            out[t] = out.get(t, 0.0) + v
        return {t: v for t, v in out.items() if v > 0}

    def picks(self, closes, prepared, day):
        return list(self.targets(closes, prepared, day))

    def rank(self, closes, prepared, day, sizing_method="equal", vol=None):
        m, d = self.parts()
        tm = m.rank(closes, prepared["m"], day, sizing_method, vol)
        td = d.rank(closes, prepared["d"], day, sizing_method, vol).reindex(tm.index)
        wm, wd = ({}, {}) if self._market_blocked(prepared, day) else \
            self._halves(closes, prepared, day, sizing_method, vol)
        table = tm[["price", "signal_%", "score", "200d_avg", "above_trend"]].copy()
        table["dip_%"] = td["signal_%"]
        table["eligible"] = tm["eligible"] | td["eligible"].fillna(False).astype(bool)
        table["weight"] = [wm.get(t, 0.0) + wd.get(t, 0.0) for t in table.index]
        table["picked"] = table["weight"] > 0
        reasons = []
        for t in table.index:
            if t in wm and t in wd:
                reasons.append("Picked by both halves. " + tm.at[t, "reason"])
            elif t in wm:
                reasons.append("Winners half: " + tm.at[t, "reason"])
            elif t in wd:
                reasons.append("Dip half: " + td.at[t, "reason"])
            elif self._market_blocked(prepared, day) and table.at[t, "eligible"]:
                reasons.append("Qualifies, but the market trend filter is on and your list is in a downtrend, "
                               "so everything is in cash.")
            else:
                reasons.append(tm.at[t, "reason"])
        table["reason"] = reasons
        return table


class QualityMomentum(Strategy):
    """Blend of two well-researched patterns: QUALITY (profitable, steady, low-debt companies have
    historically held up well) and MOMENTUM (rising stocks tend to keep rising for a while).

    Quality comes from SEC filings (sec_data.py), each number used only once it was public:
      - return on assets (higher is better)
      - leverage: liabilities / assets (lower is better)
      - stability of return on assets over 5 years (steadier is better)
    Each is turned into a percentile among your stocks (0 = worst, 100 = best) and averaged.
    Note: banks and insurers naturally have high leverage and low ROA, so they rarely score well.
    """
    key = "quality"
    name = "Quality + momentum"
    beginner_name = "Strong companies, rising"
    beginner_summary = (
        "Looks for profitable, steady companies with little debt (from their official SEC filings) whose "
        "stock is also rising. The idea: good businesses on the way up."
    )
    advanced_summary = (
        "Composite of a quality percentile (ROA, low leverage, ROA stability; point-in-time with a 90-day "
        "reporting lag) and a momentum percentile; requires minimum quality, positive momentum, price > SMA."
    )
    default_rebalance_days = 21
    params = [
        Param("lookback", "Momentum window (days)", 126, 21, 252,
              "How far back to measure the rise. 126 trading days is about 6 months.", (63, 126)),
        Param("min_quality_pct", "Minimum quality percentile", 50, 0, 90,
              "Only consider companies whose quality beats at least this % of the list.", (30, 50, 70),
              window=False),
        TREND,
        Param("top_n", "Stocks to hold", 5, 1, 30, "How many stocks to hold.", (5, 10, 15), window=False),
    ]
    signal_label = "combined score"
    signal_format = "{:.0f}/100"

    def _signals(self, closes):
        f = sec_data.fundamentals(list(closes.columns), closes.index)
        ranks = [
            f["roa"].rank(axis=1, pct=True),
            (-f["leverage"]).rank(axis=1, pct=True),
            (-f["roa_stability"]).rank(axis=1, pct=True),
        ]
        stacked = np.stack([r.to_numpy() for r in ranks])
        enough = (~np.isnan(stacked)).sum(axis=0) >= 2          # need at least 2 of the 3 measures
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            avg = np.nanmean(stacked, axis=0)
        quality = pd.DataFrame(np.where(enough, avg, np.nan), index=closes.index, columns=closes.columns)
        momentum = closes / closes.shift(self.lookback) - 1
        combined = (quality + momentum.rank(axis=1, pct=True)) / 2
        return {"signal": combined, "score": combined, "trend_avg": self._trend_avg(closes),
                "quality_pct": quality * 100, "momentum_%": momentum * 100}

    def _eligible(self, table):
        return (table["above_trend"] & (table["quality_pct"] >= self.min_quality_pct)
                & (table["momentum_%"] > 0))

    def _skip_reason(self, row):
        if pd.isna(row.get("quality_pct")):
            return "No usable SEC financial data (for example, a fund), so it's skipped."
        if row["quality_pct"] < self.min_quality_pct:
            return f"Quality score {row['quality_pct']:.0f} is below the minimum of {self.min_quality_pct}."
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average, so it's skipped."
        return f"Hasn't risen over the last {self.lookback} days, so it's skipped."

    def _picked_reason(self, row):
        return (f"Quality score {row['quality_pct']:.0f}/100 and up {row['momentum_%']:.1f}% over "
                f"{self.lookback} days: among the best combinations.")

    def _runner_up_reason(self):
        return f"Qualifies, but others combine quality and momentum better. Only the top {self.top_n} are bought."


class EarningsDrift(Strategy):
    """"Post-earnings drift": when a company's earnings news makes its stock jump more than the
    market, the stock has tended to keep drifting the same way for weeks, as investors slowly
    absorb the news. One of the most-studied patterns in finance (though weaker than it once was).

    Earnings dates come from SEC 8-K filings (Item 2.02). The jump is measured over two days
    (close before the filing to close after), minus the market's move over the same two days.
    """
    key = "drift"
    name = "Post-earnings drift"
    beginner_name = "Good news keeps going"
    beginner_summary = (
        "Buys stocks that jumped on good earnings news in the last few weeks, betting the good news "
        "keeps sinking in. Earnings dates come from official SEC filings."
    )
    advanced_summary = (
        "Post-earnings-announcement drift proxy: 2-day market-adjusted return around 8-K Item 2.02 filings, "
        "held for N trading days; requires a minimum jump and price > SMA."
    )
    default_rebalance_days = 5
    params = [
        Param("hold_days", "Hold for (days after news)", 40, 10, 63,
              "A stock stays a candidate for this many trading days after its earnings jump.", (20, 40, 60)),
        Param("min_jump_pct", "Minimum jump vs market (%)", 3, 1, 15,
              "Only count it if the stock beat the market by at least this much around the news.", (2, 4),
              window=False),
        TREND,
        Param("top_n", "Stocks to hold", 5, 1, 30, "How many stocks to hold.", (), window=False),
    ]
    signal_label = "earnings jump vs market"

    def _signals(self, closes):
        releases = sec_data.release_dates(list(closes.columns), closes.index[0], closes.index[-1])
        jump = events.earnings_reaction(closes, releases, self.hold_days)
        return {"signal": jump, "score": jump, "trend_avg": self._trend_avg(closes)}

    def _eligible(self, table):
        return table["above_trend"] & (table["signal_%"] >= self.min_jump_pct)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average, so it's skipped."
        return f"Its earnings jump ({row['signal_%']:+.1f}% vs market) was smaller than {self.min_jump_pct}%."

    def _picked_reason(self, row):
        return f"Jumped {row['signal_%']:+.1f}% more than the market on its latest earnings news."

    def _runner_up_reason(self):
        return f"A real jump, but others jumped more. Only the top {self.top_n} are bought."


def _pct_rank(table: pd.DataFrame, higher_is_better=True) -> pd.DataFrame:
    """Each stock's percentile among the others on that day: 0 = worst, 1 = best."""
    return (table if higher_is_better else -table).rank(axis=1, pct=True)


class MultiFactor(Strategy):
    """ALL SIGNALS IN ONE SCORE (multi-factor investing).

    Instead of following one idea, rate every stock on several researched ideas at once and buy
    the best all-rounders. Each idea becomes a percentile (0-100) among your stocks:
      momentum  rising over the last ~6 months                 (Ride the winners)
      quality   profitable, steady, low debt (SEC filings)     (Strong companies)
      calm      smaller day-to-day swings                       (low volatility)
      news      beat the market on its latest earnings news    (Good news keeps going)
    The final score is a weighted average. Combining ideas tends to be steadier than any single
    one, because they work at different times. This is how many professional funds do it.
    If SEC data isn't available, quality and news are left out and the rest still works.
    """
    key = "factors"
    name = "Multi-factor"
    beginner_name = "All signals in one score"
    beginner_summary = (
        "Rates every stock on momentum, company quality, calmness and recent earnings news together, "
        "then buys the best all-rounders. Combining ideas tends to be steadier than any one alone."
    )
    advanced_summary = (
        "Weighted composite of cross-sectional percentile ranks: momentum, quality (ROA/leverage/stability, "
        "point-in-time), low volatility, post-earnings drift; requires price > SMA and composite >= 50."
    )
    default_rebalance_days = 21
    params = [
        Param("lookback", "Momentum window (days)", 126, 21, 252, "How far back to measure the rise.", (63, 126)),
        Param("w_momentum", "Weight: momentum (%)", 40, 0, 100, "How much momentum counts.", (30, 50), window=False),
        Param("w_quality", "Weight: quality (%)", 30, 0, 100, "How much company quality counts.", (), window=False),
        Param("w_calm", "Weight: calm (%)", 20, 0, 100, "How much low volatility counts.", (), window=False),
        Param("w_news", "Weight: earnings news (%)", 10, 0, 100, "How much recent earnings jumps count.", (),
              window=False),
        TREND,
        Param("top_n", "Stocks to hold", 10, 1, 30, "How many stocks to hold.", (5, 10, 15), window=False),
    ]
    signal_label = "combined score"
    signal_format = "{:.0f}/100"

    def _signals(self, closes):
        cols = list(closes.columns)
        momentum = closes / closes.shift(self.lookback) - 1
        parts = {"momentum": (_pct_rank(momentum), self.w_momentum),
                 "calm": (_pct_rank(closes.pct_change(fill_method=None).rolling(63, min_periods=40).std(),
                                    higher_is_better=False), self.w_calm)}
        try:
            f = sec_data.fundamentals(cols, closes.index)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # "mean of empty slice" = no data yet: fine
                q = np.nanmean(np.stack([_pct_rank(f["roa"]).to_numpy(), _pct_rank(f["leverage"], False).to_numpy(),
                                         _pct_rank(f["roa_stability"], False).to_numpy()]), axis=0)
            parts["quality"] = (pd.DataFrame(q, index=closes.index, columns=cols), self.w_quality)
        except sec_data.SecDataError as e:
            sec_data._warnings.append(f"All signals in one score: quality left out ({e})")
        try:
            rel = sec_data.release_dates(cols, closes.index[0], closes.index[-1])
            jump = events.earnings_reaction(closes, rel, 40)
            parts["news"] = (_pct_rank(jump).fillna(0.5), self.w_news)   # no recent news = neutral
        except sec_data.SecDataError as e:
            sec_data._warnings.append(f"All signals in one score: earnings news left out ({e})")

        total = pd.DataFrame(0.0, index=closes.index, columns=cols)
        weight = pd.DataFrame(0.0, index=closes.index, columns=cols)
        for name, (table, w) in parts.items():
            if w <= 0:
                continue
            has = table.notna()
            total += table.fillna(0) * w
            weight += has * w
        combined = (total / weight.where(weight > 0)).where(momentum.notna())
        out = {"signal": combined, "score": combined, "trend_avg": self._trend_avg(closes)}
        for name, (table, w) in parts.items():
            out[f"{name}_pct"] = table * 100
        return out

    def _eligible(self, table):
        return table["above_trend"] & (table["signal_%"] >= 50)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average, so it's skipped."
        return f"Combined score {row['signal_%']:.0f}/100 is below the 50 needed."

    def _picked_reason(self, row):
        bits = [f"{k.replace('_pct', '')} {row[k]:.0f}" for k in ("momentum_pct", "quality_pct", "calm_pct", "news_pct")
                if k in row and pd.notna(row[k])]
        return f"Combined score {row['signal_%']:.0f}/100 ({', '.join(bits)}): one of the best all-rounders."

    def _runner_up_reason(self):
        return f"A good all-rounder, but others scored higher. Only the top {self.top_n} are bought."


_MEMBER_CACHE: dict = {}


class Ensemble(Strategy):
    """TEAM OF STRATEGIES: run several strategies side by side, and give more money to the ones
    that have been working lately.

    How the money is split on each day T, using only days BEFORE T:
      1. Track each member's daily results as if it were run on its own.
      2. Measure each member's Sharpe ratio (return per unit of bumpiness) over the last N days.
      3. Members with a positive Sharpe share the "performance" part in proportion to it.
      4. Mix that with an equal split: adapt_pct = 0 means always equal; 100 means fully by
         recent performance; 50 (default) is halfway. Halfway is deliberate: chasing whatever
         worked lately often backfires, so it only leans toward the winners.
    Members that can't run (for example, no SEC data) are left out with a note.
    """
    key = "team"
    name = "Adaptive ensemble"
    beginner_name = "Team of strategies"
    beginner_summary = (
        "Runs Ride the winners, Strong companies, Good news keeps going and Buy the dip side by side, "
        "and gives a bit more money to whichever have been doing best lately (judged only on the past)."
    )
    advanced_summary = (
        "Allocates across member strategies by trailing Sharpe of their tracked returns (lagged, past-only), "
        "shrunk toward equal weight by adapt_pct; final weights = sum of allocation x member targets."
    )
    default_rebalance_days = 5
    params = [
        Param("perf_days", "Judge members over (days)", 126, 21, 252,
              "How far back to look when deciding which members are doing well.", (63, 126, 252)),
        Param("adapt_pct", "Lean toward recent winners (%)", 50, 0, 100,
              "0 = always split equally; 100 = split fully by recent performance.", (0, 50, 100), window=False),
        TREND,
        Param("top_n", "Stocks per member", 5, 1, 15, "How many stocks each member picks.", (), window=False),
    ]
    signal_label = "momentum"
    MEMBER_KEYS = ("momentum", "quality", "drift", "dip")

    def members(self):
        shared = dict(trend=self.trend, top_n=self.top_n, avoid_earnings_days=self.avoid_earnings_days)
        return [BUILT_IN[k](**shared) for k in self.MEMBER_KEYS]

    def _member_track(self, member, closes):
        """(prepared tables, daily returns) for one member, cached because walk-forward and the
        luck test ask for the same member many times."""
        key = (member.key, member.describe(), id(closes), closes.shape, closes.index[0], closes.index[-1],
               universe.membership_active(), sec_data.is_demo())
        if key not in _MEMBER_CACHE:
            if len(_MEMBER_CACHE) > 40:
                _MEMBER_CACHE.clear()
            prep = member.prepare(closes)
            returns = closes.pct_change(fill_method=None).fillna(0.0)
            # On each weekly re-pick day, the member's whole holding list is replaced (dropped stocks
            # become 0); in between, the last list carries forward.
            weights = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
            for day in closes.index[::5]:
                row = pd.Series(0.0, index=closes.columns)
                for t, w in member.targets(closes, prep, day).items():
                    row[t] = w
                weights.loc[day] = row
            weights = weights.ffill().fillna(0.0)
            # Decided at the close two days earlier, so no same-day information can leak in
            daily = (weights.shift(2) * returns).sum(axis=1)
            _MEMBER_CACHE[key] = (prep, daily)
        return _MEMBER_CACHE[key]

    def prepare(self, closes):
        tracks = {}
        for m in self.members():
            try:
                tracks[m.key] = (m,) + self._member_track(m, closes)
            except sec_data.SecDataError as e:
                sec_data._warnings.append(f"Team of strategies: {m.beginner_name} left out ({e})")
        daily = pd.DataFrame({k: v[2] for k, v in tracks.items()})
        mean = daily.rolling(self.perf_days, min_periods=max(20, self.perf_days // 3)).mean()
        std = daily.rolling(self.perf_days, min_periods=max(20, self.perf_days // 3)).std()
        sharpe = (mean / std.where(std > 0)).clip(lower=0).fillna(0)
        n = len(tracks)
        equal = pd.DataFrame(1 / n, index=closes.index, columns=daily.columns)
        positive = sharpe.div(sharpe.sum(axis=1).where(sharpe.sum(axis=1) > 0), axis=0)
        positive = positive.fillna(equal)                 # nobody positive (or too early): equal split
        a = self.adapt_pct / 100
        alloc = (1 - a) * equal + a * positive

        first = next(iter(tracks.values()))[1]
        p = {"tracks": tracks, "alloc": alloc, "signal": first["signal"], "score": first["score"],
             "trend_avg": first["trend_avg"],
             "eligible": pd.concat([v[1]["eligible"] for v in tracks.values()]).groupby(level=0).max()
             .reindex(closes.index).fillna(False).astype(bool)}
        if self.regime_filter:
            p["regime_ok"] = events.market_trend_ok(closes, self.trend)
        return p

    def targets(self, closes, prepared, day, sizing_method="equal", vol=None):
        if self._market_blocked(prepared, day):
            return {}
        out = {}
        for key, (member, prep, _) in prepared["tracks"].items():
            share = float(prepared["alloc"].at[day, key])
            for t, w in member.targets(closes, prep, day, sizing_method, vol).items():
                out[t] = out.get(t, 0.0) + share * w
        return {t: w for t, w in out.items() if w > 1e-9}

    def picks(self, closes, prepared, day):
        return list(self.targets(closes, prepared, day))

    def rank(self, closes, prepared, day, sizing_method="equal", vol=None):
        tracks = prepared["tracks"]
        first_member, first_prep, _ = next(iter(tracks.values()))
        table = first_member.rank(closes, first_prep, day, sizing_method, vol)[
            ["price", "signal_%", "score", "200d_avg", "above_trend", "eligible"]].copy()
        w = self.targets(closes, prepared, day, sizing_method, vol)
        alloc = prepared["alloc"].loc[day]
        chosen_by = {}
        for key, (member, prep, _) in tracks.items():
            if not self._market_blocked(prepared, day):
                for t in member.targets(closes, prep, day, sizing_method, vol):
                    chosen_by.setdefault(t, []).append(f"{member.beginner_name} ({alloc[key] * 100:.0f}% of the money)")
        table["picked"] = table.index.isin(list(w))
        table["weight"] = [w.get(t, 0.0) for t in table.index]
        team = ", ".join(f"{tracks[k][0].beginner_name} {alloc[k] * 100:.0f}%" for k in tracks)
        table["reason"] = [("Picked by " + " and ".join(chosen_by[t]) + ".") if t in chosen_by
                           else f"Not picked by any member. Today's team split: {team}."
                           for t in table.index]
        return table

    def describe_split(self, prepared, day) -> str:
        alloc = prepared["alloc"].loc[day]
        return ", ".join(f"{prepared['tracks'][k][0].beginner_name} {alloc[k] * 100:.0f}%" for k in prepared["tracks"])


class CopyCongress(Strategy):
    """COPY CONGRESS: buy what members of the House have recently disclosed buying.

    The idea: lawmakers may know things about upcoming laws, contracts and regulation. The
    catch: by law they have up to 45 days to disclose a trade, so by the time anyone can copy
    it, any head start may be gone. Careful studies of copying AFTER disclosure mostly find no
    lasting edge, but that's what this strategy lets you test for yourself.

    Each day: count how many DIFFERENT House members' purchases of each stock became public in
    the last N trading days (minus members selling it, if "count sales against" is on), and
    hold the stocks with the most. A trade counts from the trading day after its filing date.
    Data: congress.py (official House Clerk filings).
    """
    key = "congress"
    name = "Congressional trades"
    beginner_name = "Copy Congress"
    beginner_summary = (
        "Buys the stocks that the most members of Congress (House, Senate or both) disclosed buying in "
        "the last few weeks. Trades only count once they were public, so it copies what you really could have."
    )
    advanced_summary = (
        "Counts distinct House members with purchase disclosures (by filing date, +1 trading day) in a "
        "trailing window, net of distinct sellers; holds the top N by net count (ties: disclosed dollars)."
    )
    default_rebalance_days = 5
    params = [
        Param("chamber", "Chamber (0 both, 1 House, 2 Senate)", 0, 0, 2,
              "Whose trades to copy: 0 = House and Senate, 1 = House only, 2 = Senate only "
              "(Senate needs: python main.py senate-download).", (), window=False),
        Param("lookback", "Copy disclosures from the last (days)", 21, 5, 126,
              "A disclosed purchase stays 'active' for this many trading days after it became public. "
              "21 is about a month.", (10, 21, 42), window=False),
        Param("min_members", "At least this many members buying", 1, 1, 5,
              "Only copy stocks that at least this many different members bought.", (1, 2), window=False),
        Param("net_sales", "Count sales against", 1, 0, 1,
              "1 = members selling a stock cancel out members buying it.", (), window=False),
        Param("trend_rule", "Only if above long-term average", 0, 0, 1,
              "1 = also require the stock to be above its long-term average (like the other strategies).",
              (), window=False),
        TREND,
        Param("top_n", "Stocks to hold", 10, 1, 30, "How many stocks to hold.", (5, 10, 20), window=False),
    ]
    signal_label = "House members buying (net)"
    signal_format = "{:.0f}"
    signal_scale = 1
    signal_unit = ""

    def _signals(self, closes):
        df = congress.trades()
        if self.chamber and "chamber" in df:
            keep = {1: "house", 2: "senate"}[self.chamber]
            df = df[df["chamber"] == keep]
            if df.empty:
                raise congress.CongressDataError(
                    f"No {keep.title()} trade data yet. In Terminal, in your market-lab folder, run:  "
                    f"python main.py {'congress' if keep == 'house' else 'senate'}-download")
        buyers, dollars = congress.active_counts(df[df["action"] == "buy"], closes.index, closes.columns,
                                                 self.lookback)
        sellers, _ = congress.active_counts(df[df["action"] == "sell"], closes.index, closes.columns,
                                            self.lookback)
        net = buyers - sellers if self.net_sales else buyers
        score = net + np.log10(1 + dollars) / 100        # ties go to the bigger disclosed purchases
        return {"signal": net, "score": score, "trend_avg": self._trend_avg(closes),
                "buyers": buyers, "sellers": sellers}

    def _eligible(self, table):
        ok = (table["buyers"] >= self.min_members) & (table["signal_%"] >= self.min_members)
        return ok & table["above_trend"] if self.trend_rule else ok

    def _skip_reason(self, row):
        b, s = int(row.get("buyers", 0)), int(row.get("sellers", 0))
        if b == 0:
            return f"No member's purchase of it became public in the last {self.lookback} trading days."
        if self.trend_rule and not row["above_trend"]:
            return f"Members bought it, but it's below its {self.trend}-day average, so it's skipped."
        if self.net_sales and row["signal_%"] < self.min_members:
            return f"{b} member(s) bought it, but {s} sold it, so the buying doesn't count."
        return f"Only {b} member(s) bought it; this setting needs at least {self.min_members}."

    def _picked_reason(self, row):
        b, s = int(row.get("buyers", 0)), int(row.get("sellers", 0))
        sold = f", {s} sold" if s else ""
        return (f"{b} member{'s' if b != 1 else ''} of Congress disclosed buying it in the last {self.lookback} "
                f"trading days{sold}: one of the most-bought.")

    def _runner_up_reason(self):
        return f"Members bought it, but other stocks had more buyers. Only the top {self.top_n} are bought."


STORM_Z = 1.5   # news gauge this far below its usual (in normal-spread units) counts as "stormy"


class NewsTilt(Strategy):
    """NEWS TILT: let USA and world news steer what to hold and when to hold back.

    Two layers (data from news.py):
      * NEWS GAUGE (always on): USA economic news sentiment (San Francisco Fed) and world
        geopolitical risk (Caldara & Iacoviello). The gauge compares the last `fast` days with
        the usual over `slow` days. When it's sharply worse than usual (below -1.5), keep
        storm_cash_pct% of the money in cash until it calms down.
      * SECTOR TILT (once all your sectors' GDELT news is downloaded): rank the sectors by how
        much their news tone improved lately vs. usual; buy the strongest stocks (rise over
        `lookback` days) in the top `sectors`. Until then: the strongest stocks overall.
    Each day's news is only used once it could really be seen (see news.py).
    """
    key = "news"
    name = "News sentiment tilt"
    beginner_name = "News tilt"
    beginner_summary = (
        "Watches USA economic news and world tension news. When news turns sharply worse than usual, it "
        "moves part of the money to cash. Once sector news is downloaded, it also favors the parts of the "
        "economy (energy, tech, health care...) whose news is improving most."
    )
    advanced_summary = (
        "Gauge = mix of SF Fed Daily News Sentiment and -log(GPR daily), each as (fast mean - slow mean) / slow "
        "std, 7-day publication lag; partial cash when gauge < -1.5. Optional GDELT sector-tone ranking; holds "
        "top-momentum names in the top-K sectors (or overall when sector data is incomplete)."
    )
    default_rebalance_days = 5
    params = [
        Param("fast", "Recent news window (days)", 10, 3, 42,
              "How many trading days count as 'lately' when judging the news.", (5, 10, 21)),
        Param("slow", "Compared with the usual over (days)", 63, 21, 252,
              "What 'usual' means: the average over this many trading days.", ()),
        Param("usa_pct", "USA vs world news (% USA)", 50, 0, 100,
              "100 = only USA economic news, 0 = only world tensions (wars, conflicts), 50 = half and half.",
              (), window=False),
        Param("storm_cash_pct", "Cash when news is stormy (%)", 50, 0, 100,
              "When the news gauge turns sharply worse than usual, keep this much in cash. 0 = never.",
              (0, 50, 100), window=False),
        Param("sectors", "Sectors to favor", 3, 1, 11,
              "Once sector news is downloaded: how many of the most-improved sectors to buy from.", (),
              window=False),
        Param("lookback", "Pick stocks by rise over (days)", 126, 21, 252,
              "Buy the stocks that rose most over this many days (inside the favored sectors, once those "
              "are known).", (63, 126)),
        TREND,
        Param("top_n", "Stocks to hold", 12, 1, 30, "How many stocks to hold in total.", (), window=False),
    ]
    signal_label = "news score"
    signal_format = "{:+.2f}"
    signal_scale = 1
    signal_unit = ""

    def _signals(self, closes):
        self._sector_map = news.sector_of(list(closes.columns))
        present = sorted(set(self._sector_map.values()))
        self._tilt = bool(present) and all(news.sector_ready(sec) for sec in present)
        gauge = news.gauge(closes.index, self.usa_pct, self.fast, self.slow)
        momentum = closes / closes.shift(self.lookback) - 1

        def per_stock(table):   # sector-level table -> one column per stock
            return pd.DataFrame({t: table[self._sector_map[t]] if t in self._sector_map else np.nan
                                 for t in closes.columns}, index=closes.index)

        broadcast = pd.DataFrame({t: gauge for t in closes.columns}, index=closes.index)
        if self._tilt:
            z = pd.DataFrame({sec: news.change_z(news.tone(sec, closes.index), self.fast, self.slow)
                              for sec in present})
            sector_rank = per_stock(z.rank(axis=1, ascending=False, method="first"))
            signal = per_stock(z)
        else:   # gauge only: every stock may be picked; the strongest win
            sector_rank = pd.DataFrame(1.0, index=closes.index, columns=closes.columns)
            signal = broadcast
        return {"signal": signal.where(momentum.notna()), "score": momentum,
                "trend_avg": self._trend_avg(closes), "sector_rank": sector_rank,
                "momentum_%": momentum * 100, "news_gauge": broadcast,
                "storm": (gauge < -STORM_Z).fillna(False)}

    def _eligible(self, table):
        return table["above_trend"] & (table["sector_rank"] <= self.sectors)

    def picks(self, closes, prepared, day):
        """With sector news: the strongest stocks in each favored sector, about the same number from
        each. Without: the strongest stocks overall."""
        if not getattr(self, "_tilt", False):
            return super().picks(closes, prepared, day)
        if self._market_blocked(prepared, day):
            return []
        ok = prepared["eligible"].loc[day] & closes.loc[day].notna()
        ranks = prepared["sector_rank"].loc[day][ok]
        scores = prepared["score"].loc[day][ok]
        per_sector = -(-self.top_n // self.sectors)     # round up
        chosen = []
        for r in sorted(ranks.unique()):
            group = scores[ranks == r].sort_values(ascending=False, kind="mergesort")
            chosen += list(group.index[:per_sector])
        return chosen[: self.top_n]

    def targets(self, closes, prepared, day, sizing_method="equal", vol=None):
        w = super().targets(closes, prepared, day, sizing_method, vol)
        storm = prepared.get("storm")
        if self.storm_cash_pct and storm is not None and bool(storm.loc[day]):
            keep = 1 - self.storm_cash_pct / 100
            w = {t: x * keep for t, x in w.items()}
        return w

    def _sector(self, row):
        return getattr(self, "_sector_map", {}).get(row.name)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average, so it's skipped."
        sector = self._sector(row)
        if getattr(self, "_tilt", False):
            if sector is None:
                return "No sector known for it (funds aren't covered by the sector tilt), so it's skipped."
            top = "the most improved" if self.sectors == 1 else f"among the {self.sectors} most improved"
            return f"{sector} news isn't {top} right now (it ranks {row['sector_rank']:.0f})."
        return "Not rising enough to be among the strongest right now."

    def _picked_reason(self, row):
        sector = self._sector(row)
        if getattr(self, "_tilt", False):
            text = (f"{sector} news has improved more than most (sector rank {row['sector_rank']:.0f}), and this "
                    f"is one of its strongest stocks (up {row['momentum_%']:.1f}% over {self.lookback} days).")
        else:
            text = f"One of the strongest stocks (up {row['momentum_%']:.1f}% over {self.lookback} days)."
        g = row.get("news_gauge", 0)
        if self.storm_cash_pct and g < -STORM_Z:
            text += f" The news is stormy (gauge {g:+.1f}), so {self.storm_cash_pct}% of the money stays in cash."
        return text

    def _runner_up_reason(self):
        if getattr(self, "_tilt", False):
            return (f"Its sector is favored, but other stocks in it rose more. About "
                    f"{-(-self.top_n // self.sectors)} are bought per sector.")
        return f"Rising, but other stocks rose more. Only the top {self.top_n} are bought."


class RedditCrowd(Strategy):
    """REDDIT CROWD: trade on what r/wallstreetbets is talking about (data: reddit.py).

    Each day, for each stock: how many WSB comments mentioned it over the last `days` days
    ("attention"), and whether that chatter was mostly bullish or bearish ("mood", comment-
    weighted). Then, by `mode`:
      0 FOLLOW    buy the most-discussed stocks the crowd is bullish on
      1 OPPOSITE  buy the most-discussed stocks the crowd is BEARISH on ("inverse WSB",
                  without borrowing)
      2 PROVEN    learn from the crowd's successes and failures: for each stock, look back a
                  year at the days the crowd was bullish on it and check, `judge_days` later,
                  whether the price was actually higher. Only follow the crowd on stocks
                  where it was right more often than wrong (at least `min_calls` past calls).
    A call is only judged once its `judge_days` have passed, so no future prices are used.
    Picks only from your stock list (S&P 500 recommended). Chatter counts from the next trading day.
    """
    key = "reddit"
    name = "WallStreetBets crowd"
    beginner_name = "Reddit crowd"
    beginner_summary = (
        "Trades on what r/wallstreetbets is talking about: follow the crowd's favorites, do the opposite, "
        "or follow it only on stocks where its past calls turned out right."
    )
    advanced_summary = (
        "Tradestie WSB top-50 daily comments and sentiment (next-day availability). Attention = trailing comment "
        "sum; mood = comment-weighted sentiment. Modes: follow bullish / buy bearish / bullish with trailing "
        "252-day hit rate > 50% of prior bullish calls judged after judge_days."
    )
    default_rebalance_days = 5
    params = [
        Param("mode", "Mode (0 follow, 1 opposite, 2 proven calls)", 0, 0, 2,
              "0 = buy the crowd's bullish favorites, 1 = buy what the crowd is most bearish on, "
              "2 = follow the crowd only where its past calls on that stock were mostly right.", (), window=False),
        Param("days", "Chatter from the last (days)", 5, 1, 21,
              "How many trading days of comments to add up.", (3, 5, 10), window=False),
        Param("judge_days", "Judge past calls after (days)", 21, 5, 63,
              "Proven-calls mode: a bullish call 'worked' if the price was higher this many trading days later.",
              (), window=False),
        Param("min_calls", "Need at least this many past calls", 5, 1, 30,
              "Proven-calls mode: don't judge the crowd on a stock until it made this many bullish calls on it.",
              (), window=False),
        Param("trend_rule", "Only if above long-term average", 0, 0, 1,
              "1 = also require the stock to be above its long-term average.", (), window=False),
        TREND,
        Param("top_n", "Stocks to hold", 5, 1, 30, "How many stocks to hold.", (3, 5, 10), window=False),
    ]
    signal_label = "WSB comments (recent)"
    signal_format = "{:.0f}"
    signal_scale = 1
    signal_unit = ""

    def _signals(self, closes):
        comments, score = reddit.tables(closes.index, closes.columns)
        attention = comments.rolling(self.days, min_periods=1).sum()
        mood = (comments * score.fillna(0)).rolling(self.days, min_periods=1).sum() / attention.replace(0, np.nan)
        bullish = (mood > 0) & (attention > 0)
        bearish = (mood < 0) & (attention > 0)
        # The crowd's track record: a bullish call made on day u is judged with the price on day
        # u + judge_days, and only counts from then on (shift), so nothing from the future leaks in.
        j = self.judge_days
        later = closes.shift(-j) / closes - 1
        call = bullish.astype(float).where(later.notna())
        right = (call * (later > 0)).shift(j)
        calls = call.shift(j).rolling(252, min_periods=1).sum()
        hit_rate = right.rolling(252, min_periods=1).sum() / calls.replace(0, np.nan)
        if self.mode == 1:
            ok, score_ = bearish, attention
        elif self.mode == 2:
            ok = bullish & (calls >= self.min_calls) & (hit_rate > 0.5)
            score_ = hit_rate + np.log1p(attention) / 1000     # best record first, more chatter breaks ties
        else:
            ok, score_ = bullish, attention
        return {"signal": attention.where(attention > 0), "score": score_, "trend_avg": self._trend_avg(closes),
                "crowd_ok": ok.astype(float), "mood": mood, "hit_rate_%": hit_rate * 100,
                "past_calls": calls}

    def _eligible(self, table):
        ok = table["crowd_ok"] > 0
        return ok & table["above_trend"] if self.trend_rule else ok

    def _skip_reason(self, row):
        mood, hit, n = row.get("mood", np.nan), row.get("hit_rate_%", np.nan), row.get("past_calls", 0)
        if row.get("crowd_ok", 0) > 0 and self.trend_rule and not row["above_trend"]:
            return f"The crowd likes it, but it's below its {self.trend}-day average, so it's skipped."
        if self.mode == 1:
            return "The crowd is bullish on it; this mode only buys what the crowd is bearish on."
        if mood <= 0:
            return "The crowd's chatter about it is mostly bearish right now."
        if self.mode == 2:
            if (n if pd.notna(n) else 0) < self.min_calls:
                return f"Too few past bullish calls on it to judge the crowd yet (needs {self.min_calls})."
            return f"The crowd's past bullish calls on it were right only {hit:.0f}% of the time."
        return "Not discussed enough to make the top of the list."

    def _picked_reason(self, row):
        att, mood = row.get("signal_%", 0), row.get("mood", 0)
        base = f"{att:.0f} WSB comments over the last {self.days} trading days"
        if self.mode == 1:
            return f"{base}, mostly bearish (mood {mood:+.2f}): buying what the crowd dislikes."
        if self.mode == 2:
            return (f"{base}, mostly bullish, and the crowd's past bullish calls on it were right "
                    f"{row.get('hit_rate_%', 0):.0f}% of the time ({self.judge_days}-day check).")
        return f"{base}, mostly bullish (mood {mood:+.2f}): one of the crowd's favorites."

    def _runner_up_reason(self):
        return f"It qualifies, but others ranked higher. Only the top {self.top_n} are bought."


TILT_FACTORS = {0: "momentum", 1: "quality", 2: "calmness"}


class TiltedList(Strategy):
    """TILTED LIST: own your WHOLE stock list, but lean a little toward the stronger ones.

    "Your list, evenly" gives every stock the same share. This strategy holds every stock too,
    but sizes each one by how it ranks on one measure (its percentile, 0 = worst, 1 = best):
        share = even share x (1 + strength x (2 x percentile - 1))
    So at strength 50%, the best-ranked stock gets 1.5 even shares and the worst gets 0.5;
    at 0% everyone gets exactly an even share (a plain even list, rebalanced); at 100% the
    worst gets nothing and the best gets 2.
    Measures (`factor`):
      0 momentum  rise over the last `lookback` trading days
      1 quality   profitable, low-debt, steady companies (SEC data, like "Strong companies")
      2 calmness  smaller day-to-day price swings over the last `lookback` days
    Rebalanced every quarter by default: tilts are slow ideas, and trading less means lower
    costs and taxes. With "never sell", the tilt only steers where new money goes.
    """
    key = "tilt"
    name = "Tilted whole list"
    beginner_name = "Tilted list"
    beginner_summary = (
        "Owns every stock on your list, like 'Your list, evenly', but puts a little more money in the "
        "stronger ones (momentum, quality or calmness) and a little less in the weaker ones."
    )
    advanced_summary = (
        "Holds all eligible names; weight = 1/N x (1 + strength x (2 x cross-sectional percentile - 1)) on "
        "momentum, SEC quality composite or low volatility; quarterly rebalance by default."
    )
    default_rebalance_days = 63
    params = [
        Param("factor", "Lean toward (0 momentum, 1 quality, 2 calmness)", 0, 0, 2,
              "0 = stocks that have been rising, 1 = profitable low-debt companies (needs SEC data), "
              "2 = stocks whose prices swing less.", (), window=False),
        Param("strength", "Tilt strength (%)", 50, 0, 100,
              "0 = plain even list. 50 = the best-ranked gets 1.5 even shares, the worst 0.5. "
              "100 = best gets 2, worst gets none.", (25, 50, 100), window=False),
        Param("lookback", "Measure over (days)", 126, 21, 252,
              "Momentum: rise over this many trading days. Calmness: price swings over this many days.",
              (63, 126, 252)),
    ]
    signal_label = "share vs. even"
    signal_format = "{:.2f}x"
    signal_scale = 1
    signal_unit = ""

    def _signals(self, closes):
        if self.factor == 1:
            f = sec_data.fundamentals(list(closes.columns), closes.index)
            ranks = [f["roa"].rank(axis=1, pct=True), (-f["leverage"]).rank(axis=1, pct=True),
                     (-f["roa_stability"]).rank(axis=1, pct=True)]
            stacked = np.stack([r.to_numpy() for r in ranks])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                avg = np.nanmean(stacked, axis=0)
            enough = (~np.isnan(stacked)).sum(axis=0) >= 2
            raw = pd.DataFrame(np.where(enough, avg, np.nan), index=closes.index, columns=closes.columns)
        elif self.factor == 2:
            raw = -closes.pct_change().rolling(self.lookback, min_periods=self.lookback).std()
        else:
            raw = closes / closes.shift(self.lookback) - 1
        members = universe.membership_mask(closes)       # None when there's no join-date info
        raw = raw.where(closes.notna() if members is None else members & closes.notna())
        # 0 = worst on the list, 1 = best (so "beats X% of your list" is exact)
        count = raw.notna().sum(axis=1)
        pct = (raw.rank(axis=1) - 1).div((count - 1).where(count > 1), axis=0)
        # Stocks without a reading yet (new listings, missing data) get an even share
        multiplier = (1 + self.strength / 100 * (2 * pct - 1)).where(pct.notna(), 1.0).where(closes.notna())
        ready = closes.rolling(self.lookback, min_periods=self.lookback).mean()
        return {"signal": multiplier, "score": multiplier, "trend_avg": ready, "rank_%": pct * 100}

    def _eligible(self, table):
        return table["signal_%"] > 0

    def picks(self, closes, prepared, day):
        if self._market_blocked(prepared, day):
            return []
        ok = prepared["eligible"].loc[day] & closes.loc[day].notna()
        return list(ok[ok].index)

    def targets(self, closes, prepared, day, sizing_method="equal", vol=None):
        held = self.picks(closes, prepared, day)
        if not held:
            return {}
        m = prepared["score"].loc[day, held]
        return (m / m.sum()).to_dict()

    def _picked_reason(self, row):
        what = TILT_FACTORS[self.factor]
        if pd.isna(row.get("rank_%")):
            return f"No {what} reading yet, so it gets an even share."
        return (f"Gets {row['signal_%']:.2f}x an even share: its {what} beats {row['rank_%']:.0f}% of your list.")

    def _skip_reason(self, row):
        return f"Lowest {TILT_FACTORS[self.factor]} on your list: at {self.strength}% strength it gets no money."

    def _runner_up_reason(self):
        return "Held."


class RandomPicks(Strategy):
    """The "monkey": picks random stocks. Only used by the luck test (analysis.luck_test).

    Each seed gives a different, but repeatable, monkey.
    """
    key = "random"
    overlays = False
    name = "Random picks"
    beginner_name = "Monkey"
    beginner_summary = "Picks stocks at random. Used to measure how much of a result is luck."
    advanced_summary = beginner_summary
    params = [
        Param("top_n", "Stocks to hold", 3, 1, 50, "How many random stocks to hold.", (), window=False),
        Param("seed", "Random seed", 0, 0, 1_000_000, "Which monkey.", (), window=False),
    ]

    def _signals(self, closes):
        rng = np.random.default_rng(self.seed)
        score = pd.DataFrame(rng.random(closes.shape), index=closes.index, columns=closes.columns)
        has_price = closes.where(closes.isna(), 0.0)   # 0 where there's a price, NaN where not
        return {"signal": has_price, "score": score.where(closes.notna()), "trend_avg": closes}

    def _eligible(self, table):
        return table["signal_%"].notna()

    def _picked_reason(self, row):
        return "Picked at random."


BUILT_IN = {cls.key: cls for cls in (Momentum, BuyTheDip, Combined, QualityMomentum, EarningsDrift,
                                     MultiFactor, Ensemble, CopyCongress, NewsTilt, RedditCrowd,
                                     TiltedList)}
NEEDS_SEC = {"quality", "drift", "factors", "team"}   # use SEC data (need [sec] contact in my_settings.toml)
NEEDS_DOWNLOAD = {   # strategies whose data is downloaded once with a command, then kept up to date
    "congress": ("python main.py congress-download", "House trade disclosures"),
    "news": ("python main.py news-download", "the USA and world news files"),
    "reddit": ("python main.py reddit-download", "WallStreetBets chatter data"),
}
STRATEGIES = dict(BUILT_IN)
MY_STRATEGY_ERROR = None


def load_my_strategy(reload: bool = False):
    """Add your strategy from my_strategy.py. Returns an error message, or None if it loaded.

    If your file has a mistake, the rest of the app keeps working and shows the message,
    so you can fix it. The GUI calls this with reload=True on every run, so your edits
    show up as soon as you click Rerun.
    """
    global MY_STRATEGY_ERROR
    import importlib
    import sys

    for k in [k for k in STRATEGIES if k not in BUILT_IN]:
        del STRATEGIES[k]
    try:
        if reload and "my_strategy" in sys.modules:
            module = importlib.reload(sys.modules["my_strategy"])
        else:
            module = importlib.import_module("my_strategy")
        STRATEGIES[module.MyStrategy.key] = module.MyStrategy
        MY_STRATEGY_ERROR = None
    except Exception as e:  # deliberately broad: any mistake in your file shouldn't break the app
        MY_STRATEGY_ERROR = f"{type(e).__name__}: {e}"
    return MY_STRATEGY_ERROR


load_my_strategy()


def make_strategy(key: str, **values) -> Strategy:
    if key == RandomPicks.key:
        return RandomPicks(**values)
    return STRATEGIES[key](**values)
