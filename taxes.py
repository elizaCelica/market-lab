"""
taxes.py — estimating US capital-gains taxes on a strategy's trades.

THE RULES MODELED (a learning estimate, not tax advice):
  * Each purchase is a "lot": shares, price paid, date bought. When you sell, the oldest
    shares are sold first ("first in, first out", the usual default).
  * Held one year or less  -> SHORT-term gain, taxed like regular income (your income tax rate).
    Held more than one year -> LONG-term gain, taxed at lower rates (0%, 15% or 20% by income).
  * Each year: short-term gains and losses are added up, long-term ones too, and then a net
    loss on one side reduces a net gain on the other.
  * A net loss for the year can reduce regular income by up to $3,000; the rest carries
    forward to next year.
  * Wash sales: if you sell at a loss and buy the same stock within 30 days before or after,
    the loss isn't allowed yet. It's added to the cost of the replacement shares instead,
    so you get it back when those are sold. (Simplified: the whole loss is deferred.)
  * Retirement accounts (IRA, Roth IRA, 401k): no tax on trades at all.

NOT MODELED: dividends (they're inside the adjusted prices), the higher-income 3.8% surtax,
exact tax brackets, and when exactly taxes are paid (here, taxes are added up and taken out
at the end, as if you cashed out on the last day).

Your rates live in my_settings.toml under [taxes].

------------------------------------------------------------------ TRY THIS
  1. In the app, switch between "Regular" and "Retirement" accounts and watch how much the
     ranking in the Compare tab changes. Frequent traders lose the most to taxes.
  2. Raise short_term_rate in my_settings.toml and see which strategies suffer most.
------------------------------------------------------------------
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import pandas as pd

LOSS_DEDUCTION_LIMIT = 3000.0   # max net capital loss that can reduce regular income per year
WASH_SALE_DAYS = 30
LONG_TERM_DAYS = 365            # held MORE than this many days = long-term


@dataclass
class TaxSettings:
    account: str = "taxable"         # "taxable" or "retirement"
    short_term_rate: float = 0.22    # your regular income tax rate (federal)
    long_term_rate: float = 0.15     # your long-term capital gains rate (federal)
    state_rate: float = 0.0          # your state's rate on capital gains, if it has one

    @property
    def taxed(self) -> bool:
        return self.account != "retirement"

    @classmethod
    def from_settings(cls, s: dict) -> "TaxSettings":
        t = s.get("taxes", {})
        return cls(account=t.get("account", "taxable"),
                   short_term_rate=float(t.get("short_term_rate", 22)) / 100,
                   long_term_rate=float(t.get("long_term_rate", 15)) / 100,
                   state_rate=float(t.get("state_rate", 0)) / 100)

    def describe(self) -> str:
        if not self.taxed:
            return "retirement account (no tax on trades)"
        state = f", state {self.state_rate * 100:g}%" if self.state_rate else ""
        return (f"taxable account: short-term {self.short_term_rate * 100:g}%, "
                f"long-term {self.long_term_rate * 100:g}%{state}")


# ---------------------------------------------------------------- matching sales to purchases
def realized_gains(trades: pd.DataFrame, final_prices: pd.Series | None = None, final_date=None) -> pd.DataFrame:
    """Match every sale to the shares it sold (oldest first) and work out each gain.

    `trades` has columns date, action (BUY/SELL), ticker, shares, price (the price actually
    paid/received, including trading costs). If `final_prices` is given, everything still held is
    "sold" at those prices on `final_date`, to show the tax if you cashed out at the end.
    Returns one row per matched piece: ticker, bought, sold, shares, cost, proceeds, gain, term,
    wash_sale (True if the loss was deferred).
    """
    lots: dict[str, deque] = {}            # ticker -> deque of [shares, cost per share, date bought]
    rows = []
    t = trades.copy()
    if not t.empty:
        t["date"] = pd.to_datetime(t["date"])
    buys_by_ticker = {k: g["date"].tolist() for k, g in t[t["action"] == "BUY"].groupby("ticker")} if len(t) else {}
    pending_wash: dict[str, list] = {}     # ticker -> [(sale date, disallowed loss)] waiting for a later buy

    def sell(ticker, qty, price, date, final=False):
        queue = lots.get(ticker, deque())
        while qty > 1e-9 and queue:
            lot = queue[0]
            take = min(qty, lot[0])
            cost, proceeds = take * lot[1], take * price
            gain = proceeds - cost
            held = (date - lot[2]).days
            row = {"ticker": ticker, "bought": lot[2], "sold": date, "shares": take, "cost": cost,
                   "proceeds": proceeds, "gain": gain, "term": "long" if held > LONG_TERM_DAYS else "short",
                   "wash_sale": False}
            if gain < 0 and not final:
                _maybe_wash(row, ticker, date, queue, take)
            rows.append(row)
            lot[0] -= take
            qty -= take
            if lot[0] <= 1e-9:
                queue.popleft()

    def _maybe_wash(row, ticker, date, queue, take):
        """Loss + same stock bought within 30 days before or after = wash sale."""
        window = pd.Timedelta(days=WASH_SALE_DAYS)
        # Bought within 30 days BEFORE, and those shares are still held (not the ones being sold now)?
        for other in list(queue)[1:]:
            if date - window <= other[2] <= date and other[0] > 1e-9:
                other[1] += -row["gain"] / other[0]     # add the loss to the replacement's cost
                row["gain"], row["wash_sale"] = 0.0, True
                return
        # Bought within 30 days AFTER? (We know the whole trade list, so we can look ahead.)
        if any(date < b <= date + window for b in buys_by_ticker.get(ticker, [])):
            pending_wash.setdefault(ticker, []).append((date, -row["gain"]))
            row["gain"], row["wash_sale"] = 0.0, True

    for tr in t.itertuples(index=False):
        if tr.action == "BUY":
            cost_per_share = tr.price
            waiting = pending_wash.get(tr.ticker, [])
            if waiting and tr.shares > 0:
                # Every deferred loss from the last 30 days moves into these replacement shares' cost
                due = [(d, loss) for d, loss in waiting if (tr.date - d).days <= WASH_SALE_DAYS]
                cost_per_share += sum(loss for _, loss in due) / tr.shares
                pending_wash[tr.ticker] = [w for w in waiting if w not in due]
            lots.setdefault(tr.ticker, deque()).append([float(tr.shares), float(cost_per_share), tr.date])
        else:
            sell(tr.ticker, float(tr.shares), float(tr.price), tr.date)

    if final_prices is not None:
        final_date = pd.Timestamp(final_date)
        for ticker, queue in list(lots.items()):
            held = sum(l[0] for l in queue)
            price = final_prices.get(ticker)
            if held > 1e-9 and price is not None and pd.notna(price):
                sell(ticker, held, float(price), final_date, final=True)

    return pd.DataFrame(rows, columns=["ticker", "bought", "sold", "shares", "cost", "proceeds", "gain",
                                       "term", "wash_sale"])


# ---------------------------------------------------------------- yearly tax
def yearly_tax(gains: pd.DataFrame, ts: TaxSettings) -> pd.DataFrame:
    """Tax for each calendar year, with netting, the $3,000 loss deduction and loss carry-forward.
    A negative tax means the losses reduced tax on your other income."""
    columns = ["year", "short_term", "long_term", "deducted_from_income", "carried_forward", "tax"]
    if gains.empty or not ts.taxed:
        return pd.DataFrame(columns=columns)
    g = gains.copy()
    g["year"] = pd.to_datetime(g["sold"]).dt.year
    rows, carry = [], 0.0
    for year in range(int(g["year"].min()), int(g["year"].max()) + 1):
        yg = g[g["year"] == year]
        st = yg.loc[yg["term"] == "short", "gain"].sum() - carry   # (simplified: carried losses count as short-term)
        lt = yg.loc[yg["term"] == "long", "gain"].sum()
        if st < 0 < lt:
            lt, st = lt + st, 0.0
        elif lt < 0 < st:
            st, lt = st + lt, 0.0
        deducted, carry = 0.0, 0.0
        if st + lt < 0:
            loss = -(st + lt)
            deducted = min(LOSS_DEDUCTION_LIMIT, loss)
            carry = loss - deducted
            tax = -deducted * (ts.short_term_rate + ts.state_rate)
            st = lt = 0.0
        else:
            tax = max(st, 0) * (ts.short_term_rate + ts.state_rate) + max(lt, 0) * (ts.long_term_rate + ts.state_rate)
        rows.append({"year": year, "short_term": st, "long_term": lt, "deducted_from_income": deducted,
                     "carried_forward": carry, "tax": tax})
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------- summaries
@dataclass
class AfterTax:
    value_before_tax: float
    total_tax: float
    short_term_gains: float
    long_term_gains: float
    wash_sales: int
    by_year: pd.DataFrame

    @property
    def value_after_tax(self) -> float:
        return self.value_before_tax - self.total_tax


def after_tax_trades(trades: pd.DataFrame, end_value: float, closes: pd.DataFrame, last_day,
                     ts: TaxSettings) -> AfterTax:
    """After-tax value of any list of trades (each purchase is its own tax lot) if everything
    still held were sold on `last_day`."""
    final_prices = closes.loc[:last_day].ffill().loc[last_day]
    gains = realized_gains(trades, final_prices, last_day)
    by_year = yearly_tax(gains, ts)
    return AfterTax(float(end_value), float(by_year["tax"].sum()) if len(by_year) else 0.0,
                    float(gains.loc[gains["term"] == "short", "gain"].sum()),
                    float(gains.loc[gains["term"] == "long", "gain"].sum()),
                    int(gains["wash_sale"].sum()), by_year)


def after_tax_strategy(result, closes: pd.DataFrame, ts: TaxSettings) -> AfterTax:
    """After-tax value of a backtest if you cashed out on its last day."""
    return after_tax_trades(result.trades, float(result.equity.iloc[-1]), closes, result.equity.index[-1], ts)


def after_tax_yardsticks(result, closes: pd.DataFrame, ts: TaxSettings) -> tuple[AfterTax, AfterTax]:
    """(your list evenly, SPY) after tax. With monthly deposits each purchase is its own lot,
    so recent deposits can still be short-term when you cash out."""
    if result.deposits is None:
        return after_tax_hold(result.values_benchmark, ts), after_tax_hold(result.benchmark, ts)
    last = result.equity.index[-1]
    return (after_tax_trades(result.values_benchmark_trades, float(result.values_benchmark.iloc[-1]), closes, last, ts),
            after_tax_trades(result.benchmark_trades, float(result.benchmark.iloc[-1]), closes, last, ts))


def after_tax_hold(values: pd.Series, ts: TaxSettings) -> AfterTax:
    """After-tax value of a buy-and-hold yardstick: one purchase at the start, one sale at the end."""
    start, end = float(values.iloc[0]), float(values.iloc[-1])
    held_days = (values.index[-1] - values.index[0]).days
    gains = pd.DataFrame([{"ticker": values.name, "bought": values.index[0], "sold": values.index[-1],
                           "shares": 1.0, "cost": start, "proceeds": end, "gain": end - start,
                           "term": "long" if held_days > LONG_TERM_DAYS else "short", "wash_sale": False}])
    by_year = yearly_tax(gains, ts)
    return AfterTax(end, float(by_year["tax"].sum()) if len(by_year) else 0.0,
                    end - start if held_days <= LONG_TERM_DAYS else 0.0,
                    end - start if held_days > LONG_TERM_DAYS else 0.0, 0, by_year)
