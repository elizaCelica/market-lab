"""
real_account.py — "what should I buy and sell today?" for YOUR real brokerage account.

The app doesn't connect to your broker. You tell it what you own (each purchase as a
"lot": ticker, shares, price paid, date bought) and how much cash you have. Then it:

  1. Checks whether today is a TRADE DAY for your strategy (by its schedule, counted from
     your last recorded trade).
  2. Works out the ORDERS that move your account to the strategy's targets, with the same
     rules as the backtest (sell first, skip trades too small to be worth it).
  3. Shows the TAX side of every sale: gain or loss, short- or long-term, estimated tax.
  4. TAX-AWARE (optional, on by default): if selling a winner would be taxed short-term but
     it turns long-term within N days (default 30), it suggests holding it a bit longer.
  5. Warns about WASH SALES: selling at a loss with a purchase of the same stock within 30 days.
  6. After you place the orders at your broker, "record" them so the app's records match.

MONTHLY MODE ("add money, never sell"): instead of rebalancing, the account gets new money once
a month and the app only says what to BUY with it, using exactly the backtest's buy_only rule
(money goes to this month's picks that are furthest below their fair share). Nothing is ever
sold, so there's no tax until you decide to sell, years from now.

Your holdings are saved in real_account.json in this folder. It's on your Mac only, and
it's listed in .gitignore so it never ends up on GitHub.

Estimates only: actual fill prices differ, and the tax shown per sale is that sale alone
(your yearly total also depends on your other gains and losses). Not tax or investment advice.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

import math

from backtest import buy_only, rebalance
from taxes import LONG_TERM_DAYS, WASH_SALE_DAYS, TaxSettings

ACCOUNT_FILE = Path(__file__).parent / "real_account.json"
LOT_COLUMNS = ["ticker", "shares", "cost_per_share", "bought"]


@dataclass
class RealAccount:
    strategy_key: str = "momentum"
    cash: float = 0.0
    lots: list = field(default_factory=list)      # [{"ticker", "shares", "cost_per_share", "bought"}]
    last_trade: str = ""                           # date of the last recorded strategy trade
    lot_method: str = "fifo"                       # "fifo" (oldest first) or "hifo" (highest cost first)
    tax_aware: bool = True
    wait_days: int = 30                            # hold a winner if it turns long-term within this many days
    whole_shares: bool = False
    rebalance_days: int = 0                        # 0 = the strategy's own schedule
    sales: list = field(default_factory=list)      # recorded sales, for wash-sale checks: {"ticker","date","gain"}
    mode: str = "rebalance"                        # "rebalance" (buy and sell on a schedule) or "monthly"
    monthly_amount: float = 0.0                    # monthly mode: dollars you add each month
    strategy_values: dict = field(default_factory=dict)   # frozen strategy settings (empty = the defaults)

    # ---- lots as a table (for the app's editable grid)
    def lots_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.lots, columns=LOT_COLUMNS)
        df["bought"] = pd.to_datetime(df["bought"])
        return df

    def set_lots(self, df: pd.DataFrame):
        df = df.dropna(subset=["ticker", "shares"]).copy()
        df = df[df["ticker"].astype(str).str.strip() != ""]
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
        df["shares"] = df["shares"].astype(float)
        df["cost_per_share"] = df["cost_per_share"].fillna(0).astype(float)
        df["bought"] = pd.to_datetime(df["bought"]).fillna(pd.Timestamp.today().normalize()).dt.strftime("%Y-%m-%d")
        self.lots = df[df["shares"] > 0][LOT_COLUMNS].to_dict("records")

    def shares(self) -> dict:
        out = {}
        for lot in self.lots:
            out[lot["ticker"]] = out.get(lot["ticker"], 0.0) + float(lot["shares"])
        return out


def load() -> RealAccount:
    if not ACCOUNT_FILE.exists():
        return RealAccount()
    data = json.loads(ACCOUNT_FILE.read_text())
    known = RealAccount.__dataclass_fields__
    return RealAccount(**{k: v for k, v in data.items() if k in known})


def account_strategy(acct: RealAccount, fallback=None):
    """The strategy this account follows, with the settings saved in the account. Saving them
    means fiddling with the sidebar later can't quietly change what your real money does."""
    from strategies import make_strategy

    if acct.strategy_values:
        try:
            return make_strategy(acct.strategy_key, **acct.strategy_values)
        except (ValueError, KeyError):
            pass
    return fallback if fallback is not None else make_strategy(acct.strategy_key)


def schedule_days(acct: RealAccount, strategy) -> int:
    return acct.rebalance_days or strategy.default_rebalance_days


def notify(message: str):
    """A Mac notification banner (does nothing on other systems)."""
    import subprocess
    import sys

    if sys.platform == "darwin":
        safe = message.replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "Market Lab"'], check=False)


def save(acct: RealAccount):
    ACCOUNT_FILE.write_text(json.dumps(asdict(acct), indent=1))


def lots_from_csv(file) -> pd.DataFrame:
    """Read holdings from a CSV with columns: ticker, shares, cost_per_share, bought (date).
    (Brokers' own exports use different column names; rename yours to match, or type them in.)"""
    df = pd.read_csv(file)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in LOT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV needs these columns: {', '.join(LOT_COLUMNS)} (missing: {', '.join(missing)})")
    return df[LOT_COLUMNS]


# ---------------------------------------------------------------- schedule
def trade_day_status(acct: RealAccount, trading_days: pd.DatetimeIndex, rebalance_days: int) -> dict:
    """Is the latest trading day a scheduled trade day? Counted in trading days since the last trade."""
    today = trading_days[-1]
    if not acct.last_trade:
        return {"trade_day": True, "since": None, "next": today, "why": "No trades recorded yet, so start now."}
    since = int((trading_days > pd.Timestamp(acct.last_trade)).sum())
    if since >= rebalance_days:
        return {"trade_day": True, "since": since, "next": today,
                "why": f"{since} trading days since your last trade (schedule: every {rebalance_days})."}
    nxt = today + pd.offsets.BDay(rebalance_days - since)   # approximate: ignores market holidays
    return {"trade_day": False, "since": since, "next": nxt,
            "why": f"{since} of {rebalance_days} trading days since your last trade."}


def monthly_status(acct: RealAccount, trading_days: pd.DatetimeIndex) -> dict:
    """Monthly mode: is it time for this month's purchase? Buy day = the first trading day of the
    month, and every day after it until you record this month's buys (in case you missed it)."""
    today = trading_days[-1]
    month = today.to_period("M")
    this_month = trading_days[trading_days.to_period("M") == month]
    first = this_month[0]
    day_of_month = len(this_month)            # 1 = today is the month's first trading day
    next_first = (today + pd.offsets.MonthBegin(1))
    next_first = next_first + pd.offsets.BDay(0)   # roll a weekend forward (ignores holidays)
    if acct.last_trade and pd.Timestamp(acct.last_trade).to_period("M") == month:
        return {"buy_day": False, "first_day": False, "day_of_month": day_of_month, "next": next_first,
                "why": f"You already made this month's purchase (on {acct.last_trade})."}
    if today == first:
        why = "Today is the first trading day of the month: time to add money and buy."
    else:
        why = (f"This month's purchase isn't recorded yet (the first trading day was {first.date()}). "
               "Buying a few days late is fine.")
    return {"buy_day": True, "first_day": today == first, "day_of_month": day_of_month, "next": today,
            "why": why}


# ---------------------------------------------------------------- lots used by a sale
def _lots_for_sale(acct: RealAccount, ticker: str, qty: float) -> list[tuple[dict, float]]:
    """Which lots a sale of `qty` shares would use, by the account's lot method."""
    lots = [l for l in acct.lots if l["ticker"] == ticker and l["shares"] > 0]
    key = (lambda l: -float(l["cost_per_share"])) if acct.lot_method == "hifo" else (lambda l: l["bought"])
    used = []
    for lot in sorted(lots, key=key):
        if qty <= 1e-9:
            break
        take = min(qty, float(lot["shares"]))
        used.append((lot, take))
        qty -= take
    return used


def _sale_tax_rows(acct, ticker, qty, price, today, tax: TaxSettings) -> list[dict]:
    rows = []
    for lot, take in _lots_for_sale(acct, ticker, qty):
        bought = pd.Timestamp(lot["bought"])
        held = (today - bought).days
        gain = take * (price - float(lot["cost_per_share"]))
        term = "long" if held > LONG_TERM_DAYS else "short"
        rate = (tax.long_term_rate if term == "long" else tax.short_term_rate) + tax.state_rate
        rows.append({"ticker": ticker, "shares": take, "bought": bought.date(), "days_held": held, "term": term,
                     "gain": gain, "est_tax": gain * rate if tax.taxed else 0.0,
                     "days_to_long_term": max(0, LONG_TERM_DAYS + 1 - held) if term == "short" else 0})
    return rows


# ---------------------------------------------------------------- the plan
@dataclass
class Plan:
    orders: pd.DataFrame          # action, ticker, shares, est_price, dollars, est_tax, note
    sale_details: pd.DataFrame    # per-lot tax detail for every sale
    held_back: pd.DataFrame       # tax-aware: sales postponed, and why
    total_value: float
    target_weights: dict


def plan_trades(acct: RealAccount, strategy, closes: pd.DataFrame, tax: TaxSettings,
                sizing_method="equal", vol=None, cost_bps=5.0) -> Plan:
    """Orders that move the account to the strategy's targets, with tax details and warnings."""
    day = closes.index[-1]
    prices = closes.iloc[-1]
    universe = [c for c in closes.columns]
    prepared = strategy.prepare(closes[universe])
    targets = strategy.targets(closes[universe], prepared, day, sizing_method, vol)
    held = acct.shares()
    total = acct.cash + sum(q * float(prices.get(t, float("nan"))) for t, q in held.items()
                            if pd.notna(prices.get(t)))

    def simulate(tgts):
        shares, trades = dict(held), []
        rebalance(day, tgts, prices, acct.cash, shares, trades, cost_bps / 10_000, not acct.whole_shares)
        return trades

    trades = simulate(targets)

    # Tax-aware: keep winners that turn long-term soon, then re-plan around them
    held_back = []
    if tax.taxed and acct.tax_aware:
        locked = {}
        for d, action, t, qty, fill, value in trades:
            if action != "SELL":
                continue
            rows = _sale_tax_rows(acct, t, qty, float(prices[t]), day, tax)
            soon = [r for r in rows if r["term"] == "short" and r["gain"] > 0 and r["days_to_long_term"] <= acct.wait_days]
            if soon:
                saving = sum(r["gain"] for r in soon) * (tax.short_term_rate - tax.long_term_rate)
                wait = max(r["days_to_long_term"] for r in soon)
                locked[t] = held[t] * float(prices[t]) / total
                held_back.append({"ticker": t, "wait_days": wait, "est_tax_saved": saving,
                                  "why": f"Selling now is short-term. Waiting {wait} days makes it long-term, "
                                         f"saving about ${saving:,.2f} in tax."})
        if locked:
            free = 1 - sum(locked.values())
            others = {t: w for t, w in targets.items() if t not in locked}
            scale = min(1.0, free / sum(others.values())) if others else 0.0
            targets = {**{t: w * scale for t, w in others.items()}, **locked}
            trades = simulate(targets)

    orders, details = [], []
    recent_loss_sales = {s["ticker"] for s in acct.sales
                         if s["gain"] < 0 and (day - pd.Timestamp(s["date"])).days <= WASH_SALE_DAYS}
    for d, action, t, qty, fill, value in trades:
        note, est_tax = "", 0.0
        if action == "SELL":
            rows = _sale_tax_rows(acct, t, qty, float(prices[t]), day, tax)
            details += rows
            est_tax = sum(r["est_tax"] for r in rows)
            gain = sum(r["gain"] for r in rows)
            terms = {r["term"] for r in rows}
            note = f"{'loss' if gain < 0 else 'gain'} ${abs(gain):,.2f}, " + " + ".join(sorted(terms)) + "-term"
            recent_buys = [l for l in acct.lots if l["ticker"] == t
                           and (day - pd.Timestamp(l["bought"])).days <= WASH_SALE_DAYS]
            if gain < 0 and recent_buys:
                note += ". Wash sale: you bought this within 30 days, so the loss is postponed"
            elif gain < 0:
                note += f". Don't buy {t} again for 30 days, or the loss is postponed (wash sale)"
        else:
            note = "new purchase"
            if t in recent_loss_sales:
                note += (f". Wash sale: you sold {t} at a loss within 30 days, so that loss gets added to "
                         f"these shares' cost")
        orders.append({"action": action, "ticker": t, "shares": qty, "est_price": float(prices[t]),
                       "dollars": qty * float(prices[t]), "est_tax": est_tax, "note": note})

    return Plan(pd.DataFrame(orders, columns=["action", "ticker", "shares", "est_price", "dollars", "est_tax", "note"]),
                pd.DataFrame(details), pd.DataFrame(held_back, columns=["ticker", "wait_days", "est_tax_saved", "why"]),
                total, targets)


def plan_monthly(acct: RealAccount, strategy, closes: pd.DataFrame, deposit: float,
                 sizing_method="equal", vol=None, cost_bps=5.0) -> Plan:
    """Monthly mode: BUY orders only, spending the account's cash plus this month's deposit the
    same way the backtest's never-sell mode does (backtest.buy_only)."""
    day = closes.index[-1]
    prices = closes.iloc[-1]
    prepared = strategy.prepare(closes)
    targets = strategy.targets(closes, prepared, day, sizing_method, vol)
    held = acct.shares()
    value = sum(q * float(prices[t]) for t, q in held.items() if t in prices.index and pd.notna(prices[t]))
    spendable = acct.cash + deposit
    shares, trades = dict(held), []
    buy_only(day, targets, prices, spendable, shares, trades, cost_bps / 10_000, not acct.whole_shares)

    recent_loss_sales = {s["ticker"] for s in acct.sales
                         if s["gain"] < 0 and (day - pd.Timestamp(s["date"])).days <= WASH_SALE_DAYS}
    orders = []
    for d, action, t, qty, fill, cost in trades:
        dollars = math.floor(cost * 100) / 100 if not acct.whole_shares else cost
        note = "adding to a stock you own" if held.get(t) else "new stock for you"
        if t in recent_loss_sales:
            note += ". Wash sale: you sold it at a loss within 30 days"
        orders.append({"action": "BUY", "ticker": t, "shares": dollars / fill if not acct.whole_shares else qty,
                       "est_price": fill, "dollars": dollars, "est_tax": 0.0, "note": note})
    orders = pd.DataFrame(orders, columns=["action", "ticker", "shares", "est_price", "dollars", "est_tax", "note"])
    orders = orders.sort_values("dollars", ascending=False, ignore_index=True)
    empty = pd.DataFrame(columns=["ticker", "wait_days", "est_tax_saved", "why"])
    return Plan(orders, pd.DataFrame(), empty, value + spendable, targets)


def record_monthly(acct: RealAccount, orders: pd.DataFrame, day, deposit: float) -> RealAccount:
    """After placing this month's buys: add the deposit to cash, then record the purchases."""
    acct.cash += float(deposit)
    record_trades(acct, orders, day)
    acct.cash = round(max(acct.cash, 0.0), 2)   # leftover cents stay as cash for next month
    acct.last_trade = str(pd.Timestamp(day).date())
    return acct


def record_trades(acct: RealAccount, orders: pd.DataFrame, day) -> RealAccount:
    """Update the holdings after you've placed the orders (at the estimated prices; edit the
    holdings table afterwards if your actual prices differed)."""
    day = pd.Timestamp(day)
    for o in orders.itertuples(index=False):
        if o.action == "SELL":
            for lot, take in _lots_for_sale(acct, o.ticker, float(o.shares)):
                gain = take * (float(o.est_price) - float(lot["cost_per_share"]))
                acct.sales.append({"ticker": o.ticker, "date": str(day.date()), "gain": gain})
                lot["shares"] = float(lot["shares"]) - take
            acct.cash += float(o.shares) * float(o.est_price)
        else:
            acct.lots.append({"ticker": o.ticker, "shares": float(o.shares), "cost_per_share": float(o.est_price),
                              "bought": str(day.date())})
            acct.cash -= float(o.shares) * float(o.est_price)
    acct.lots = [l for l in acct.lots if float(l["shares"]) > 1e-9]
    acct.sales = [s for s in acct.sales if (day - pd.Timestamp(s["date"])).days <= 60]   # keep recent only
    acct.last_trade = str(day.date())
    return acct
