"""
paper_account.py — a pretend account that follows a strategy forward, one trading day at a time.

This is the most honest test of all: every decision is made with only the data that
existed that evening, and the results pile up into a real track record. No backtest,
no hindsight.

Each strategy gets its own account, saved as a small JSON file in paper_accounts/
(open one in a text editor to see exactly what's stored). Each run:
  1. Values the account at the latest closing prices.
  2. On rebalance days, trades toward the strategy's targets (same rules as the backtest).
  3. Records the day's value next to two yardsticks: SPY, and your filtered list bought evenly.
Running it twice on the same day does nothing the second time, so it's safe to re-run.

One simplification: trades are priced at the day's close (plus the trading cost), since the
run happens in the evening. In real life you'd place the order that evening and it would
fill at the next morning's price.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

import sizing
from backtest import rebalance
from strategies import BENCHMARK, Strategy

ACCOUNTS_DIR = Path(__file__).parent / "paper_accounts"


@dataclass
class PaperAccount:
    strategy_key: str
    strategy_settings: dict
    sizing_method: str
    budget: float
    cash: float
    shares: dict = field(default_factory=dict)
    started: str = ""
    last_rebalance: str = ""
    spy_start: float = 0.0
    list_shares: dict = field(default_factory=dict)   # the "your list, evenly" yardstick's holdings
    history: list = field(default_factory=list)       # one row per day: date, value, spy_value, list_value
    trades: list = field(default_factory=list)


def account_path(key: str, demo: bool) -> Path:
    return ACCOUNTS_DIR / f"{key}{'_demo' if demo else ''}.json"


def load(key: str, demo: bool) -> PaperAccount | None:
    path = account_path(key, demo)
    if not path.exists():
        return None
    return PaperAccount(**json.loads(path.read_text()))


def save(acct: PaperAccount, demo: bool):
    ACCOUNTS_DIR.mkdir(exist_ok=True)
    account_path(acct.strategy_key, demo).write_text(json.dumps(asdict(acct), indent=1))


def reset(key: str, demo: bool):
    path = account_path(key, demo)
    if path.exists():
        path.unlink()


def run_day(strategy: Strategy, closes: pd.DataFrame, budget: float, sizing_method="equal",
            cost_bps=5.0, rebalance_days=None, demo=False) -> str:
    """Advance one strategy's paper account to the latest close. Returns a one-line summary.

    `closes` must include the strategy's stock list plus SPY, with enough history for its signals.
    """
    rebalance_days = rebalance_days or strategy.default_rebalance_days
    day = closes.index[-1]
    today = str(day.date())
    universe = [c for c in closes.columns if c != BENCHMARK]
    prices = closes.loc[day]
    cost = cost_bps / 10_000

    acct = load(strategy.key, demo)
    if acct is None:
        listed = prices[universe].dropna()
        acct = PaperAccount(strategy.key, dict(strategy.values), sizing_method, budget, cash=float(budget),
                            started=today, spy_start=float(prices[BENCHMARK]),
                            list_shares={t: budget / len(listed) / p for t, p in listed.items()})
    if acct.history and acct.history[-1]["date"] == today:
        return f"{strategy.beginner_name}: already up to date for {today}."

    # Rebalance if it's the first day or enough trading days have passed
    days_since = (len(closes.loc[pd.Timestamp(acct.last_rebalance):].index) - 1) if acct.last_rebalance else None
    did_trade = ""
    if days_since is None or days_since >= rebalance_days:
        prepared = strategy.prepare(closes[universe])
        vol = sizing.volatility(closes[universe]) if sizing_method != "equal" else None
        targets = strategy.targets(closes[universe], prepared, day, sizing_method, vol)
        trades = []
        acct.cash = rebalance(day, targets, prices, acct.cash, acct.shares, trades, cost, fractional=True)
        acct.trades += [list(map(str, t)) for t in trades]
        acct.last_rebalance = today
        did_trade = f", {len(trades)} trade(s)" if trades else ", no changes needed"

    value = acct.cash + sum(q * float(prices[t]) for t, q in acct.shares.items() if pd.notna(prices.get(t)))
    acct.history.append({
        "date": today,
        "value": round(value, 2),
        "spy_value": round(acct.budget * float(prices[BENCHMARK]) / acct.spy_start, 2),
        "list_value": round(sum(q * float(prices[t]) for t, q in acct.list_shares.items()
                                if pd.notna(prices.get(t))), 2),
        "holdings": ", ".join(sorted(acct.shares)) or "cash",
    })
    save(acct, demo)
    change = value / acct.budget - 1
    return (f"{strategy.beginner_name}: ${value:,.2f} ({change * 100:+.1f}% since {acct.started}){did_trade}. "
            f"Holding: {acct.history[-1]['holdings']}.")


def history_frame(key: str, demo: bool) -> pd.DataFrame | None:
    acct = load(key, demo)
    if not acct or not acct.history:
        return None
    df = pd.DataFrame(acct.history)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")
