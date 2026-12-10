"""
broker_alpaca.py — send the strategy's picks to an Alpaca PAPER account.

Alpaca (alpaca.markets) is a brokerage with a free "paper trading" account:
a pretend account with fake money that behaves like a real one. Orders really
go through their system and fill at real market prices, so it's the closest
thing to live trading without risking anything.

SAFETY BY DESIGN
  * paper=True is hard-coded. This file cannot place real-money trades.
  * Nothing is sent without a preview first. The GUI and CLI both show the
    planned orders and need a separate confirm step.
  * Only tickers in the strategy's own list are touched. Anything else you
    hold in the paper account is left alone.
  * You set a budget. The plan never uses more than that, even though Alpaca
    paper accounts show extra "buying power" (margin, which is borrowed money).

SETUP
  1. Make a free account at alpaca.markets and open the Paper Trading dashboard.
  2. Generate API keys there (paper keys).
  3. Put them in a file named `.env` in this folder:
        ALPACA_API_KEY=your-key-id
        ALPACA_SECRET_KEY=your-secret
     `.env` is listed in .gitignore so it never ends up on GitHub.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).parent / ".env"
MIN_ORDER_DOLLARS = 1.00  # Alpaca's minimum for fractional (dollar-amount) orders


def _read_env_file():
    if not ENV_FILE.exists():
        return {}
    values = {}
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def get_keys():
    env = _read_env_file()
    key = os.environ.get("ALPACA_API_KEY") or env.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY") or env.get("ALPACA_SECRET_KEY")
    return key, secret


def keys_configured() -> bool:
    key, secret = get_keys()
    return bool(key and secret)


def get_client():
    try:
        from alpaca.trading.client import TradingClient
    except ImportError:
        raise RuntimeError("The Alpaca library isn't installed. Run:  pip install alpaca-py")
    key, secret = get_keys()
    if not (key and secret):
        raise RuntimeError("No Alpaca keys found. Add ALPACA_API_KEY and ALPACA_SECRET_KEY to a .env file "
                           "in the market-lab folder (see broker_alpaca.py for steps).")
    return TradingClient(key, secret, paper=True)  # paper=True: fake money only, always


def account_summary(client) -> dict:
    a = client.get_account()
    clock = client.get_clock()
    return {
        "Cash": float(a.cash),
        "Total value (equity)": float(a.equity),
        "Market open now": bool(clock.is_open),
        "Next open": str(clock.next_open),
    }


def positions(client) -> dict[str, dict]:
    out = {}
    for p in client.get_all_positions():
        out[p.symbol] = {
            "qty": float(p.qty),
            "market_value": float(p.market_value),
            "unrealized_pl": float(p.unrealized_pl),
        }
    return out


@dataclass
class PlannedOrder:
    ticker: str
    side: str          # "BUY", "SELL" or "CLOSE"
    dollars: float     # approximate dollar amount
    why: str


def plan_orders(picks, budget: float, current: dict[str, dict], managed: list[str]) -> list[PlannedOrder]:
    """Work out orders that move the managed part of the account to `budget`, split over `picks`.

    `picks` is either a list (split evenly) or {ticker: share of budget} from a strategy's targets().
    Pure math with no internet access, so it can be unit-tested.
    """
    if not isinstance(picks, dict):
        picks = {t: 1 / len(picks) for t in picks} if picks else {}
    plan = []
    managed = set(managed)

    for t, pos in sorted(current.items()):
        if t in managed and t not in picks:
            plan.append(PlannedOrder(t, "CLOSE", pos["market_value"], "No longer picked, so sell all of it"))

    for t, w in picks.items():
        target = budget * w
        min_trade = max(MIN_ORDER_DOLLARS, 0.05 * target)
        have = current.get(t, {}).get("market_value", 0.0)
        diff = target - have
        if abs(diff) < min_trade:
            continue
        if diff > 0:
            plan.append(PlannedOrder(t, "BUY", round(diff, 2), f"Top up to about ${target:,.2f}"))
        else:
            plan.append(PlannedOrder(t, "SELL", round(-diff, 2), f"Trim down to about ${target:,.2f}"))
    # Sells and closes first, so their cash is available for the buys
    return sorted(plan, key=lambda o: o.side == "BUY")


def submit_orders(client, plan: list[PlannedOrder]) -> list[str]:
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    results = []
    for o in plan:
        try:
            if o.side == "CLOSE":
                client.close_position(o.ticker)
                results.append(f"Closed {o.ticker}")
            else:
                req = MarketOrderRequest(
                    symbol=o.ticker,
                    notional=round(o.dollars, 2),     # a dollar amount, which allows fractional shares
                    side=OrderSide.BUY if o.side == "BUY" else OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,    # dollar-amount orders must be DAY orders
                )
                order = client.submit_order(order_data=req)
                results.append(f"{o.side} ${o.dollars:,.2f} of {o.ticker}: {order.status}")
        except Exception as e:  # keep going so one bad order doesn't block the rest
            results.append(f"{o.side} {o.ticker} failed: {e}")
    return results
