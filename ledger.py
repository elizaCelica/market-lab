"""
ledger.py — paper (pretend) purchases going forward.

"Save" writes today's suggested buys into a CSV file, as if you had bought
them. Days or weeks later, "check" looks up current prices and shows how
those pretend purchases did, next to what the same money would have done in SPY.

This is the honest test: a backtest can be accidentally tuned to the past,
but nobody can tune to a future that hasn't happened yet.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from strategies import BENCHMARK

HERE = Path(__file__).parent
COLUMNS = ["batch", "strategy", "date", "ticker", "shares", "price", "cost"]


def ledger_path(demo: bool) -> Path:
    return HERE / ("paper_trades_demo.csv" if demo else "paper_trades.csv")


def plan_purchase(rank_table: pd.DataFrame, cash: float, whole_shares: bool = False) -> pd.DataFrame:
    """Split `cash` across the picked stocks by their "weight" (from the sizing method), at the latest price.
    Weights that add up to less than 1 leave the rest in cash."""
    picks = rank_table[rank_table["picked"]]
    if picks.empty:
        return pd.DataFrame(columns=["ticker", "shares", "price", "cost"])
    weights = picks["weight"] if "weight" in picks else pd.Series(1 / len(picks), index=picks.index)
    rows = []
    for t, row in picks.iterrows():
        qty = cash * weights[t] / row["price"]
        if whole_shares:
            qty = math.floor(qty)
        rows.append({"ticker": t, "shares": qty, "price": float(row["price"]), "cost": qty * row["price"]})
    return pd.DataFrame(rows)


def save_batch(plan: pd.DataFrame, day, strategy_name: str, demo: bool) -> str:
    batch = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new = plan[plan["shares"] > 0].copy()
    new["batch"], new["strategy"], new["date"] = batch, strategy_name, pd.Timestamp(day).normalize()
    new = new[COLUMNS]
    path = ledger_path(demo)
    if path.exists():
        new = pd.concat([load_ledger(demo), new], ignore_index=True)
    # Always write dates the same way (YYYY-MM-DD). Mixing "2026-11-30" and
    # "2026-11-30 00:00:00" in one column is what broke loading before.
    new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    new.to_csv(path, index=False)
    return batch


def load_ledger(demo: bool) -> pd.DataFrame:
    path = ledger_path(demo)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    if "strategy" not in df.columns:  # files made by the first version of the app
        df["strategy"] = "Ride the winners"
    # format="mixed" reads each date on its own, so files saved by the earlier version still load
    df["date"] = pd.to_datetime(df["date"], format="mixed").dt.normalize()
    return df[COLUMNS]


def clear_ledger(demo: bool):
    path = ledger_path(demo)
    if path.exists():
        path.unlink()


def evaluate(ledger: pd.DataFrame, closes: pd.DataFrame):
    """Value every paper purchase at the latest close.

    Returns (positions, batches): one row per stock bought, and one row per batch with an SPY comparison.
    """
    latest = closes.iloc[-1]
    pos = ledger.copy()
    pos["price_now"] = pos["ticker"].map(latest)
    pos["value_now"] = pos["shares"] * pos["price_now"]
    pos["gain_$"] = pos["value_now"] - pos["cost"]
    pos["gain_%"] = pos["gain_$"] / pos["cost"] * 100

    batches = []
    for batch, g in pos.groupby("batch", sort=False):
        bought_on = g["date"].iloc[0]
        spy_then = closes[BENCHMARK].asof(bought_on)
        spy_ret = latest[BENCHMARK] / spy_then - 1
        cost, value = g["cost"].sum(), g["value_now"].sum()
        batches.append({
            "batch": batch,
            "strategy": g["strategy"].iloc[0],
            "prices from": bought_on.date(),
            "stocks": ", ".join(g["ticker"]),
            "cost": cost,
            "value_now": value,
            "gain_%": (value / cost - 1) * 100,
            f"{BENCHMARK} same money": cost * (1 + spy_ret),
            f"{BENCHMARK} gain_%": spy_ret * 100,
        })
    return pos, pd.DataFrame(batches)
