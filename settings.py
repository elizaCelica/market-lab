"""
settings.py — reads (and writes) my_settings.toml, your personal defaults.

my_settings.toml is a plain text file you can open in any editor. The app reads it
every time it runs, so a change shows up after a Rerun in the browser.

If the file has a typo, the app falls back to the built-in defaults and shows the
error message, so nothing breaks while you fix it.
"""
from __future__ import annotations

import copy
import tomllib
from pathlib import Path

from strategies import UNIVERSE

SETTINGS_FILE = Path(__file__).parent / "my_settings.toml"

DEFAULTS = {
    "general": {"amount": 500, "strategy": "momentum", "sizing": "equal", "years": 3,
                "cost_bps": 5.0, "whole_shares": False},
    "stocks": {"universe": "custom", "list": list(UNIVERSE)},
    "sec": {"contact": ""},
    "values": {"skip_weapons": False, "strict_funds": True, "always_exclude": []},
    "luck_test": {"runs": 200},
    "notifications": {"trade_day": True},
    "taxes": {"account": "taxable", "short_term_rate": 22, "long_term_rate": 15, "state_rate": 0},
    "daily": {"strategies": ["momentum", "dip", "combo"], "budget": 1000},
    "params": {},   # optional strategy settings, e.g. params.momentum.lookback = 126
}


def load() -> tuple[dict, str | None]:
    """Return (settings, error message or None). Missing entries are filled from DEFAULTS."""
    merged = copy.deepcopy(DEFAULTS)
    if not SETTINGS_FILE.exists():
        save(merged)
        return merged, None
    try:
        with open(SETTINGS_FILE, "rb") as f:
            user = tomllib.load(f)
    except (tomllib.TOMLDecodeError, OSError) as e:
        return merged, f"my_settings.toml couldn't be read ({e}). Using built-in defaults until it's fixed."
    for section, values in user.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    if any(section not in user for section in DEFAULTS if section != "params"):
        save(merged)   # file came from an older version: add the new sections, keeping your values
    return merged, None


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def save(s: dict):
    """Write settings back to my_settings.toml, with the explanatory notes."""
    g, st, v, lt, d, sec = s["general"], s["stocks"], s["values"], s["luck_test"], s["daily"], s["sec"]
    tx = s["taxes"]
    stock_lines = ",\n    ".join(", ".join(_toml_value(t) for t in st["list"][i:i + 8])
                                 for i in range(0, len(st["list"]), 8))
    text = f'''# Market Lab settings: your personal defaults.
# Edit in any plain-text editor (in TextEdit: Format > Make Plain Text), save,
# then click "Rerun" in the browser. Lines starting with # are notes.
# If something here has a typo, the app uses built-in defaults and tells you what's wrong.

[general]
amount = {_toml_value(g["amount"])}            # dollars to test with
strategy = {_toml_value(g["strategy"])}   # momentum, dip, combo, quality, drift, factors, team, or mine
sizing = {_toml_value(g["sizing"])}         # equal, or inverse_vol (less money in jumpy stocks)
years = {_toml_value(g["years"])}              # test period in Beginner mode: 1, 2, 3, 5 or 10
cost_bps = {_toml_value(g["cost_bps"])}         # trading cost per trade, in basis points (5 = 0.05%)
whole_shares = {_toml_value(g["whole_shares"])}   # true = no fractional shares

[stocks]
# Which stocks the strategies choose from. The exclusions below still apply.
#   "custom" = the list below,  "sp500" = every S&P 500 company (about 500)
universe = {_toml_value(st.get("universe", "custom"))}
list = [
    {stock_lines},
]

[values]
# Exclusion screens: industries and tickers no strategy may buy.
skip_weapons = {_toml_value(v["skip_weapons"])}      # weapons and defense companies, and defense funds
strict_funds = {_toml_value(v["strict_funds"])}      # also broad funds holding some defense companies (IWM, QQQ...)
always_exclude = {_toml_value(v["always_exclude"])}    # your own list, e.g. ["MSFT", "AMZN"]

[sec]
# The SEC (free official company data) requires a name and email on every request.
# Needed for: Quality + momentum, Earnings drift, and the earnings-avoidance filter.
contact = {_toml_value(sec.get("contact", ""))}   # e.g. "Your Name you@example.com"

[taxes]
# Used for the after-tax estimates (a learning estimate, not tax advice).
account = {_toml_value(tx["account"])}      # "taxable" (regular brokerage) or "retirement" (IRA/401k: no tax)
short_term_rate = {_toml_value(tx["short_term_rate"])}   # % on gains held 1 year or less = your income tax rate
long_term_rate = {_toml_value(tx["long_term_rate"])}    # % on gains held more than 1 year (0, 15 or 20 by income)
state_rate = {_toml_value(tx["state_rate"])}         # % your state charges on capital gains (some charge 0)

[notifications]
trade_day = {_toml_value(s["notifications"]["trade_day"])}   # Mac notification when your real account has a trade day (needs the daily run)

[luck_test]
runs = {_toml_value(lt["runs"])}   # how many random pickers ("monkeys") to race against

[daily]
# The daily auto-run (daily_run.py) keeps one paper account per strategy listed here.
strategies = {_toml_value(d["strategies"])}
budget = {_toml_value(d["budget"])}   # pretend dollars each paper account starts with

# Optional: change a strategy's settings everywhere. Uncomment (remove the #) and edit.
# Every strategy also accepts  regime_filter = 1  (cash in market downtrends) and
# avoid_earnings_days = 5  (skip stocks with earnings coming up).
# [params.momentum]
# lookback = 126
# top_n = 5
# regime_filter = 1
'''
    for key, values in (s.get("params") or {}).items():
        if values:
            text += f"\n[params.{key}]\n" + "".join(f"{k} = {_toml_value(x)}\n" for k, x in values.items())
    SETTINGS_FILE.write_text(text)


# ---------------------------------------------------------------- helpers shared by the app and scripts
def build_strategy(key: str, s: dict):
    """The strategy `key` with any [params.<key>] overrides from the settings file applied."""
    from strategies import make_strategy

    overrides = (s.get("params") or {}).get(key, {})
    try:
        return make_strategy(key, **overrides), None
    except ValueError as e:
        return make_strategy(key), f"Ignoring [params.{key}] in my_settings.toml: {e}"


def stock_universe(s: dict, demo: bool, kind: str | None = None):
    """(tickers before exclusions, known profiles, note) from [stocks] in the settings."""
    from universe import get_universe

    return get_universe(kind or s["stocks"].get("universe", "custom"), s["stocks"]["list"], demo)


def configure_sec(s: dict):
    import sec_data

    sec_data.set_contact(s.get("sec", {}).get("contact", ""))


def values_filter(s: dict):
    from screens import ValuesFilter

    v = s["values"]
    return ValuesFilter(no_weapons=bool(v["skip_weapons"]),
                        strict_funds=bool(v["strict_funds"]),
                        always_exclude=tuple(t.upper() for t in v["always_exclude"]))
