"""
screens.py — exclusion screens: companies and funds you don't want to own.

Excluding whole industries ("negative screening") is the most common approach in sustainable
investing. This file has one built-in screen, weapons and defense, plus your own exclude list.
The screen is off unless you turn it on (sidebar, or [values] in my_settings.toml).

How a stock gets filtered out, in order:
  1. It's on one of the built-in lists below (checked by hand).
  2. Yahoo Finance labels its industry "Aerospace & Defense".
  3. "Strict" mode: broad funds that hold *some* defense companies among many others.
  4. Anything you add to your own "always exclude" list.

Where the line is drawn, and why:
  * Excluded: companies whose main business is weapons, military equipment or defense
    contracting, gun and ammunition makers, and funds built around them.
  * NOT excluded by default: huge companies with a defense contract as a small side
    business (for example cloud contracts held by Microsoft, Amazon and Google).
    Almost every large company sells *something* to a government. If you want any of
    them out too, add them to your own exclude list.
  * Government-related things like Treasury bond funds (TLT) are kept.
  * SPY is still used as the yardstick in comparisons. It holds defense companies,
    but the app never buys it; it only measures against it.

To change the lists, edit the dictionaries below. Each entry has a reason that shows in the app.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

WEAPONS = "Military & weapons"
BROAD = "Broad fund holding defense companies"
CUSTOM = "Your exclude list"

DEFENSE_COMPANIES = {
    "LMT": "Lockheed Martin: fighter jets, missiles",
    "RTX": "RTX (Raytheon): missiles, military systems",
    "NOC": "Northrop Grumman: bombers, missiles, military systems",
    "GD": "General Dynamics: tanks, submarines",
    "LHX": "L3Harris: military communications and systems",
    "HII": "Huntington Ingalls: warships",
    "BA": "Boeing: large military aircraft and weapons business",
    "GE": "GE Aerospace: military jet engines, a top holding of defense funds",
    "TXT": "Textron: military helicopters and vehicles",
    "HWM": "Howmet Aerospace: military aircraft parts, a top holding of defense funds",
    "TDG": "TransDigm: military aircraft components",
    "HEI": "HEICO: defense electronics and aircraft parts",
    "CW": "Curtiss-Wright: defense and naval systems",
    "BWXT": "BWX Technologies: naval nuclear reactors",
    "LDOS": "Leidos: defense contracting",
    "BAH": "Booz Allen Hamilton: defense and intelligence contracting",
    "CACI": "CACI: defense and intelligence contracting",
    "SAIC": "SAIC: defense contracting",
    "KTOS": "Kratos: military drones and defense systems",
    "AVAV": "AeroVironment: military drones",
    "MRCY": "Mercury Systems: defense electronics",
    "PLTR": "Palantir: major military and intelligence software contractor",
    "AXON": "Axon: TASER weapons",
    "RGR": "Sturm Ruger: firearms",
    "SWBI": "Smith & Wesson: firearms",
    "OLN": "Olin: Winchester ammunition",
}

DEFENSE_FUNDS = {
    "ITA": "iShares U.S. Aerospace & Defense ETF",
    "PPA": "Invesco Aerospace & Defense ETF",
    "XAR": "SPDR S&P Aerospace & Defense ETF",
    "SHLD": "Global X Defense Tech ETF",
    "EUAD": "Select STOXX Europe Aerospace & Defense ETF",
    "MISL": "First Trust Indxx Aerospace & Defense ETF",
    "DFEN": "Direxion leveraged aerospace & defense fund",
}

BROAD_FUNDS = {
    "IWM": "Holds ~2,000 small US companies, including some defense contractors and gun makers",
    "QQQ": "Holds the 100 largest Nasdaq companies, including some with major defense businesses",
    "SPY": "Holds the S&P 500, including the biggest defense contractors",
    "VOO": "Holds the S&P 500, including the biggest defense contractors",
    "IVV": "Holds the S&P 500, including the biggest defense contractors",
    "VTI": "Holds the whole US market, including defense contractors",
    "DIA": "Holds the Dow 30, which includes defense contractors",
    "XLI": "Industrials fund with large defense holdings",
}

# Tickers checked by hand as not belonging to any category above, so no lookup is needed
CHECKED_OK = {"AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "V", "UNH", "XOM",
              "JNJ", "PG", "HD", "COST", "KO", "TLT", "GLD"}


@dataclass
class ValuesFilter:
    no_weapons: bool = True
    strict_funds: bool = True               # also skip broad funds that hold some defense companies
    always_exclude: tuple = field(default_factory=tuple)

    def describe(self) -> str:
        parts = []
        if self.no_weapons:
            parts.append("no weapons/defense" + (" (strict)" if self.strict_funds else ""))
        if self.always_exclude:
            parts.append(f"{len(self.always_exclude)} custom exclusion(s)")
        return ", ".join(parts) or "off"


def apply_filter(tickers, vf: ValuesFilter, profiles: dict | None = None):
    """Split `tickers` into (kept, excluded). `excluded` is a DataFrame: ticker, category, reason.

    `profiles` maps ticker -> {"industry", "name", "kind"} from Yahoo (optional, see lookup_profiles).
    """
    profiles = profiles or {}
    custom = {t.upper() for t in vf.always_exclude}
    kept, out = [], []
    for t in dict.fromkeys(t.upper() for t in tickers):  # de-duplicate, keep order
        p = profiles.get(t) or {}
        name = (p.get("name") or "").lower()
        hit = None
        if t in custom:
            hit = (CUSTOM, "You added this to your exclude list")
        elif vf.no_weapons and t in DEFENSE_COMPANIES:
            hit = (WEAPONS, DEFENSE_COMPANIES[t])
        elif vf.no_weapons and t in DEFENSE_FUNDS:
            hit = (WEAPONS, DEFENSE_FUNDS[t])
        elif vf.no_weapons and p.get("industry") == "Aerospace & Defense":
            hit = (WEAPONS, f"Yahoo lists its industry as Aerospace & Defense ({p.get('name', t)})")
        elif vf.no_weapons and ("defense" in name or "defence" in name) and p.get("kind") == "ETF":
            hit = (WEAPONS, f"Defense-focused fund ({p.get('name')})")
        elif vf.no_weapons and vf.strict_funds and t in BROAD_FUNDS:
            hit = (BROAD, BROAD_FUNDS[t])

        if hit:
            out.append({"ticker": t, "category": hit[0], "reason": hit[1]})
        else:
            kept.append(t)
    return kept, pd.DataFrame(out, columns=["ticker", "category", "reason"])


def needs_lookup(tickers) -> list[str]:
    known = set(DEFENSE_COMPANIES) | set(DEFENSE_FUNDS) | set(BROAD_FUNDS) | CHECKED_OK
    return [t for t in tickers if t.upper() not in known]


# ---------------------------------------------------------------- Yahoo lookups for unknown tickers
PROFILE_CACHE = Path(__file__).parent / "data_cache" / "profiles.json"
PROFILE_MAX_AGE_DAYS = 30


def lookup_profiles(tickers, timeout_seconds=45) -> dict:
    """Ask Yahoo what each unknown ticker is (industry, name, stock or fund). Cached for 30 days.

    If Yahoo doesn't answer, the result is simply missing and the built-in lists still apply.
    """
    tickers = [t.upper() for t in needs_lookup(tickers)]
    cache = {}
    if PROFILE_CACHE.exists():
        try:
            cache = json.loads(PROFILE_CACHE.read_text())
        except ValueError:
            cache = {}
    fresh = {t: v for t, v in cache.items() if time.time() - v.get("checked", 0) < PROFILE_MAX_AGE_DAYS * 86400}
    missing = [t for t in tickers if t not in fresh]

    if missing:
        found = {}

        def work():
            try:
                import yfinance as yf
                for t in missing:
                    try:
                        info = yf.Ticker(t).info or {}
                        found[t] = {"industry": info.get("industry"),
                                    "name": info.get("longName") or info.get("shortName") or t,
                                    "kind": info.get("quoteType"), "checked": time.time()}
                    except Exception:
                        pass
            except ImportError:
                pass

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(timeout_seconds)
        fresh.update(dict(found))  # copy: a timed-out thread might still be adding entries
        PROFILE_CACHE.parent.mkdir(exist_ok=True)
        PROFILE_CACHE.write_text(json.dumps(fresh, indent=1))
    return {t: fresh[t] for t in tickers if t in fresh}
