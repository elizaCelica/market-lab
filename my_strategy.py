"""
my_strategy.py — YOUR strategy. Edit freely; this file is meant for experimenting.

It starts as a working example called "Near the high": buy stocks trading close to
their highest price of the past year. The idea (a real, researched pattern): stocks
near their 52-week high often keep going, because investors hesitate to "buy at the
top", so good news gets priced in slowly.

HOW TO EXPERIMENT
  1. Change something below (start with the TRY THIS ideas).
  2. Save the file. In the browser, Streamlit shows "Source file changed". Click "Rerun".
     (Or run:  python main.py backtest --strategy mine)
  3. Run the tests to make sure it still works:  python -m unittest
     The look-ahead test automatically checks your strategy too: if you accidentally
     use future prices, it fails and tells you.
  If you make a mistake, the app keeps running and shows your error in the sidebar.

THE RULES OF THE ROAD
  * Only use backward-looking pandas tools: .shift(n) with n > 0, .rolling(...), .pct_change().
    Never .shift(-1): that's tomorrow's price, which the real you wouldn't know.
  * In _eligible, combine conditions with &, | and ~ (not `and`/`or`/`not`), and wrap
    each comparison in parentheses: (a > 0) & (b < 5).

------------------------------------------------------------------ TRY THIS
  1. Change max_gap_pct's default from 5 to 2: only stocks VERY close to their high.
  2. Remove the trend filter: in _eligible, delete  table["above_trend"] &
  3. Flip it into a "contrarian" strategy: rank by FARTHEST from the high
     (score = gap instead of -gap). Compare it with the original in the Compare tab.
  4. Add a new setting: copy one of the Param(...) lines, give it a new name, then use
     it as self.your_name in the code.
  5. Combine ideas: require momentum too, e.g. compute
        change = closes / closes.shift(63) - 1
     in _signals, return it as "signal", and require  (table["signal_%"] > 10)  in _eligible.
------------------------------------------------------------------
"""
from strategies import TREND, Param, Strategy


class MyStrategy(Strategy):
    key = "mine"                      # used on the command line:  --strategy mine
    name = "Near the high"            # shown in Advanced mode
    beginner_name = "My strategy"     # shown in Beginner mode
    beginner_summary = (
        "Your own strategy (edit my_strategy.py). Right now it buys stocks trading close to "
        "their highest price of the past year."
    )
    advanced_summary = "52-week-high proximity: rank by distance below the N-day high, require gap < X%."
    default_rebalance_days = 5

    # The settings. Each one becomes a slider in Advanced mode.
    # Param(name, label, default, min, max, help, grid-for-walk-forward, window=is-it-a-number-of-days)
    params = [
        Param("high_days", "High over (days)", 252, 20, 300,
              "Look for the highest price over this many trading days (252 = a year).", (126, 252)),
        Param("max_gap_pct", "Max distance below high (%)", 5, 1, 30,
              "Only buy if the price is within this % of the high.", (3, 5, 10), window=False),
        TREND,
        Param("top_n", "Stocks to hold", 3, 1, 10, "How many stocks to hold.", (), window=False),
    ]
    signal_label = "% below high"

    def _signals(self, closes):
        """Compute tables for ALL days at once. Each value on day T may only use prices up to day T."""
        high = closes.rolling(self.high_days, min_periods=self.high_days).max()   # highest close so far
        gap = closes / high - 1          # 0 = at the high, -0.05 = 5% below it
        return {
            "signal": gap,               # shown in the app as a % (the "signal" column)
            "score": -gap.abs(),         # higher = better. Here: closest to the high wins
            "trend_avg": self._trend_avg(closes),
        }

    def _eligible(self, table):
        """The yes/no rule. table["signal_%"] is the gap in %, e.g. -3.2."""
        return table["above_trend"] & (table["signal_%"] >= -self.max_gap_pct)

    def _skip_reason(self, row):
        if not row["above_trend"]:
            return f"Below its {self.trend}-day average, so it's skipped."
        return f"{abs(row['signal_%']):.1f}% below its high, more than the {self.max_gap_pct}% allowed."

    def _picked_reason(self, row):
        return f"Only {abs(row['signal_%']):.1f}% below its {self.high_days}-day high, among the closest."
