# Tinkering with Market Lab

This guide is for changing things yourself: where everything lives, how to experiment safely, and some exercises to get started.

## 1. Set up a safety net first (2 minutes)

Git lets you undo any experiment. In Terminal, in the market-lab folder:

```bash
git init
git add -A
git commit -m "Starting point"
```

Then, before trying something:

```bash
git checkout -b try-something     # a separate "branch" for the experiment
# ...edit files...
git diff                           # see exactly what you changed
git add -A && git commit -m "Tried X"
git checkout main                  # back to the original (the experiment is saved on its branch)
git restore .                      # or: throw away uncommitted changes
```

(If `git checkout main` complains, your default branch may be called `master`. `git branch` shows the names.)

## 2. The edit → see loop

1. Keep the app running (`python -m streamlit run app.py`).
2. Edit a file in any editor (VS Code is great: `code .` opens the folder).
3. Save. The browser shows **"Source file changed"**. Click **Rerun**, or **Always rerun** so it happens automatically.
4. Run the tests: `python -m unittest`. They take about 5 seconds. The look-ahead test automatically checks your strategy for accidental use of future prices.

**Seeing what's going on**
- `print(something)` shows in the Terminal window running Streamlit.
- `st.write(something)` (in app.py) shows it on the page. It's great for looking at a DataFrame.
- In a command-line run (`python main.py backtest --demo`), put `breakpoint()` on a line to pause there and poke around. Type `c` to continue, `q` to quit.
- **Reading an error:** the *last* line says what went wrong. The lines above it show where, so look for the first one that's in a file you edited.

## 3. Where things live

| I want to... | Edit | Where |
|---|---|---|
| Change my default amount, strategy, stock list, filters | `my_settings.toml` | any line (or use *Save as my defaults* in the app) |
| Change a strategy's settings permanently | `my_settings.toml` | `[params.momentum]` etc. (example at the bottom) |
| **Write my own strategy** | `my_strategy.py` | the whole file is yours; TRY THIS ideas at the top |
| Change how money is split between picks | `sizing.py` | `VOL_WINDOW`, `MAX_WEIGHT`, or add a method to `METHODS` |
| Change which companies are filtered out | `screens.py` | the lists at the top (each entry has a reason) |
| Change how Quality is scored | `strategies.py` | `QualityMomentum._signals` (the three ranks) |
| Use other SEC numbers (revenue, debt...) | `sec_data.py` | add a line to `FRAMES`, then use it in `fundamentals()` |
| Change how earnings jumps or dates are measured | `events.py` | `earnings_reaction`, `days_to_earnings` |
| Change the market-trend filter | `events.py` | `market_trend_ok` |
| Change the tax rules (lot order, wash sales, netting) | `taxes.py` | `realized_gains`, `yearly_tax` |
| Change my tax rates | `my_settings.toml` | `[taxes]` (or the sidebar's Taxes section) |
| Change how real-account orders are planned | `real_account.py` | `plan_trades()` (tax-aware holding is the `if tax.taxed and acct.tax_aware` block) |
| Change which holding counts are tested | `analysis.py` | `holdings_sweep(counts=...)` |
| Change the multi-factor ingredients | `strategies.py` | `MultiFactor._signals` (each `parts[...]` entry is one idea) |
| Change which strategies are on the team | `strategies.py` | `Ensemble.MEMBER_KEYS` (try adding `"factors"` or `"mine"`) |
| Change how the team judges members | `strategies.py` | `Ensemble.prepare` (the Sharpe ratio and the `adapt_pct` mix) |
| Change which news counts for each sector | `news.py` | `SECTOR_QUERIES` (then delete that sector's folder in `data_cache/news/` and re-run `news-download`) |
| Change what "stormy world news" means | `strategies.py` | `STORM_Z`, and `NewsTilt.targets` |
| Weight Congress trades by size, or follow only some members | `strategies.py` | `CopyCongress._signals` (the trades table has `member` and `amount_low`) |
| Change how House PDFs are read | `congress.py` | the `ROW` pattern and `parse_ptr_text` |
| Change how Senate reports are read | `senate.py` | `parse_ptr_html`, `parse_search_rows` |
| Change how strongly the Tilted list leans, or add a measure to lean on | `strategies.py` | `TiltedList._signals` (`TILT_FACTORS`) |
| Change when monthly deposits arrive or how they're spent | `backtest.py` | `deposit_schedule`, `buy_only` |
| Judge the Reddit crowd differently (e.g. a 63-day check, or a hit rate above 60%) | `strategies.py` | `RedditCrowd._signals` (`hit_rate > 0.5`) |
| Change the glitch check | `data.py` | `SPIKE_UP`, `SPIKE_BACK`, `remove_glitches` |
| Change the built-in strategies | `strategies.py` | `Momentum`, `BuyTheDip`, `Combined` classes |
| Change what walk-forward tries | any strategy | the `grid=(...)` part of each `Param` |
| Change trading-cost or small-trade rules | `backtest.py` | `rebalance()`: the 5% `min_trade` rule |
| Change the luck test's verdict wording or thresholds | `analysis.py` | `LuckTestResult.verdict()` |
| Change the daily schedule time | `schedule_daily.sh` | `HOUR` and `MINUTE` at the top |
| Change what the daily accounts record | `paper_account.py` | `run_day()` |
| Add a word to the Glossary tab | `glossary.py` | add an entry to `GLOSSARY` |
| Add a VaR method, or change the backtest tests | `risk.py` | `METHODS`/`_FUNCS`, `rolling_var`, `kupiec_pof`, `traffic_light` |
| Add a stress scenario | `risk.py` | `STRESS_SCENARIOS` (name: first day, last day) |
| Change the Merton model's debt point or solver | `credit.py` | `default_point`, `merton_solve` |
| Change the significance tests | `significance.py` | `report()` |
| Change the GUI | `app.py` | one function per tab (`tab_picks`, `tab_test_run`, `tab_risk`, `tab_credit`...) |
| Change the colors | `.streamlit/config.toml` | the `[theme]` section; `STYLE` at the top of `app.py` |

## 4. The one rule that matters

**A decision on day T may only use data up to day T.** In pandas:
- ✅ `.shift(5)` (5 days ago), `.rolling(20).mean()`, `.pct_change()`
- ❌ `.shift(-1)` (tomorrow), anything that looks at the whole column at once like `closes.max()` or `closes.mean()` without `.rolling`

Break this rule and a backtest looks amazing for the wrong reason. `tests/test_no_lookahead.py` will catch it.

## 5. Exercises (easy → harder)

1. **Settings only.** In `my_settings.toml`, set `sizing = "inverse_vol"` and add `"MSFT"` to `always_exclude`. Rerun. What changed in the Compare tab?
2. **Sizing.** In `sizing.py`, set `MAX_WEIGHT = 0.4`. Run `python -m unittest tests.test_sizing`. Does the backtest's worst drop change?
3. **My strategy.** Do TRY THIS #1 and #3 in `my_strategy.py`. Then run the **Luck test** on each version. Which one beats more monkeys?
4. **A new setting.** Add a `min_rise_pct` setting to `my_strategy.py` that requires a stock to be up at least that much over 63 days (exercise #5 in that file shows how). Check that it appears as a slider in Advanced mode.
5. **Walk-forward your strategy.** Give `max_gap_pct` a wider grid, like `(2, 3, 5, 8, 12)`. How big is the gap between *hindsight-best* and *walk-forward*?
6. **A new exclusion screen.** In `screens.py`, add a category (for example tobacco or gambling) with its own list and checkbox. Follow how `WEAPONS` is used: add a constant, a dictionary, a branch in `apply_filter()`, a field in `ValuesFilter`, and a checkbox in `app.py`. Then add a test like the ones in `ValuesFilterTests`.
7. **Write a test.** In `tests/test_sizing.py`, add a test that `MAX_WEIGHT` is respected. Tests are just functions starting with `test_` that use `self.assertEqual(...)` and friends.

8. **Quality tweaks.** In `QualityMomentum._signals`, drop the stability rank (keep 2 of the 3). Does the Compare tab change? Then add a fourth measure from SEC data: add `"revenue": ("Revenues", "")` to `FRAMES` in `sec_data.py` and try revenue growth. (Companies label revenue in different ways, so check how many actually have data: that's real-world data cleaning.)
9. **Combine the safety rules.** Run the Compare tab with *Go to cash when the market is falling* on and off for each strategy. Which strategies does it help, and which does it hurt?

10. **Taxes.** In `taxes.py`, sell the *newest* shares first instead of the oldest (hint: `queue[-1]` and `pop()` instead of `queue[0]` and `popleft()`). Do the after-tax results change? Run `python -m unittest tests.test_taxes`: which tests fail, and why?

11. **Build your own team.** Add `"mine"` to `Ensemble.MEMBER_KEYS`. Does your strategy earn a big share of the money, or does the team mostly ignore it? (The look-ahead test will check the team still never peeks.)
12. **Your own multi-factor recipe.** Add a fifth idea to `MultiFactor._signals`, for example "near the 52-week high" from `my_strategy.py`, with its own weight setting.

## 6. Ideas for bigger projects
- A "trend switch" strategy that moves the whole account to cash (or TLT) when *your list, evenly* is below its own 200-day average.
- Show the daily paper accounts' trades in the GUI (they're already saved in `paper_accounts/*.json`).
- Put the project on GitHub and add a GitHub Actions workflow that runs `python -m unittest` on every push.
