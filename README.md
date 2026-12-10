# Market Lab

Market Lab is a Python app that backtests stock strategies and measures their risk, including strategies you write yourself.

The biggest thing I learned is how easily a backtest flatters you. When strategies bought and sold on a schedule or on signals, most didn't beat simply holding every stock evenly once taxes were counted. Adding money each month and never selling changed that. From December 2007 to December 2026, $500 plus $100 a month in the momentum strategy grew to about $151,700 after tax, against $87,700 in the S&P 500. It also dropped 61% along the way, and part of that edge is survivorship bias (see Limitations).

![Backtest from 2007](screenshots/backtest-2007.png)

## What it does
- **Backtesting without look-ahead:** decisions use each day's closing price and trades happen at the next day's open. A test scrambles future prices to prove past trades don't change.
- **Luck test:** races a strategy against 200 random portfolios that follow the same rules. Momentum beat all of them from both 2007 and 2016.
- **Risk report:** Value at Risk and Expected Shortfall three ways, checked with Kupiec's and Christoffersen's tests and the Basel traffic light.
- **Credit risk:** the Merton model estimates each S&P 500 company's chance of default from its stock price and SEC balance sheet.
- **Statistics:** confidence intervals for the Sharpe ratio, the deflated Sharpe ratio, bootstrap intervals, and market alpha and beta.
- **Paper trading and a monthly buy list:** track paper trades, or get each month's buy list for a real account. The app never places real orders; you place them at your broker and record them here.

![Credit risk](screenshots/credit.png)

## Try it
```bash
git clone https://github.com/elizaCelica/market-lab.git
cd market-lab
python3 -m venv .venv            
source .venv/bin/activate        
pip install -r requirements.txt
python -m streamlit run app.py
```
It opens in your browser at http://localhost:8501. The first time, Streamlit may ask for an email in the terminal. Just press Enter. To stop it, press Ctrl+C in the terminal.

Turn on **Practice data** in the sidebar to try it offline with made-up prices. To run the 184 tests: `python -m unittest discover -s tests -t .`

Turn on **Advanced mode** (toggle in the sidebar) to add every strategy setting, full tables, drawdown charts, trade downloads, walk-forward testing and Alpaca paper trading.

## Command line (same features, no GUI)

```bash
python main.py backtest --cash 500                     # Ride the winners, last 3 years
python main.py risk                                    # VaR/ES, VaR backtests, is the result real?
python main.py credit --universe sp500                 # Merton default probabilities
python main.py backtest --strategy dip --cash 500      # Buy the dip
python main.py suggest  --cash 500 --save              # today's picks, saved as a paper purchase
python main.py check                                   # how are my paper purchases doing?
python main.py compare --cash 500                      # every strategy vs the S&P 500
python main.py walkforward --strategy momentum         # honest tune-then-trade test
python main.py luck --strategy dip                     # race against random pickers
python main.py compare --universe sp500                # every strategy on the S&P 500 (with after-tax values)
python main.py compare --account retirement            # ...as if in an IRA (no tax)
python main.py backtest --strategy quality --set regime_filter=1
python main.py daily                                   # advance the daily paper accounts
python main.py congress-download                       # House stock-trade disclosures (once; Copy Congress)
python main.py senate-download                         # Senate stock-trade disclosures (once; Copy Congress)
python main.py news-download                           # daily news tone by sector (once; News tilt)
python main.py alpaca --budget 500                     # preview Alpaca paper orders
python main.py alpaca --budget 500 --submit            # ...and send them
```

[HACKING.md](HACKING.md) explains how the code is organized and how to add your own strategy.

## Limitations
- Companies that left the S&P 500 are missing, so backtests look better than reality. You can see it in the results: just holding today's members evenly beat the index, which mostly reflects knowing who survived.
- Results depend on the window. Over 2023 to 2026 a different strategy came out on top, so I go by the longer luck tests rather than one period.
- A backtest isn't the future.

## How this was built
I designed Market Lab and set its rules: no look-ahead, taxes included, cash only, and every strategy listed compared with doing nothing. I used AI (Claude) to write most of the base code. My part was deciding what to build, testing that the results were real, and learning how each piece works. The formulas are checked against textbook examples, like Hull's Merton model example. This allowed me to fine-tune what strategies would be included or further scrutinized.

*Not investment advice.*
