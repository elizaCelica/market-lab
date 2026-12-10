"""Plain-language explanations shown in the GUI's Glossary tab and as help tips."""

GLOSSARY = {
    "Stock": "A small piece of ownership in a company. If the company does well over time, its "
             "shares usually become worth more.",
    "Ticker": "The short code for a stock or fund, like AAPL for Apple or SPY for the S&P 500 fund.",
    "Index fund / SPY": "One fund that holds many companies at once. SPY holds the 500 large US companies in "
                        "the S&P 500. It's the comparison everything here is measured against: if a "
                        "strategy can't beat simply buying and holding SPY, the simple option wins.",
    "Momentum (Ride the winners)": "The tendency of stocks that rose a lot recently to keep rising for a while. "
                                   "It's one of the most-studied patterns in finance, but it's not guaranteed, "
                                   "and it can reverse sharply.",
    "Mean reversion (Buy the dip)": "The tendency of a sharp short-term move to partly undo itself. A stock that "
                                    "dropped 6% in a week often bounces back some. The risk is that sometimes "
                                    "the drop was the start of something worse.",
    "200-day average": "The average closing price over the last 200 trading days (about 10 months). If today's "
                       "price is above it, the long-term trend is up. Both strategies skip stocks below it.",
    "Backtest": "Replaying the past to see how a strategy would have done. It's useful, but easy to fool "
                "yourself with. See the next few entries.",
    "Look-ahead bias": "When a backtest accidentally uses information it wouldn't have had at the time, such as "
                       "deciding with today's closing price and also buying at it. It makes results look much "
                       "better than reality. This app decides at the close and trades at the next day's "
                       "open, and a test proves it never peeks.",
    "Survivorship bias": "Testing only on companies that exist and are successful today. We already know they "
                         "survived, so past results look better than they really would have. The default stock "
                         "list here has this problem.",
    "Overfitting": "Tuning settings until they fit the past perfectly. The result is mostly luck that won't "
                   "repeat. Walk-forward testing (Advanced mode) measures how big this effect is.",
    "Walk-forward testing": "Pick settings using only the past, use them on the next stretch of time, then "
                            "repeat. Only the 'unseen' stretches count, which is much closer to what real "
                            "trading would feel like.",
    "Max drawdown (worst drop)": "The biggest fall from a high point to a low point. A -30% drawdown means $1,000 "
                                 "became $700 at one point. Ask yourself whether you'd really have held on.",
    "Volatility": "How jumpy the value is from day to day. Higher means a bumpier ride.",
    "Sharpe ratio": "Return divided by bumpiness. It answers: how much gain did you get for the ups and downs "
                    "you sat through? Above 1 is good, and above 2 over a long period is rare (and suspicious "
                    "in a backtest).",
    "CAGR (per year)": "The steady yearly growth rate that would turn the start value into the end value.",
    "Trading costs": "Even with $0 commissions, you lose a little on each trade: you buy slightly above and sell "
                     "slightly below the 'true' price (the bid/ask spread). Strategies that trade a lot feel "
                     "this most.",
    "Fractional shares": "Buying part of a share, such as $50 of a $400 stock. Most big brokers allow it, which "
                         "matters a lot with small budgets.",
    "Exclusion screens": "Rules that remove companies you don't want to own before any strategy sees them "
                         "('negative screening' in sustainable investing). Here: weapons and defense companies "
                         "and funds built around them, off by default, plus your own exclude list. "
                         "Strict mode also skips broad funds like IWM and QQQ, which hold some defense companies "
                      "among many others. SPY is still used as a yardstick, but it's never bought. The lists "
                      "and the reasons are in screens.py.",
    "Your list, evenly (yardstick)": "Every stock you allow (after any exclusions), bought in "
        "equal amounts on day one and held. No picking at all. It's a fairer yardstick than SPY because it uses "
        "exactly the stocks a strategy can choose from: if a strategy can't beat it, its picking isn't adding "
        "anything.",
    "Luck test (monkeys)": "Hundreds of random pickers trade the same list, on the same schedule, with the same "
                           "costs. Where your strategy lands among them shows how much of its result could be "
                           "luck. Beating 95%+ of them is hard to explain by luck alone; beating 60% is not.",
    "Position sizing": "How much money goes into each pick. 'Evenly' splits it equally. 'Less in jumpy stocks' "
                       "gives calmer stocks more and wild ones less, so no single stock dominates the ups and "
                       "downs. The rules are in sizing.py.",
    "Daily paper accounts": "Pretend accounts that follow a strategy forward one trading day at a time, using only "
                            "what was known that evening. After a few months, this is the most honest evidence "
                            "you can get without real money.",
    "Quality (Strong companies, rising)": "A score built from each company's official SEC filings: how profitable "
        "it is (return on assets), how little it owes (leverage), and how steady its profits are. Companies like "
        "this have historically held up better in bad times. Each number is only used once it was public "
        "(90 days after the year ends).",
    "Post-earnings drift (Good news keeps going)": "When a company's earnings news makes its stock jump more than "
        "the market, the stock has tended to keep drifting the same way for weeks, because investors absorb "
        "news slowly. It's one of the most-studied patterns in finance, though weaker than it was decades ago.",
    "Market trend filter": "A safety rule any strategy can use: hold cash whenever your stock list as a whole is "
                           "below its long-term (200-day) average. It aims to sidestep long crashes like 2008. "
                           "The cost: it sometimes sells near a bottom and buys back after the rebound.",
    "Earnings avoidance": "Skips stocks whose next earnings release is expected within a few days. The next date "
                          "is estimated from the company's past release dates (about every 91 days), so the "
                          "backtest uses only what was knowable at the time.",
    "S&P 500 list": "About 500 large US companies. Choosing from more stocks gives a strategy more real options "
                    "and makes the luck test more meaningful. It's today's list, though, so old backtests "
                    "include survivorship bias (companies that later shrank or failed are missing).",
    "SEC EDGAR": "The SEC's free public database of every US public company's official filings. Market Lab uses "
                 "it for company financials and earnings release dates. The SEC asks each user for a name and "
                 "email (set it in my_settings.toml under [sec]).",
    "Short-term vs long-term gains": "In a regular (taxable) brokerage account, profit on shares held one year or "
        "less is taxed like regular income. Held more than a year, it's taxed at lower long-term rates (0%, 15% "
        "or 20%, depending on income). Strategies that trade every few days get almost all short-term gains; "
        "buy-and-hold gets long-term ones and pays nothing until it sells.",
    "Wash sale": "If you sell at a loss and buy the same stock within 30 days before or after, the IRS doesn't "
                 "let you count that loss yet. It's added to the cost of the replacement shares instead. "
                 "Frequent rebalancing triggers this a lot.",
    "Retirement accounts": "In an IRA, Roth IRA or 401(k), buying and selling inside the account isn't taxed. "
                           "That's why active strategies are often run there. (There are rules and limits on "
                           "putting money in and taking it out.)",
    "Diversification (how many stocks)": "Holding more stocks spreads the risk: one company's bad news hurts less. "
        "It mostly reduces the size of the drops and how much your result depends on luck, while the average "
        "return changes less. The catch: holding many dilutes a strategy's best ideas. The 'Portfolio size' "
        "tab tests this.",
    "Tax lots, FIFO and highest-cost": "Every purchase is a separate 'lot' with its own price and date. When you "
        "sell part of a position, your broker decides which lots you sold: usually the oldest first (FIFO). "
        "Many brokers let you choose 'highest cost' or specific lots instead, which often means less tax.",
    "Multi-factor (All signals in one score)": "Rating each stock on several researched ideas at once "
        "(momentum, quality, calmness, earnings news) and buying the best all-rounders. The ideas tend to work "
        "at different times, so the combination is usually steadier than any single one. Many professional "
        "funds work this way.",
    "Ensemble (Team of strategies)": "Running several strategies side by side and shifting some money toward "
        "the ones that have been working lately, judged only on the past. It leans toward recent winners "
        "instead of chasing them fully, because whatever worked last often stops working next.",
    "Point-in-time data": "Using only what was true at the time. Here: a company counts as part of the "
                          "S&P 500 only from the date it actually joined, so a backtest can't 'know' which "
                          "companies would soar enough to be added later.",
    "Price glitches": "Occasionally a data feed records a bogus price for one day. The app removes one-day "
                      "spikes that reverse the next day, since a fake 'rally' would fool momentum strategies.",
    "Paper trading": "Trading with pretend money at real prices. It's the honest way to test a strategy, "
                     "because nobody can tune a strategy to a future that hasn't happened yet.",
    "Copy Congress (STOCK Act disclosures)": "Members of Congress must publicly report their stock trades within "
                                             "45 days. Copy Congress buys what the most House members recently "
                                             "disclosed buying. It can only act once a trade is public (the filing "
                                             "date), which is the big catch: by then, any head start may be gone. "
                                             "Studies of copying after disclosure mostly find no lasting edge.",
    "News gauge": "News tilt's measure of whether USA and world news is turning bad: the San Francisco Fed's Daily "
                  "News Sentiment Index (how friendly the wording of US economic news is) mixed with the Geopolitical "
                  "Risk Index (how much newspapers cover wars and tensions). It compares the last few weeks with "
                  "the usual; sharply worse than usual = 'stormy', and part of the money waits in cash.",
    "News tone (GDELT)": "GDELT is a free research project that reads world news in 65 languages and scores how "
                         "positive or negative each article's wording is. News tilt can compare each sector's recent "
                         "news tone with its usual tone and favor sectors whose news is improving. Tone is a "
                         "rough, noisy measure: it reads wording, not meaning.",
    "Tilting (smart beta)": "Owning everything on your list but putting a bit more money into stocks that rank well "
                            "on some measure (momentum, quality, calmness) and a bit less into the rest. It keeps the "
                            "safety of owning many companies while leaning toward an idea, so both its upside and "
                            "downside versus an even list are usually small.",
    "Time-weighted return": "A return that leaves out deposits, so adding money doesn't look like profit. It answers "
                            "'how did each dollar do while it was invested?', which is how funds report returns.",
    "Dollar-cost averaging": "Investing a fixed amount on a schedule (say, every month) no matter what prices are "
                             "doing. You buy more shares when prices are low and fewer when high, and you never have "
                             "to guess the right moment.",
    "Hit rate (Reddit crowd)": "How often the crowd's bullish calls on a stock worked: of the days r/wallstreetbets was "
                               "bullish on it over the past year, the share where the price was higher a month later. "
                               "Each call is only judged once that month has passed, so it uses no future prices.",
    "Disclosure date vs trade date": "The trade date is when someone traded; the disclosure (filing) date is when "
                                     "the public could know. A backtest that copies trades on their trade date is "
                                     "peeking at the future. Market Lab only uses the filing date.",
    "Value at Risk (VaR)": "A loss that should be exceeded only rarely. A 1-day 99% VaR of $100 means: on 99 days out "
                           "of 100, the portfolio loses less than $100. It says nothing about HOW bad the other day "
                           "can be, which is why Expected Shortfall exists.",
    "Expected Shortfall (ES)": "The average loss on the days beyond the VaR: 'when it's bad, how bad on average?'. Bank "
                               "regulators (Basel's FRTB rules) switched from 99% VaR to 97.5% ES for this reason.",
    "Historical simulation": "Estimating risk by replaying today's portfolio over real past days: what would each past "
                             "day's market moves do to what I own now? No bell-curve assumption, but it only knows "
                             "what already happened in the window.",
    "Fat tails": "Big moves happen far more often than a bell curve (normal distribution) predicts. Measured by "
                 "kurtosis. It's why the 'normal' VaR method tends to understate extreme losses.",
    "VaR backtesting": "Checking a VaR model against reality: forecast each day's VaR from earlier days only, then count "
                       "the days the loss was worse (exceptions). Kupiec's test asks if there are too many or too few; "
                       "Christoffersen's asks if they bunch together; the Basel traffic light turns the count into "
                       "green, yellow or red.",
    "Merton model": "Treats a company's stock as a call option on its assets with the debt as the strike price. From the "
                    "stock price, its volatility and the debt, it backs out how far the assets are from the debt: the "
                    "distance to default, and a default probability.",
    "Distance to default": "How many standard deviations the company's asset value is above its debt. Bigger is safer: "
                           "8 means a fall that size would be extremely unusual; 1 or 2 means real default risk.",
    "Expected loss (EL)": "The standard bank formula for a loan: EL = PD × LGD × EAD (probability of default × the share "
                          "lost if it defaults × the amount owed). Basel's standard LGD for senior unsecured loans is 45%.",
    "Confidence interval": "A range that probably contains the true value. A Sharpe ratio of 0.8 with a 95% interval of "
                           "-0.2 to 1.8 means the data can't rule out that the strategy has no skill at all.",
    "Deflated Sharpe ratio": "The chance a strategy's true Sharpe beats what pure luck would produce, after allowing "
                             "for how many settings were tried. Try 50 settings and the best one looks good by chance.",
    "Bootstrap": "Making thousands of fake histories by reshuffling the real days (in blocks, to keep calm and stormy "
                 "spells together) and recomputing a number on each. The spread of results is its margin of error.",
    "Alpha and beta": "From regressing a strategy's returns on the market's. Beta is how much it moves with the market "
                      "(1.2 = 20% more); alpha is the return left over. Positive alpha with a t-statistic above about 2 "
                      "is the usual bar for 'probably not luck'.",
}
