**Experiment 47 (Phase 42): When Does Liquidity Matter for a Portfolio's Bad Day, and How Sure Can We Be?**

**Objective**  
VaR and ES value a portfolio at its last prices, as if any amount could be sold there. Selling moves the price against the seller, the more so the bigger the sale is next to what normally trades.

Phase 42 adds liquidity-adjusted VaR and ES to both engines (`qre/risk/liquidity.py`, `cpp/include/qre/risk/liquidity.hpp`, `qre_native.liquidity_risk`). It has two parts:
- *Impact.* The square-root law: selling Q dollars of a holding with daily dollar volume ADV and daily volatility σ costs about Y σ √(Q/ADV) Q, with Y of order 1. No more than one day's volume is sold a day, and half a 2 bp spread is added.
- *Risk while selling.* A sale spread over several days stays exposed to the market until it is done.

The story gets a card, "Selling in a hurry". It shows what selling everything would cost and the amount at which liquidity starts to add a tenth to the bad day. Daily dollar volumes are stored in `data/liquidity.json` and refreshed each evening with the prices.

The questions:
1. For which holdings and portfolio sizes does liquidity matter?
2. When in history did it matter most?
3. How much does the answer depend on the model?
4. Does selling slowly help?
5. Does the model's notion of illiquidity agree with the data's?

**Methodology**  
- *Data.* The stored daily closes and share volumes, 2005 to 13 Nov 2026 (`tools/fetch_data.py`; the volume file stays out of git), for 47 stocks and funds.
- *Inputs.* ADV is the median daily dollar volume of the last 20 trading days. Volatility and correlation come from the last 250 days. The risk measure is the one-day normal VaR and ES at 99%.
- *A, where.* For every holding alone and for each sample portfolio: the size at which selling as fast as possible costs 10% and 50% of the one-day VaR.
- *B, when.* $1 billion split equally across the six large stocks, and across four thinner names (AAL, M, CCL, F). Cost as a share of VaR at every month end from 2007 to 2026.
- *C, model risk.* The 10% size under Y = 0.5, 1 and 1.5, and under linear impact instead of square-root.
- *D, how fast.* For $1 million to $50 billion: the participation rate (1% to 100% of daily volume) that minimizes liquidity-adjusted ES, against selling as fast as possible.
- *E, a check against data.* Across the 47 tickers, the model's cost per dollar (σ/√ADV) against the Amihud illiquidity ratio (mean |daily return| per dollar traded, the standard empirical measure), as a rank correlation.

**Results**

A, where liquidity adds a tenth to the bad day (results/where.csv):

| Holding or portfolio | Trades a day | Size where selling costs 10% of the 99% VaR | 50% |
| :---- | ----: | ----: | ----: |
| Macy's (M) | $129 million | $7.0 million | $175 million |
| Short-term Treasuries (SHY) | $311 million | $16.9 million | $421 million |
| Ford (F) | $498 million | $26.9 million | $674 million |
| Apple (AAPL) | $14.5 billion | $783 million | $19.6 billion |
| S&P 500 fund (SPY) | $29.7 billion | $1.6 billion | $40.2 billion |
| Sample: six large stocks | | $178 million | $4.5 billion |
| Sample: 60/40 stocks and bonds | | $698 million | $17.5 billion |
| Sample: big tech | | $1.6 billion | $40.6 billion |

- For one holding the threshold has a closed form: liquidity adds a tenth to the 99% VaR once the stake reaches (0.1 × 2.33)² = **5.4% of a day's trading**, whatever the volatility (it cancels). The same rule gives 50% at 135% of a day.
- A diversified portfolio crosses earlier than its parts, because diversification shrinks the VaR but not the sum of the costs. The six large stocks cross at $178 million, while each stock alone would take $100 million to $780 million.
- For anyone investing what a person invests, it is negligible: $100,000 in the six large stocks costs about $24 to sell (mostly the spread), 1.3% of a bad day.

B, through time, $1 billion (results/through_time.csv): selling cost as a share of the 99% VaR.

| Month end | Six large stocks | Four thinner names | Their daily dollar volume (six) |
| :---- | ----: | ----: | ----: |
| Aug 2008 | 29% | 53% | $6.1 billion |
| Oct 2008 | 20% | 53% | $11.6 billion |
| Dec 2019 | 30% | 59% | $10.5 billion |
| **Mar 2020** | **15%** | 37% | $25.5 billion |
| Median 2007–2026 | 26% | 53% | |

By this measure liquidity *improved* in the crises: volume doubled or more, and both cost and VaR scale with volatility, so volatility cancels. That is a limit of volume-based models, not a fact about March 2020, when spreads and order-book depth (which the stored data does not have) got much worse. Read the card's number as a normal-markets figure.

C, model risk (results/model_risk.csv), the size where liquidity adds 10% to the 99% VaR:

| Impact model | Six large stocks | Four thinner names | SPY |
| :---- | ----: | ----: | ----: |
| Square root, Y = 0.5 | $712 million | $181 million | $6.4 billion |
| **Square root, Y = 1 (the app)** | **$178 million** | **$45 million** | **$1.6 billion** |
| Square root, Y = 1.5 | $79 million | $20 million | $714 million |
| Linear, Y = 1 | $1.5 billion | $223 million | $6.9 billion |

The coefficient alone moves the threshold by a factor of 9, because the threshold goes as 1/Y². These numbers are good to an order of magnitude, which is how the card words them ("about"). Linear impact, the textbook choice in Almgren-Chriss, would put the threshold 5 to 9 times higher.

D, does selling slowly help? (results/how_fast.csv)
- With square-root impact, slowing down saves little. At $10 billion in the six large stocks, the best rate (50% of daily volume, 3 days) cut liquidity-adjusted ES by 4.4% against selling as fast as possible. Below $1 billion it saved under 0.1%.
- At the largest sizes the fastest rate was itself the best.
- The reason is that each slice still costs Y σ √(participation), which falls only slowly as the sale slows, while every extra day adds market risk. Linear impact, where cost falls in proportion to the rate, is why Almgren-Chriss schedules spread trades out (Phase 18).

E, a check against data (results/amihud.csv): across 47 tickers the model's σ/√ADV and the Amihud ratio had a Spearman rank correlation of **0.90**. The two measures, one from the model's inputs and one straight from realized returns and volumes, order the holdings from liquid to illiquid in nearly the same way. Neither one measures the impact coefficient Y itself; that needs trade-by-trade data the project does not have.

**In the product**
- The story card "Selling in a hurry" shows:
  - what selling everything would cost and its share of a bad day;
  - each holding's daily dollar volume and the stake as a share of it;
  - the amount at which liquidity adds a tenth;
  - a suggested number of days when spreading the sale helps.
- `data/liquidity.json` is rebuilt by `tools/update_prices.py` from the same nightly download as the prices. The workflow's commit step now adds it; copy `Claude outputs/update-prices.yml`.

**Limits**
- The impact coefficient comes from the literature, not from this data. It is a 3× range at least (part C).
- Volume is not depth: the model calls liquidity better in crises (part B).
- No spread history: a fixed 2 bp half-spread, which is too low for small companies.
- Normal VaR for the liquidation period, against the story's historical figures.

Run: `python3 python_reference/experiments/liquidity/liquidity_experiment.py` (under a minute).
