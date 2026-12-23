**Experiment 30 (Phase 25): Which VaR Method Can Be Trusted for a Book with Options?**

**Objective**  
Until Phase 25 every portfolio held only shares, so a day's P&L was linear in the day's returns. Options break that in two ways. Their value curves with the price (gamma), so a delta approximation misses large moves. And it depends on implied volatility, a risk factor that a returns-only model does not see at all. Phase 25 adds options to the engine and the app, with seven ways to compute VaR, from delta-normal to full repricing with volatility moves. The experiment asks:
1. How often does each method's one-day 99% VaR get breached on option books, over 20 years of real SPY and VIX moves?
2. How much comes from curvature (gamma), and how much from implied volatility?
3. Which method holds up in calm and in stressed markets?

**Methodology**  
Data: daily SPY closes and the VIX, 2005 to December 2026, from the stored price history. Every trading day from 27 December 2006 to 18 December 2026 (5,026 days), six books are set up at the close, with options struck relative to that day's price:

| Book | Positions |
| :---- | :---- |
| Covered call | 100 shares, short 100 calls 5% out of the money, 30 days |
| Protective put | 100 shares, long 100 puts 5% out of the money, 30 days |
| Long straddle | long 100 calls and 100 puts at the money, 30 days |
| Short straddle | short 100 calls and 100 puts at the money, 30 days |
| Short straddle, 7 days | the same, 7 days to expiry |
| Hedged short straddle | the 30-day short straddle plus shares that make its delta zero |

Options are priced by Black-Scholes with no dividends and a zero rate. Implied volatility is the VIX divided by 100, for every strike and expiry. Each day, seven methods forecast the 99% VaR of the next day's P&L:

| Method | Scenarios | Option values |
| :---- | :---- | :---- |
| Delta-normal | normal returns, EWMA volatility (λ = 0.94) | delta only |
| Delta-gamma Cornish-Fisher | normal returns, exact moments of the quadratic | delta and gamma, quantile by Cornish-Fisher |
| Historical, delta-gamma | the last 250 days' returns | delta and gamma |
| Historical, full repricing | the last 250 days' returns | repriced, implied volatility fixed |
| Historical, full repricing with vol | the last 250 days' returns and VIX changes, as pairs | repriced, implied volatility scaled by the VIX's change |
| Filtered historical with vol | the same, each return rescaled to today's EWMA volatility | repriced, as above |
| Monte Carlo, full repricing | 2,000 normal draws, EWMA volatility | repriced, implied volatility fixed |

All methods include a day of time decay. The realized P&L is the same book repriced at the next close, with the next day's VIX and one day less to expiry, and a breach is a day whose loss exceeds the forecast. Kupiec's test checks the number of breaches and Christoffersen's whether they cluster (Phase 13, `qre/risk/backtest.hpp`). Run time: 30 seconds for all 5,026 days, 6 books and 7 methods in C++ (`options/options_experiment.cpp`); the C++ module matches the Python reference to 1e-10.

**Results**

Share of days with a loss beyond the 99% VaR (1% expected; bold where Kupiec's p-value is above 0.05):

| Book | Delta-normal | Delta-gamma CF | Hist. delta-gamma | Hist. full | Hist. full + vol | Filtered + vol | Monte Carlo full |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Covered call | 3.82% | 3.10% | 2.33% | 2.37% | 1.61% | 1.41% | 3.52% |
| Protective put | **0.88%** | **1.11%** | 0.66% | 0.66% | 2.37% | 1.35% | 1.31% |
| Long straddle | 38.54% | 61.16% | 48.69% | 48.53% | 1.63% | 1.67% | 48.53% |
| Short straddle | 42.12% | 10.68% | 6.71% | 6.69% | 1.29% | **1.23%** | 11.72% |
| Short straddle, 7 days | 57.36% | 3.12% | 2.53% | 2.43% | 1.47% | 1.29% | 3.78% |
| Hedged short straddle | 50.12% | 11.68% | 6.86% | 6.86% | 1.31% | **1.23%** | 13.07% |

The same, by the level of the VIX on the day of the forecast (3,233 calm days, 1,343 normal, 450 stressed):

| Book | Method | VIX < 20 | 20 to 30 | VIX ≥ 30 |
| :---- | :---- | :---- | :---- | :---- |
| Short straddle | Historical, full | 4.95% | 9.46% | 10.89% |
| Short straddle | Historical, full + vol | 1.11% | 1.19% | 2.89% |
| Short straddle | Filtered + vol | 1.42% | 0.89% | 0.89% |
| Protective put | Historical, full + vol | 1.14% | 4.02% | 6.22% |
| Protective put | Filtered + vol | 1.52% | 1.34% | 0.22% |
| Covered call | Historical, full + vol | 1.18% | 2.01% | 3.56% |
| Covered call | Filtered + vol | 1.58% | 1.27% | 0.67% |
| Long straddle | Filtered + vol | 0.65% | 2.53% | 6.44% |

The short straddle's worst days, as a percentage of 100 times SPY's price:

| Day of the loss | VIX the day before | Loss | Delta-normal | Hist. full | Hist. full + vol | Filtered + vol |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 16 Mar 2020 | 57.8 | 6.32% | 0.35% | 0.68% | 4.85% | 7.36% |
| 12 Mar 2020 | 53.9 | 5.46% | 0.17% | 0.42% | 4.16% | 5.74% |
| 5 Feb 2018 | 17.3 | 4.86% | −0.06% | 0.08% | 1.26% | 1.49% |
| 8 Aug 2011 | 32.0 | 4.31% | −0.05% | 0.09% | 1.47% | 2.05% |
| 15 Oct 2008 | 55.1 | 4.12% | 0.37% | 0.47% | 2.81% | 5.90% |

Cornish-Fisher was valid (its quantile still increasing in the tail) on every day for every book except the long straddle, where it failed on all 5,026 days. Computing one book's forecast took about 0.3 ms for the two parametric methods, 0.4 ms with the historical methods and 0.65 ms with Monte Carlo on top.

**Discussion**  
**Implied volatility is the risk that the usual methods leave out, and it is the larger one.** Repricing every option fully under the past year's price moves still breached 6.7% of days on the short straddle and 48.5% on the long one. Adding the VIX's moves to the same scenarios brought both to 1.3% and 1.6%. Monte Carlo with normal returns did no better than historical repricing, because it also holds volatility fixed. The long straddle is the plainest case: with volatility fixed, its only loss is a day of time decay, so the forecast was tiny; but its real losses come from implied volatility falling, and that happened on half of all days.

**Delta-normal fails worst exactly where options matter most.** For the three short straddles its VaR was negative on average: with almost no delta, the only predictable change is the day's time decay, which is income. It forecast a gain and was breached on 42% to 57% of days. On 16 March 2020 it forecast a loss of 0.35% of notional; the loss was 6.32%.

**Curvature mattered less than expected, once the moves were real.** Historical delta-gamma and historical full repricing differed by at most 0.16 points in breach rate on any book, so for one-day moves the second-order approximation was close enough. The parametric delta-gamma method did worse than either (10.7% on the short straddle), because its normal scenarios lacked the fat tails; and for the long straddle Cornish-Fisher was meaningless every day.

**Filtering kept the volatility method working in crises.** Historical repricing with volatility moves still breached 2.9% of stressed days on the short straddle and 6.2% on the protective put, because a calm year's moves understate a crisis. Rescaling them to today's volatility (filtered historical simulation, as for shares in Experiment 10) cut that to 0.9% and 0.2%. The 5 February 2018 loss shows the limit: the VIX was 17 the day before, so no method's scenarios held a doubling of volatility in one day, and every one was breached.

**The protective put is the exception.** It was the only book on which the simple methods passed: delta-normal breached 0.88% of days and delta-gamma 1.11%. The bought put caps the loss, so a method that ignores curvature overstates the risk, and a method that ignores volatility misses only moves that help (volatility rises when prices fall). Historical repricing with volatility moves did worst here, at 2.37% (6.2% of stressed days): pairing each past fall with that day's VIX rise lets the put's gain offset part of the loss in every scenario, which lowered the forecast below what the next large fall needed. Filtering brought it to 1.35%.

**No method passed everywhere.** Filtered historical with volatility moves was closest on every book (1.23% to 1.67%), but Kupiec's test still rejected it on four of six at the 5% level, and Christoffersen's test found clustered breaches on five: after a breach, another followed more often than chance allows, because volatility regimes persist. Covering the volatility factor costs capital: on the 30-day short straddles its average VaR was nearly twice that of repricing without volatility moves (1.5% against 0.9% of notional).

**Limitations**
- **One volatility for every option:** the VIX stands in for every strike and expiry. Real puts below the price trade at higher volatility than calls (the skew), and short-dated volatility moves more than 30-day volatility; Phase 26 reads both from option prices.
- **Model P&L:** the realized P&L is also Black-Scholes with the VIX, so the experiment tests how well each method covers moves in price and volatility, not the model's pricing errors or bid-ask spreads.
- **SPY only:** an index with a liquid volatility index. A single stock's implied volatility moves differently from the VIX, so the volatility factor would need its own history.
- **Fresh books every day:** each book is set up again at the close, at the money or 5% away, so expiry never gets close for the 30-day books, and the 7-day book always has 7 days left.
- **One-day horizon:** 10-day option VaR adds path effects (gamma accumulates, time decay compounds) that this experiment does not test.

**Conclusion**
- **Volatility first:** for option books, moving implied volatility with the scenarios changed breach rates from 7% to 49% down to 1.2% to 1.7%; repricing exactly mattered far less than that.
- **Not delta-normal:** it forecast gains for short straddles and was breached on up to 57% of days; it passed only for the protective put, whose losses are capped.
- **Filtered historical with volatility moves:** the closest to 1% on every book and in crises, and the one the app now recommends, but still with clustered breaches.

**File Paths**  
/cpp/experiments/options/options_experiment.cpp and csv with results (coverage, regimes, worst_days, cornish_fisher, timing) in /cpp/experiments/options/results/. The engine: /cpp/include/qre/risk/options.hpp, /python_reference/qre/risk/options.py; in the app: /python_reference/qre/web/options_app.py
