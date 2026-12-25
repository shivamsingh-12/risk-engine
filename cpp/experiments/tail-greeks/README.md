**Experiment 45 (Phase 40): What Moves an Option Book's Bad Days, by AAD, and Does Hedging the Tail Beat Delta?**

**Objective**  
The options tab values a book of shares, calls and puts under the last 250 days' moves, with implied volatility moved by the VIX (full revaluation), and reports its VaR and ES. Phase 40 adds the gradient of those numbers with respect to every input:
- every price;
- every position's implied volatility;
- every quantity;
- the rate.

It is computed by adjoint algorithmic differentiation (`cpp/include/qre/risk/tail_greeks.hpp`, `qre/risk/tail_greeks.py`), using the engine's AAD tape from Phase 12.
- Only the tail scenarios and the two order statistics behind the VaR carry a derivative.
- Each is recorded on the tape above the shared inputs, swept back once and rewound.
- By Euler's theorem the quantity sensitivities give each position's share of the ES, and the shares add up to it exactly.

The questions:
1. Are the gradients right, and what goes wrong with bumping?
2. What do they cost?
3. Is a hedge chosen to minimize ES better, out of sample, than the Black-Scholes delta hedge?

**Methodology**  
- *Part A, accuracy.* 200 random books on SPY, QQQ, AAPL, XLF and TLT (2 to 12 positions, a quarter shares, the rest calls and puts with random strikes, expiries from 1 week to 1 year, and long or short), each on a random date from 2010 to 2026. The scenarios are that date's last 250 daily moves with the VIX's relative changes, and the confidence is 95%, 97.5% or 99%. AAD's ES delta was compared with central differences at relative bumps from 10% down to 1e-9, also recording whether a bump changed the set of tail scenarios.
- *Part B, cost (C++).* Books of 2 to 200 positions on 5 underlyings, under 250, 1,000 and 5,000 scenarios. Three timings: one full revaluation; AAD (the revaluation plus the taped tail, for both VaR and ES); bumping, which needs two revaluations per input (5 spots, a vol and a quantity per position, the rate).
- *Part C, hedging.* Every trading day from January 2008 to December 2026 (4,772 days):
  - sell 100 SPY puts, 30 days, strike 5% below the price, implied volatility from the VIX;
  - hedge with SPY shares, hold one day, and reprice with the next close and VIX.
  
  Three hedges were compared:
  - no hedge;
  - Black-Scholes delta;
  - ES-optimal: the share count that minimizes the book's 99% one-day ES under the last 250 days' moves (scaled to today's EWMA volatility) and VIX changes.
  
  ES is convex in the share count and its derivative is AAD's `es_qty`, so a bisection on that derivative finds the minimum.

**Results**

Part A, AAD against bumping (results/accuracy_summary.csv), the error of the bumped ES delta across 200 books:

| Relative bump | Median error | 90th percentile | Books with an error over 1% | Books where the bump moved the tail |
| :---- | ----: | ----: | ----: | ----: |
| 10% | 55% | 474% | 99% | 92% |
| 1% | 1.0% | 15% | 50% | 36% |
| 0.1% | 5e-5 | 1e-3 | 5% | 4.5% |
| 0.01% | 5e-7 | 5e-6 | 0 | 0 |
| 1e-5 | **5e-9** | 5e-8 | 0 | 0 |
| 1e-6 | 6e-9 | 9e-8 | 0 | 0 |
| 1e-7 | 7e-8 | 1e-6 | 0 | 0 |
| 1e-9 | 7e-6 | 1e-4 | 0 | 0 |

- AAD agrees with the best bump to about 1e-8, the bump's own rounding.
- Bumps of a typical "1%" size give the wrong answer for half the books. A bump that large pushes scenarios into or out of the tail, so the difference measures a jump in the estimator, not its slope.
- AAD has no step size to choose. The C++ and Python versions agree to 1e-10, and the quantity shares add up to the ES within 1e-9.

Part B, cost (results/cost.csv, this project's 2-core workspace):

| Scenarios | Positions | Inputs | One revaluation | AAD | Bumping | Bumping ÷ AAD |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| 250 | 2 | 10 | 0.02 ms | 0.04 ms | 0.34 ms | 8 |
| 250 | 20 | 46 | 0.13 ms | 0.17 ms | 11 ms | 66 |
| 250 | 200 | 406 | 2.7 ms | 2.6 ms | 1,624 ms | 619 |
| 1,000 | 50 | 106 | 1.6 ms | 1.7 ms | 322 ms | 185 |
| 5,000 | 20 | 46 | 4.7 ms | 5.1 ms | 380 ms | 75 |
| 5,000 | 200 | 406 | 35.9 ms | 37.9 ms | 30,091 ms | 794 |

All the sensitivities cost about one revaluation more than the risk number itself: 1.0 to 2 times. Bumping costs two revaluations per input. Part of the saving is AAD's one backward sweep. The rest is that only the tail scenarios have a non-zero derivative, which bumping cannot exploit because it does not know in advance which scenarios matter.

Part C, hedging a short SPY put, realized one-day P&L, 2008–2026 (results/hedging.csv, hedging_by_year.csv):

| Hedge | 99% ES | 97.5% ES | Standard deviation | Worst day | Average shares sold |
| :---- | ----: | ----: | ----: | ----: | ----: |
| None | $781 | $511 | $129 | $2,003 | 0 |
| Black-Scholes delta | $444 | $276 | $65 | **$1,364** | 15.8 |
| **ES-optimal (AAD)** | **$337** | **$215** | **$56** | $1,752 | 31.4 |

- The ES-optimal hedge cut the realized 99% ES by a further 24% against delta (97.5% ES by 22%, standard deviation by 13%). It did better in 18 of 19 years, by most in 2020 ($323 against $570 at 97.5%) and 2021.
- It sold about twice as many shares as delta. On days when SPY falls, the VIX rises, so a short put loses more than its delta says. The scenarios carry that link between price and volatility, and Black-Scholes delta does not.
- What it gave up: a worse single worst day ($1,752 against $1,364) and a lower average P&L (−$3.81 a day against −$1.49). Selling more shares costs in rallies, and a hedge fitted to the last 250 days is caught out by a move unlike them.

**What changed in the product**
- `tail_greeks` in both engines.
- In the Python package: `qre_native.option_tail_greeks`.
- In the options tab, a new section, "What moves this book's bad days":
  - how much the bad days change if each underlying rises 1%;
  - each position's share of the ES, where a negative share is a hedge;
  - the change if its implied volatility rises one point.

**Limits**
- These are derivatives of the estimator. Where two scenario losses tie, or a move is large enough to reorder the tail, the ES changes by a jump that no derivative sees (Part A's large bumps). For a big move, revalue.
- The hedge study uses one instrument, a 30-day 5% out-of-the-money put priced at the VIX. It ignores the volatility skew (real puts at that strike trade above the VIX) and trading costs, and the extra shares would cost more there.
- One-day horizon. The hedge is refitted daily on the previous 250 days.

Run: `build/experiments/tail_greeks_cost` (part B) and `python3 cpp/experiments/tail-greeks/tail_greeks_experiment.py` (parts A and C), from the repo root.
