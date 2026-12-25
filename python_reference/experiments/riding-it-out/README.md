**Experiment 42 (Phase 37): Can a Portfolio's History Say What a Bad Month, and Holding On, Look Like?**

**Objective**  
Phase 37 adds two story cards about what the numbers mean for the person holding the portfolio:
- "Could you ride out a bad month?" gives a 1-in-20 month, and what holding on has looked like (the share of 1-month, 6-month, 1-year and 3-year holds that ended below where they started, and the deepest fall and its recovery).
- "How much swing is right for you?" is a slider that moves part of the money into government bonds and shows the bad day, a bad month, the average year and the deepest fall together.

A watch list on the welcome screen re-checks saved portfolios against the newest prices.

Two of these figures were not settled in advance:
1. Which estimate of the 1-in-20 month is honest out of sample?
2. Is the app's default three-year window enough to say how often a one-year hold ended down, or should that use a longer history?

**Methodology**  
- *Data.* The stored daily closes from 2005 to 21 Dec 2026: 40 single holdings (the stored stocks and funds without indices, PARA, WBD and USO) and the five sample portfolios, daily rebalanced.
- *Part A, the 1-in-20 month.* At every month end from January 2008, each series gets an estimate from its own past only: the loss over the next 21 trading days that should be exceeded 1 time in 20. Then the next 21 days are checked, giving 11,023 forecasts (1,042 for the portfolios). Seven estimates were compared:
  - *overlap-3y:* the 5% quantile of the overlapping 21-day compound returns of the last 3 years. This was the first version.
  - *overlap-10y:* the same on the last 10 years (6,822 forecasts).
  - *sqrt-time:* √21 × the 5% one-day historical VaR of the last 3 years.
  - *normal:* a 21-day normal with the 3-year daily mean × 21 and the daily standard deviation × √21.
  - *bootstrap:* 20,000 sums of 21 days drawn independently from the last 3 years.
  - *ewma-normal:* 1.645 × today's EWMA volatility (λ = 0.94) × √21, with zero mean.
  - *fhs-sqrt:* the 5% quantile of the 3-year days divided by their own volatility, times today's EWMA volatility × √21.
  
  The breach rate was scored against 5% with the Kupiec likelihood ratio (above 3.84 rejects at 5%), overall, for the portfolios, and in the crisis years 2008, 2020 and 2022.
- *Part B, how often a one-year hold ended down.* At each year end from 2009 to 2021, the share of overlapping one-year holds that ended below their start was computed from the trailing 3 years and from all the history since 2005. Each was compared with the share over the following 5 years (583 series-years).

**Results**

Part A, the 1-in-20 month (results/bad_month.csv):

| Estimate | Forecasts | Breach rate | Portfolios | 2008, 2020, 2022 | Kupiec LR |
| :---- | ----: | ----: | ----: | ----: | ----: |
| **ewma-normal (the app)** | 11,023 | **5.03%** | 4.80% | **8.1%** | **0.0** |
| fhs-sqrt | 11,023 | 5.83% | 5.09% | 9.7% | 15.3 |
| overlap-3y (first version) | 11,023 | 6.61% | 7.68% | 15.7% | 55.1 |
| overlap-10y | 6,822 | 6.63% | 6.59% | 16.1% | 34.6 |
| sqrt-time | 11,023 | 4.56% | 4.70% | 13.1% | 4.6 |
| normal | 11,023 | 5.11% | 6.14% | 12.1% | 0.3 |
| bootstrap | 11,023 | 5.37% | 6.33% | 12.7% | 3.1 |

- The first version, the obvious one, was too optimistic: losses beat it in 6.6% of months, 7.7% for the portfolios, and nearly 1 month in 6 in the crisis years. A longer window did not help. Overlapping windows count the same calm stretch many times, and the 3-year quantile reflects the last 3 years, not today.
- The estimates without a volatility filter (normal, bootstrap, sqrt-time) hit about 5% on average, because their misses in rough spells balance their overcautious calm spells. They still breached in 12–13% of crisis-year months.
- Scaling today's EWMA volatility to a month gave 5.03% overall, 4.80% for the portfolios, and roughly halved the crisis-year breaches, to 8.1%. The app uses it.
- The card then shows a figure that can be well above the window's own 1-in-20 month when markets are rough (for the samples on 21 Dec 2026, about twice as high). So the card says why, and quotes the window's figure and its worst month next to it.

Part B, one-year holds that ended down (results/year_down.csv, results/year_down_summary.csv):

| From | Mean absolute error against the next 5 years |
| :---- | ----: |
| The last 3 years | 0.221 |
| **All the history since 2005 (median 10 years)** | **0.160** |

- The long history was closer in 64.2% of the 583 cases.
- With 3 years there are about 3 separate one-year holds. In 14.1% of cases the 3-year share was exactly 0% or 100%, a certainty the next five years did not bear out.
- So the server computes the holding-period bars and the deepest fall from up to 15 years of prices (`App._long_value`, the app's longest window), whatever window the rest of the analysis uses. The card says how many years they cover and that overlapping holds are a rough guide.

**Checks**
- `tests/test_ride_out.py` checks the window returns, the down shares, the 1-in-20 month and the deepest fall and its recovery against hand counts, and checks that a longer history is used when given.
- The comfort slider and the watch list compute in the browser. Their statistics are in `static/engine.js` (`QreEngine.stats`): portfolio returns, the EWMA path, filtered-historical VaR/ES, growth and the deepest fall. They match `qre/risk/ewma.py` and `var_es.py` to 1e-14 on Student-t data.
- `deploy/ui_check.mjs` checks the following in a real browser:
  - the ride card's bars;
  - that the slider lowers the bad day at 60% bonds without a request to the server;
  - the bond choice;
  - that a watched portfolio whose bad day doubled is flagged on the welcome screen as an alert and can be removed;
  - axe-core, with no accessibility violations.

**Limits**
- Holding-period shares describe one stretch of history. From 2011 to 2026 no three-year hold of most samples ended down, which says more about those years than about the next three.
- The watch list lives in the browser (localStorage). It checks when the page is opened and sends nothing anywhere; e-mail alerts would need a mail service and stored contact details.
- The comfort slider's bad day is historical simulation, one of the story's eight methods. It can differ from the combined figure on the first card.

Run: `python3 experiments/riding-it-out/ride_experiment.py` (about 30 seconds).
