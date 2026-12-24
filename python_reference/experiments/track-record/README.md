**Experiment 38 (Phase 33): How Good Is the Record We Can Show, Can It Be Trusted, and How Soon Does It Mean Anything?**

**Objective**  
The app already checks its estimate in each story: every day of the last few years is forecast again from the days before it ("held up" card). That is a replay: computed today, by code written today, after the outcomes were known. Phase 33 adds a **live track record** that cannot be edited after the fact, together with a scoreboard:
- **Before the outcome.** Every trading evening, the price workflow writes down tomorrow's bad-day figure for each sample portfolio, at three levels, before tomorrow's prices exist. A forecast is refused when the stored prices are not the latest close.
- **The outcome.** The next evening, what happened is written next to the forecast.
- **Tamper evidence.** Every row is sealed with a SHA-256 hash of the row before it, and the file lives in git, so each forecast's commit comes before its outcome's.
- **The scoreboard.** A "Track record" window shows the live record, the chain check, and the same forecasts replayed over 20 years.

This experiment measures four things:
1. How good the replayed record is.
2. Whether the nightly code gives exactly the app's forecast.
3. Whether the chain catches tampering.
4. How long the live record must run before it can tell a good model from a bad one.

**Methodology**  
- *The replay.* For each sample portfolio, the app's forecast is computed every day from 2006, or from 2013 for Big tech (Meta's first full 250 days), to 21 Dec 2026, by the C++ engine. The forecast is the eight models' next-day VaR averaged with equal weights, each made only from the 250 days before it. Measured at 99, 97.5 and 95%, over the whole period and for each full calendar year (98 portfolio-years):
  - crossings (days that lost more than the figure) against the number expected;
  - the Kupiec and Christoffersen tests;
  - the Basel-style traffic light.
- *Fidelity.*
  - (a) The ledger's forecast (Python, the code the workflow runs) against the forecast the app shows (C++ engine, `App.analyze`) on the same stored prices, for 5 portfolios × 3 levels.
  - (b) The ledger run evening by evening over the last 61 stored trading days, as if each evening were real, then compared with the replay's forecasts for the same 900 portfolio-days.
- *Tamper evidence.* 1,000 random edits of that 1,815-row ledger, 200 each of five kinds: change a digit of a forecast or a loss, delete a row, swap two rows, insert a copied row, flip a breach. Each edited ledger is checked with `ledger.verify`.
- *How soon.* The exact power of the Kupiec test (at the 5% level) to flag a model whose true breach rate is 1, 1.25, 1.5, 2 or 3 times the promised one, after 60 to 2,500 settled days, at 99% and 95%. Computed from the binomial distribution, no simulation.
- *Cost.* The time of one nightly update (settle, then forecast five portfolios at three levels), on the 61 evenings above.

**Results**

The replay, whole period (results/replay_overall.csv):

| Portfolio | Days | 99%: crossings (expected) | Kupiec p | 97.5% | 95% |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Six large stocks | 5,275 | 73 (52.8) | 0.008 | 154 (131.9) | 254 (263.8) |
| Big tech | 3,417 | 56 (34.2) | 0.001 | 107 (85.4) | 176 (170.9) |
| 60/40 stocks and bonds | 5,275 | 87 (52.8) | <0.001 | 158 (131.9) | 270 (263.8) |
| Multi-asset | 5,275 | 72 (52.8) | 0.012 | 155 (131.9) | 259 (263.8) |
| Long stocks, short financials | 5,275 | 83 (52.8) | <0.001 | 151 (131.9) | 273 (263.8) |
| **All, crossings / expected** | | **1.51** | | **1.18** | **1.00** |

Per calendar year (results/replay_lights.csv, replay_by_year.csv):

| Level | Portfolio-years | Green | Yellow | Red |
| :---- | :---- | :---- | :---- | :---- |
| 99% | 98 | 65 | 33 | 0 |
| 97.5% | 98 | 79 | 19 | 0 |
| 95% | 98 | 84 | 14 | 0 |

At 99%, the years with the most non-green portfolios were 2018 and 2020 (4 of 5 each), then 2008 and 2026 (3 each).

Fidelity (results/fidelity_now.csv, fidelity_walk.csv):

| Check | Largest relative difference | Median |
| :---- | :---- | :---- |
| Ledger forecast against the app's (5 portfolios × 3 levels), VaR | 3.2e-8 | |
| the same, ES | 2.7e-8 | |
| 61 evenings walked forward against the replay (900 portfolio-days) | 5.2e-8 | 4.8e-9 |

The walked-forward ledger (1,815 rows) passed its own chain check.

Tamper evidence (results/tamper.csv): every one of the 1,000 edits was detected. That is 200 of 200 for each kind: a changed digit, a deleted row, swapped rows, an inserted copy, a flipped breach.

How soon the live record can tell, the chance the Kupiec test flags the model (results/power.csv):

| Level | True breach rate | 60 days | 250 days | 1,000 days | 2,500 days |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 99% | as promised (false alarm) | 2% | 10% | 6% | 4% |
| 99% | 1.5× | 6% | 11% | 34% | 62% |
| 99% | 2× | 12% | 24% | 78% | 99% |
| 99% | 3× | 27% | 63% | 100% | 100% |
| 95% | 1.5× | | 42% | 90% | |
| 95% | 2× | | 88% | 100% | |

Cost (results/nightly_cost.csv): one nightly update took a median of 3.6 s (at most 5.1 s).

**Discussion**  
*What the replay says, plainly.*
- **At 95% ("a bad day, 1 in 20") the estimate is right.** There were 1,232 crossings against 1,226 expected over 20 years, every portfolio was green overall, and no single year was red.
- **At 99% ("a very bad day, 1 in 100") it is too optimistic by half.** There were 1.5 times the expected crossings, and every portfolio failed the Kupiec test over 20 years. One year in three was yellow, though none was red.

The shortfall is concentrated in years of sudden shocks after calm spells: 2018, 2020 and 2008. A forecast built only from the past 250 days learns that markets turned rough only as the rough days arrive. This is the known weakness of every model here (Experiment 37 found the same for each one), and the scoreboard shows it rather than hiding it. The app's "Very cautious" setting (the average of the worst 1% of days, ES) is the answer for someone who needs the 1-in-100 day covered.

*The live record is the app's forecast.* The nightly code is the Python engine and the app runs the C++ engine. They give the same forecast to within 3e-8 relative, which comes from the GARCH models' optimizer tolerances. Run evening by evening, the ledger reproduces the replay's forecasts for the same days to within 5e-8. So the 20-year replay is a fair preview of what the live record will show.

*It cannot be quietly edited.* Any change to an earlier row changes its hash and breaks every link after it. All 1,000 edits were caught.

The one thing the chain cannot stop is rewriting the whole file and recomputing every hash, a forgery rather than an edit. That is what the git history is for. Each evening's rows arrive in that evening's commit, after the forecast's own commit, on a schedule anyone can check in the repository. The workflow also refuses to write a forecast unless the stored prices are the latest close (`ledger.fresh`), so no forecast is ever made for a day whose prices already exist.

*Patience is part of the design.* At 99%, a model that breaches 50% too often is flagged only 11% of the time after a year of live days, and 34% after four years. A year of green lights does not prove a 99% model right. At 95% the same shortfall is caught 42% of the time in a year and 90% in four. So the scoreboard leads with "1 day in 20" as well as "1 in 100", shows the replay next to the live record, and says how many days the live record holds.

**Limitations**  
- The live record starts with the first evening after this phase is deployed, so at first it holds nothing. Until it grows, the replay carries the evidence, and the replay was computed after the fact (Fidelity shows it is the same forecast).
- Five sample portfolios, which share holdings and move together. Pooling their days overstates how much independent evidence there is.
- The sample portfolios only: a visitor's own portfolio has no live record.
- A market holiday or a late close skips that evening's forecast rather than guessing.
- The traffic light is Basel's 99% rule applied to other levels and periods: a convention, not a regulation.

**Conclusion**  
The record holds up at 95% and is too optimistic at 99% (1.5 times the crossings, worst in sudden shocks), and the scoreboard says so. The live version is trustworthy:
- It is the app's own forecast, to within 3e-8.
- It is written before the outcome.
- All 1,000 tampering attempts were caught.
- It costs under 4 seconds a night.

What it needs is time. At 99%, even a model 50% too optimistic takes years of live days to expose, so the 20-year replay sits beside the live record.

**File Paths**  
- `python_reference/qre/web/ledger.py`: the ledger (update, verify, score, summary; `python -m qre.web.ledger update|verify|score`)
- `data/ledger/forecasts.csv`: the live record (written by the nightly workflow), `data/ledger/replay.json`: the replay this experiment writes
- `.github/workflows/update-prices.yml`: the "Track record" step, committed with the prices
- `python_reference/qre/web/server.py`: `GET /api/scoreboard`; `python_reference/qre/web/static/app.js`: `Scoreboard`, the "Track record" window
- `Dockerfile`: copies data/ledger into the demo image
- `python_reference/tests/test_ledger.py`, `deploy/ui_check.mjs`: the tests
- `python_reference/experiments/track-record/track_record_experiment.py`, results/: replay_overall.csv, replay_by_year.csv, replay_lights.csv, fidelity_now.csv, fidelity_walk.csv, tamper.csv, power.csv, nightly_cost.csv
