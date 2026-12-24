**Experiment 40 (Phase 35): Do Holdings Fall Together More Than Ordinary Correlation Says, and Does It Matter?**

**Objective**  
Spreading money across holdings works because they rarely all fall at once. The question is whether that holds when it matters. Phase 35 adds a dependence report to both engines (`cpp/include/qre/risk/dependence.hpp`, `qre/risk/dependence.py`). For each pair of holdings it gives:
- the correlation on calm days and on turbulent days;
- Kendall's tau;
- the empirical tail dependence: how often two holdings have one of their worst 5% (or 10%) days on the same day.

A new story card shows the result as a network of links that tighten when you switch from calm to rough days. The questions:
1. How should "bad days" be picked so the measure does not invent an effect?
2. On real data, do links tighten in turbulent times, and do holdings crash together more often than a normal (Gaussian) model with the same correlation predicts?
3. Does modelling that (a Student-t copula) improve the 99% bad-day figure?
4. Do the engines agree, and what does it cost?

**Methodology**  
- *Measuring it honestly.* 200 simulations of two jointly normal return series, 3,000 days each, correlation fixed at 0.5. The correlation was measured three ways:
  - on all days;
  - on the portfolio's own worst 10% of days (the first version's definition of a bad day);
  - on days picked by how volatile the portfolio was over the 21 days before (turbulent: at or above the 80th percentile; calm: at or below the median). This is the app's definition.
- *Real data.* All 276 pairs of 24 stocks from the stored history, every day from 2007 to 21 Dec 2026 (fewer for META and TSLA). For each pair:
  - calm and turbulent correlation;
  - empirical tail dependence at 5%;
  - the same tail measure for a Gaussian dependence with the pair's correlation (from Kendall's tau, simulated with the same number of days, mean of 20 runs);
  - the same for a Student-t copula whose degrees of freedom were fitted by maximum likelihood over a grid from 2.5 to 100.
- *Does it matter?* Each sample portfolio's 99% one-day VaR, refitted at the start of every year from 2008 to 2026 on the previous three years and held for that year:
  - plain historical simulation;
  - 20,000 simulated days with each holding's own past returns as its marginal, joined by a Gaussian copula;
  - the same joined by a t copula.
  
  Breaches were counted against expected (19,820 portfolio-days in all).
- *Agreement and cost.* The CI configuration (now with `dependence = on`) run by both engines and compared cell by cell. The engine was timed with and without the step for 25 holdings over three years (300 pairs).

**Results**

Measuring it honestly, true correlation 0.5 (results/measuring.csv):

| Days used | Mean correlation (200 runs) | Spread |
| :---- | :---- | :---- |
| All days | 0.502 | 0.013 |
| The portfolio's own worst 10% of days (first version) | **−0.324** | 0.063 |
| Turbulent: top 20% of past-21-day volatility (the app) | 0.500 | 0.030 |
| Calm: bottom half of past-21-day volatility (the app) | 0.501 | 0.019 |

Real data, 276 pairs of stocks, 2007 to 2026 (results/pairs_summary.csv; each pair in pairs.csv):

| Measure | Mean |
| :---- | :---- |
| Correlation, all days | 0.355 |
| Correlation, calm days | 0.236 |
| Correlation, turbulent days | **0.464** (higher than calm in 275 of 276 pairs) |
| Worst-5% days landing on the same day, observed | **28.9%** |
| … if the dependence were Gaussian with the same correlation | 17.5% (observed higher in all 276 pairs) |
| … with the fitted t copula | 26.0% (median degrees of freedom 4) |
| … if the two were unrelated | 5% |

The 99% bad-day figure, refitted each year (results/copula_var_pooled.csv; per portfolio in copula_var.csv):

| Method | Breaches / expected (19,820 days) |
| :---- | :---- |
| Historical simulation | 1.30 |
| Gaussian copula, own marginals | 1.39 |
| t copula, own marginals | 1.33 |

The t copula breached less often than the Gaussian in all five portfolios. Plain historical simulation did best overall. No method passed Kupiec at 5% for Big tech, where all three breached 1.56 to 2.32 times the expected number.

Agreement and cost (results/cpp_vs_python.csv): the largest relative difference was 4.5e-15. The step first cost 0.65 s for 25 holdings, almost all of it Kendall's tau counted pair by pair (O(n²)). After switching to Knight's O(n log n) algorithm it costs 0.02 s, and it is tested against the pair-by-pair count on 200 random cases with ties.

**Discussion**  
*The obvious definition of a bad day measures the wrong thing.* Picking the portfolio's own worst days and measuring correlation among them turned a true correlation of +0.5 into −0.32. Selecting days by their sum squeezes the range of each holding's return within those days, and forces "if one fell less, the other must have fallen more". The first version of this phase did exactly that, and reported bad-day links below everyday ones on real data.

Picking days by how rough the three weeks before them were never looks at the day itself. It recovers 0.50 on calm and turbulent days alike, as it should when nothing changes. The window must end the day before: with the day inside it, two unrelated holdings showed a turbulent-day correlation of about 0.2.

*On real data the links do tighten, and crashes cluster beyond what correlation says.*
- **Turbulent days are more linked.** The average link rose from 0.24 on calm days to 0.46 on turbulent days, and this held for 275 of 276 pairs.
- **Worst days coincide more often than a normal model allows.** Two stocks' worst 5% days fell on the same day 29% of the time. A Gaussian model with the same correlation gives 17.5%, and the observed rate was higher for every single pair.
- **A t copula with about 4 degrees of freedom gets close (26%).** Heavy joint tails of that kind are the textbook reason diversification disappoints in a crisis, and here they are measured.

*For the one-day 99% figure, the joining matters less than the window.* Joining the holdings with a t copula instead of a Gaussian cut breaches modestly (1.33 against 1.39 times expected). But both did worse than simply replaying the past three years (1.30), and none of the three could keep up with Big tech's fast-moving years. With a fixed three-year window, how fresh the marginals are matters more than the shape of the joint tail. That is why the app's main figure comes from the adaptive models (GARCH, filtered historical), and this phase explains the "why" rather than replacing the "how much".

**Limitations**  
- Turbulence is defined by the portfolio's own recent volatility, so the split depends on the weights. Two portfolios holding the same pair can classify days differently.
- Tail dependence at 5% has few days behind it: a 3-year window gives about 37 worst-5% days per holding, so a single pair's figure is noisy. The card shows the weighted average over pairs.
- The t copula fit uses Kendall's tau for the correlations and a grid for the degrees of freedom, not a full joint maximum likelihood.
- Copula VaR held static for a year. A daily-refitted copula on GARCH-filtered marginals is the natural next step and was not tried here.

**Conclusion**  
Yes, holdings fall together more than ordinary correlation says. Picked honestly (by the past three weeks, never the day itself), links rise from 0.24 on calm days to 0.46 on turbulent ones. Worst days coincide 29% of the time, against 17.5% for a Gaussian model with the same correlation, and a t copula with about 4 degrees of freedom explains most of the gap.

For a one-year-fixed 99% VaR, modelling that joint tail helps a little (1.33 against 1.39 times expected) but less than keeping the marginals fresh. So the card explains why diversification thins out in a crisis, and the bad-day figure stays with the adaptive models.

Both engines agree to 5e-15. A faster Kendall's tau took the step from 0.65 s to 0.02 s.

**File Paths**  
- `cpp/include/qre/risk/dependence.hpp`, `python_reference/qre/risk/dependence.py`: calm and turbulent correlations, Kendall's tau-b (O(n log n), and O(n²) as the test reference), empirical tail dependence
- `cpp/include/qre/engine/{config,engine,report}.hpp`, `python_reference/qre/engine/{config,engine,report,compare}.py`: `dependence = on`, dependence.csv (compared in CI)
- `python_reference/qre/web/runner.py` (`read_dependence`), `python_reference/qre/web/static/app.js` (`LinkNetwork`, the "together" card)
- `configs/ci_smoke.conf`: CI's C++-against-Python run, now with the dependence report
- `cpp/tests/test_dependence.cpp`, `python_reference/tests/test_dependence.py`: the tests
- `python_reference/experiments/tail-dependence/tail_experiment.py` (`python tail_experiment.py cost` times the step alone), results/: measuring.csv, pairs.csv, pairs_summary.csv, copula_var.csv, copula_var_pooled.csv, cpp_vs_python.csv
