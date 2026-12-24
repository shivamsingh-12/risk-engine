**Experiment 37 (Phase 32): Do Market "Weather" Regimes Exist, Can We See Them in Time, and Do They Help?**

**Objective**  
Phase 32 adds a regime model: a Gaussian hidden Markov model of a portfolio's daily returns. Days come from 2 or 3 hidden regimes (calm, unsettled, stormy), each with its own typical size of moves, and the market switches between them like a Markov chain. The model is used in two places:
- **As portfolio weather.** A new story card shows the chance tomorrow is calm or stormy, a five-day forecast, and the past regimes as a coloured strip.
- **As a ninth VaR model ("hmm") in the engine.** Two regimes are fitted on the last 250 days, and tomorrow's loss is a mixture of their normals, weighted by tomorrow's regime chances.

It is written twice, in C++ (`cpp/include/qre/models/hmm.hpp`) and Python (`qre/models/hmm.py`). Both engines write the same regime report (`regime.csv`, `regime_path.csv`). The questions:
1. Can the fit recover regimes that are known to be there?
2. On real data, and strictly out of sample, does a forecast of "stormy" mean rougher days ahead?
3. As a VaR model, does it beat the existing ones?
4. Do the C++ and Python engines agree?

**Methodology**  
- *Recovery.* Returns simulated from known models: three regimes (daily volatility 0.6%, 1.2%, 3%), then two (0.8%, 2.5%). 40 seeds each, at 750 and 2,500 days. Measured:
  - the error in the calm and stormy volatilities;
  - the share of days whose regime is right (Viterbi), compared with the same using the true parameters, the best possible;
  - how often BIC picks the true number of regimes.
- *Out of sample on SPY, 2005 to 2026.* Every 21 trading days the model (2 or 3 regimes, by BIC) is refitted on the previous 1,000 days only. It then gives P(stormy tomorrow) for each of the next 21 days, from the returns up to the day before. These are compared, by bucket of P(stormy), with:
  - the size of the next day's move;
  - the realized volatility over the next 20 days;
  - the VIX.
  
  Also: the share of days flagged stormy (P > 0.5) and not calm (P(calm) < 0.5) in five stress episodes and in calm 2017.
- *As a VaR model.* The C++ engine backtests "hmm" against historical, EWMA, filtered historical, GARCH and GARCH-t on the five sample portfolios, 2005 to 2026 (5,176 forecast days each), at 99% and 97.5%. Measured: breaches against expected, Kupiec and Christoffersen tests, the Basel-style traffic light, and mean FZ0 (lower is better), ranked within each portfolio.
- *C++ against Python.* The CI configuration (historical, parametric, EWMA, FHS and hmm, plus regimes = auto) run by both engines and compared cell by cell.

**Results**

Recovery on simulated data (results/recovery.csv):

| True regimes | Days | Calm vol error | Stormy vol error | Days right (fitted) | Days right (true parameters) | BIC picks the true number |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 3 | 750 | 4.0% | 5.8% | 86.1% | 90.5% | 25/40 |
| 3 | 2,500 | 2.1% | 3.1% | 90.6% | 91.1% | 40/40 |
| 2 | 750 | 2.0% | 3.9% | 95.8% | 96.0% | 40/40 |
| 2 | 2,500 | 1.4% | 1.5% | 96.0% | 96.0% | 40/40 |

SPY out of sample, by tomorrow's forecast chance of "stormy" (results/spy_out_of_sample.csv):

| P(stormy tomorrow) | Days | Next day's move (annualized) | Next 20 days' volatility | VIX |
| :---- | :---- | :---- | :---- | :---- |
| 0 to 10% | 3,524 | 13.1% | 13.9% | 18.1 |
| 10 to 30% | 271 | 13.4% | 13.2% | 16.9 |
| 30 to 50% | 109 | 16.2% | 15.0% | 19.0 |
| 50 to 70% | 122 | 15.8% | 16.2% | 19.7 |
| 70 to 90% | 186 | 19.8% | 18.3% | 20.4 |
| 90 to 100% | 314 | **32.4%** | **30.0%** | 32.5 |

Correlation of P(stormy) with the VIX: 0.40 over 4,526 days. At the 216 refits, BIC chose 3 regimes 149 times and 2 regimes 67 times.

Stress episodes (results/episodes.csv):

| Episode | Days | Flagged stormy | Not calm | Realized vol |
| :---- | :---- | :---- | :---- | :---- |
| Global financial crisis (Sep 2008 to Mar 2009) | 67 | 94% | 100% | 40% |
| Euro debt crisis (Aug to Oct 2011) | 65 | 35% | 100% | 36% |
| China and oil sell-off (Aug 2015 to Feb 2016) | 134 | 73% | 78% | 20% |
| COVID crash (Feb to Apr 2020) | 48 | 96% | 98% | 68% |
| 2022 bear market (Jan to Oct 2022) | 198 | **0%** | 95% | 24% |
| Calm year 2017 | 251 | 3% | 3% | 7% |

As a VaR model, five portfolios × 5,176 days (results/backtest_by_model.csv; per portfolio in backtest.csv):

| Confidence | Model | Breaches / expected | Mean FZ0 rank (of 6) | Green lights | Christoffersen passes |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 99% | GARCH-t | 1.56 | 1.0 | 1/5 | 2/5 |
| 99% | Filtered historical | 1.37 | 2.0 | 5/5 | 2/5 |
| 99% | GARCH | 2.02 | 3.2 | 1/5 | 2/5 |
| 99% | **hmm** | 1.75 | 4.0 | 0/5 | 1/5 |
| 99% | EWMA | 2.12 | 5.0 | 0/5 | 3/5 |
| 99% | Historical | 1.56 | 5.8 | 2/5 | 2/5 |
| 97.5% | GARCH-t | 1.31 | 1.0 | 4/5 | 4/5 |
| 97.5% | GARCH | 1.37 | 2.4 | 3/5 | 4/5 |
| 97.5% | Filtered historical | 1.17 | 2.8 | 3/5 | 4/5 |
| 97.5% | EWMA | 1.39 | 4.0 | 2/5 | 3/5 |
| 97.5% | **hmm** | 1.38 | 4.8 | 1/5 | 4/5 |
| 97.5% | Historical | 1.33 | 6.0 | 3/5 | 0/5 |

C++ against Python (results/cpp_vs_python.csv): the largest relative difference was 3.4e-13 (next_day.csv), 8.1e-14 in regime_path.csv and 1.9e-14 in regime.csv. Every regime and forecast cell is within the CI tolerance of 1e-9.

**Discussion**  
*The regimes are real and the fit finds them.* With 2,500 days the fitted volatilities are within 2 to 3% of the truth. The day-by-day regime is right 90.6% of the time, against 91.1% with the true parameters: almost all of the gap to perfect is noise no model could remove. With only 750 days, three regimes are harder: BIC picked three only 25 times in 40, and fell back to two.

*A stormy forecast means it.* Out of sample, the model never saw the days it forecast. When it put tomorrow's chance of a storm above 90%, SPY's next 20 days were twice as volatile as when the chance was below 10% (30% against 14%), and the VIX averaged 32.5 against 18. Rising forecast buckets mean rising volatility. It caught the 2008 crisis and the COVID crash on almost every day (94% and 96%) and stayed quiet through 2017 (3%).

*Two lessons, both shown on the card.*
- **Regimes are relative to the history they are fitted on.** In 2022 the previous 1,000 days included the COVID crash, so a 24%-volatility bear market never reached that window's "stormy" (0% of days). It was almost always "not calm" (95%), which is the honest reading: unsettled, not stormy.
- **Weather is a better forecast than a VaR model.** As a ninth model, hmm sits in the middle:
  - It is better than historical simulation and EWMA by FZ0 at 99%, with fewer breaches than EWMA or GARCH.
  - It is behind GARCH-t and filtered historical simulation, and like most models here it has too many breaches over 20 years (1.75 times expected at 99%).
  - The likely reasons are that each regime is a normal distribution and 250 days is short for two regimes. A stormy regime fitted on a calm year has seen few storms.
  
  So the story card uses the regimes for the forecast and the five-day strip, not for its own bad-day figure. "hmm" is offered as an engine model but is not added to the eight the app runs.

*Same answers in both languages.* The fit has no random restarts: every mean starts at the sample mean, the variances at fixed multiples of the sample variance, and A with 0.95 on the diagonal. That is why C++ and Python take the same EM path to the same parameters, and why the CI end-to-end check now includes the regime model.

**Limitations**  
- One model family: Gaussian regimes with constant transition chances. Student-t regimes, or chances that depend on the VIX or on recent returns, might do better as a VaR model. They were not tried here.
- The weather card fits on the portfolio's own analysis window (3 years in the demo). Like the 2022 case, its "stormy" means stormy compared with those years.
- EM finds a local optimum from one deterministic start. The recovery results suggest that is enough for 2 or 3 regimes, but nothing guarantees a global optimum.
- Episode dates are conventional choices. The share flagged depends on the threshold (P > 0.5).

**Conclusion**  
Partly. The regimes exist and the fit recovers them almost as well as the true parameters. Out of sample, a forecast of storm is followed by twice the volatility, and it caught 2008 and 2020 almost every day. That makes it a sound basis for "portfolio weather". As a VaR model on its own, it is middling: better than historical simulation and EWMA, behind GARCH-t and filtered historical. So it informs the forecast but does not replace the engine's bad-day figure. The C++ and Python engines agree on all of it to 1e-13.

**File Paths**  
- `cpp/include/qre/models/hmm.hpp`, `python_reference/qre/models/hmm.py`: the model (fit, filtering, Viterbi, BIC, mixture VaR/ES)
- `cpp/include/qre/risk/backtest.hpp`, `python_reference/qre/risk/backtest.py`: the "hmm" VaR model
- `cpp/include/qre/engine/{config,engine,report}.hpp`, `python_reference/qre/engine/{config,engine,report,compare}.py`: `regimes = auto | 2 | 3`, regime.csv and regime_path.csv, compared in CI
- `configs/ci_smoke.conf`: CI's C++-against-Python run, now with hmm and regimes
- `python_reference/qre/web/runner.py` (`read_regime`), `python_reference/qre/web/static/app.js` (`WeatherIcon`, `WeatherForecast`, `RegimeStrip`, the "weather" card)
- `cpp/tests/test_hmm.cpp`, `python_reference/tests/test_hmm.py`: the tests
- `python_reference/experiments/regimes/regime_experiment.py`, results/: recovery.csv, spy_out_of_sample.csv, spy_p_stormy.csv, episodes.csv, backtest.csv, backtest_by_model.csv, cpp_vs_python.csv
