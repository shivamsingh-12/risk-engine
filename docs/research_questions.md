**Research questions**

Each experiment asks one question. This file lists them with the short answer and where the write-up is. Folders are under `cpp/experiments/` unless marked (py), which are under `python_reference/experiments/`.

| # | Question | Short answer | Folder |
| :---- | :---- | :---- | :---- |
| 1 | How fast do sample mean, variance and quantiles converge? | At 1/√N, and tail quantiles need far more data than the mean | 01-probability |
| 2 | When does a sample covariance matrix stop being usable? | As the number of assets approaches the number of observations | 02-covariance-estimation |
| 3 | How stable is a volatility estimate across lookback windows? | Short windows are noisy and long ones stale | 03-statistics (py) |
| 4 | When does Newton-Raphson fail? | Flat derivatives and bad starting points | 04-numerical-methods |
| 5 | Which solver recovers implied volatility most reliably? | Brent; Newton is fastest where it works | 04-greeks |
| 6a | How does a Monte Carlo price converge, and what does variance reduction buy? | 1/√N; antithetic and control variates cut the constant | 01-mc-convergence |
| 6b | Where is Monte Carlo worth its cost against Black-Scholes? | Only where no closed form exists | 03-bs-vs-mc |
| 7 | Do historical, parametric and Monte Carlo VaR/ES agree? | Roughly at 95%, and they diverge in the tail | 05-var-es |
| 8 | How much do data errors distort VaR/ES? | One bad tick can dominate ES; hardening recovers most of it | data-hardening |
| 9 | What can 500 days of backtesting prove? | Less than expected: the tests have little power at 99% | backtesting |
| 10 | Do EWMA and filtered historical simulation fix the backtest? | They fix clustering of exceptions | adaptive-vol |
| 11 | Does estimating volatility dynamics (GARCH) beat fixing them? | Slightly, and the estimates are noisy | garch |
| 12 | Do fat-tailed shocks fix the ES understatement? | Yes, most of it | garch-t |
| 13 | Do the identities of stochastic calculus hold numerically? | Yes, at the rates theory predicts | stochastic-processes |
| 14a | How biased is Heston simulation, and what shapes the smile? | Euler is biased at low Feller ratios; ρ sets the skew | 06-heston |
| 14b | Can Heston be calibrated reliably? | Some parameters are barely identified | 07-calibration |
| 15 | Do shrinkage and random-matrix clipping fix large covariance matrices? | Yes, out-of-sample risk falls | 08-shrinkage |
| 16 | How uncertain is a risk number? | More than the spread between models | 09-evt |
| 17 | What do quasi-random points and AAD buy? | Orders of magnitude in paths; all Greeks for about 2 prices | advanced-mc |
| 18 | Can scoring models daily beat any one of them? | Averaging beats selecting | 10-adaptive-engine |
| 19 | Is the production run reproducible and thread-invariant? | Yes, to the last bit | production |
| 20 | What does the app say about six example portfolios? | Diversification shows in risk shares, not weights | portfolio-app (py) |
| 21 | What spreads and default probabilities does Merton imply? | Right shapes, near-zero short spreads | credit |
| 22 | Can a neural network hedge better than Black-Scholes delta? | Yes, once trading costs or stochastic volatility matter | deep-hedging |
| 23 | How should a large order be sold? | Front-loaded, and faster the more volatile the stock | execution |
| 24 | What does each operation cost, and what dominates a risk run? | GARCH fits; AAD gives 202 Greeks for 1.6 prices | docs/benchmarks.md |
| 25 | What would past crises do to a portfolio today, and do VaR models cover crisis days? | Losses of 2 to 55% against one-day VaR of 1.4 to 3.8%; volatility-scaled models breach 2.5 to 3.7% of crisis days, not 1% | stress |
| 26 | Which construction methods hold up out of sample, does component ES predict where losses come from, and how should 10-day VaR be computed? | Minimum variance yes, mean-variance no; component ES errors of 4 to 10 points against 11 to 42 for capital weights; √10 × an adaptive model | portfolio |
| 27 | What does each design choice in a streaming risk engine buy? | Incremental updates: up to 717 times faster, drift below 10⁻¹²; lock-free queue: 27 to 53 times the throughput of a mutex; busy-polling: about 60 times lower median latency for one core | streaming |
| 28 | What does it take to serve the app from a tenth of a CPU core? | Compute what you can ahead (275 s to 3 ms), refuse early instead of queueing (longest wait 22 s against 85 s and growing), and sleep longer when idle (streams 10 times cheaper) | hosted-demo (py) |
| 29 | Does the redesign get a visitor to the answer, and explain it? | On phones the answer moved from the third screen to the first and the page became a fifth as long; 30 of 31 terms are explained where they appear (none before); every section is one click away; automated accessibility problems 19 to 0 | usability (js) |
| 30 | Which VaR method can be trusted for a book with options? | Implied volatility, not curvature, is what the usual methods miss: full repricing with spot moves only breached 6.7% (short straddle) to 49% (long straddle) of days, with VIX moves 1.2 to 1.7%; filtered historical with volatility moves held up best, also in crises, but its breaches cluster | options (cpp) |
| 31 | Do background jobs survive workers that crash? | Yes: 26 random kills lost no job and gave none two results (interrupted jobs ran again, 18% slower overall); a job restarts about one lease after its worker dies; without fencing a paused worker overwrote the newer result 5 times in 5, with it never | job-durability (py) |
| 33 | Does telling the results as a story show less at once, without leaving anything out? | Yes on a laptop: a card has a quarter of the words and numbers of the full page's first screen (61 against 268 words), all 39 cards fit one screen on a laptop and a phone, and all 40 summary figures are told; on a phone the gain is order rather than amount; presets reach the first card in under 0.1 s at 0.1 CPU | guided-flow (js) |
| 34 | Can a first-time visitor see their first number in under a minute? | Not at first: 71 to 92 s by the Keystroke-Level Model, mostly reading and small clicks. After a one-click example, one screen for own holdings and shorter copy: 26 s for the example, 47.5 and 57.5 s for 3 and 5 holdings typed by name, about a minute (60.1 s) when browsing the samples first; no accessibility problems in light or dark | pitch-check (js) |
| 35 | Can people bring their holdings in instead of typing them? | Files and pasted tables: yes, exactly (210/210 generated exports in 7 layouts, 2,740 holdings, with shuffled columns, cash, options, totals and accounts split in two). Screenshots: 55% of holdings at first, 96% after preparing the image and rebuilding rows from word positions, with every value read attached to the right holding. Importing beats typing from 5 holdings on, saving about 80 s at 20 | import-check (js) |
| 36 | Can the C++ engine run in the browser, give the same numbers and keep up with a finger? | Yes: a freestanding scenario kernel compiles to 4 KB of WebAssembly; native, WebAssembly and JavaScript give bit-for-bit identical VaR and ES on 300 real portfolios (with fused multiply-adds off natively); WebAssembly matches native speed and is 2 to 2.5x faster than JavaScript (8 µs for 3 years, 89 µs for 15 years x 25 holdings in Chromium); a slider updates on the next frame with no server requests, against 0.26 s for a server re-analysis | browser-engine (py, js, C++) |
| 37 | Do market "weather" regimes exist, can we see them in time, and do they help? | Partly: the HMM recovers known regimes (90.6% of days right vs 91.1% with true parameters, 2,500 days); out of sample on SPY 2005-2026, P(stormy) > 90% preceded 30% 20-day volatility vs 14% below 10% (corr with VIX 0.40), flagging 94% of 2008 and 96% of COVID but 0% of 2022 (fitted on a window with COVID: "not calm" 95%); as a VaR model it ranks 4th of 6 at 99% (1.75x expected breaches); C++ and Python agree to 3e-13 | regimes (py, C++) |
| 38 | How good is the record we can show, can it be trusted, and how soon does it mean anything? | Replayed 2006-2026 on the five samples, the app's forecast is right at 95% (1.00x expected crossings, 84 of 98 portfolio-years green, none red) and too optimistic at 99% (1.51x, every portfolio fails Kupiec; 65 green, 33 yellow, 0 red years). The nightly ledger equals the app's forecast to 3e-8 and the replay to 5e-8; all 1,000 random edits break its hash chain; at 99% Kupiec flags a 1.5x-too-optimistic model only 11% of the time after 250 live days (34% after 1,000); a nightly update takes 3.6 s | track-record (py) |
| 39 | How much of a portfolio's risk do simple factors explain, and do the drivers say the right thing? | Ten nightly ETF factors explain the most: out-of-sample R² 0.44 (median, 25 stocks) vs 0.36 for FF5+MOM and 0.32 for CAPM, 0.90 for the sample portfolios; the Euler split misreads correlated sector spreads (Big tech +33% defensive, −21% tech; 8 negative shares across 5 samples), the sequential split (market first) reads correctly with no negative shares and is steadier (0.010 vs 0.015 mean yearly change); C++ = Python to 1.5e-14 | factors (py, C++) |
| 40 | Do holdings fall together more than ordinary correlation says, and does it matter? | Yes: conditioning on the portfolio's own worst days biases correlation (+0.5 true → −0.32), past-21-day volatility does not (0.50); on 276 stock pairs 2007-2026 calm 0.24 vs turbulent 0.46 (275/276 pairs higher), worst-5% days coincide 28.9% vs 17.5% Gaussian (all 276 above) vs 26.0% t copula (ν ≈ 4); for a yearly-fixed 99% VaR the t copula beats the Gaussian in all five samples (1.33 vs 1.39x expected) but not plain historical (1.30x); C++ = Python to 5e-15; Knight's tau cut the step from 0.65 s to 0.02 s | tail-dependence (py, C++) |
| 41 | Do the playable explainers show the true numbers, run smoothly, work for everyone and read plainly? | Yes on everything measurable (no user study): histogram line = independent quantile to 1.4e-17, crisis replay = engine stress path exactly; 2,000 resampled paths missed the 1-in-100 week by 13.4%, 20,000 by 0.2% (opens in 35 ms; one-day 99% stays 8.5% off from data discreteness); animation frames 16.7 ms median and p95; axe 0 in light and dark, keyboard and reduced motion work; plain-words grade 7.9 → 5.5 after rewriting three cards | explainers (js) |
| 42 | Which 1-in-20 month is honest out of sample, and how much history do the holding-period figures need? | EWMA volatility × √21: 5.03% breaches in 11,023 later months (Kupiec LR 0.0), 8.1% in 2008/2020/2022; the overlapping 3-year quantile 6.6% (LR 55) and 15.7%; normal, bootstrap and √21 × one-day VaR near 5% overall but 12–13% in crisis years. Share of one-year holds ending down: full history (median 10 years) closer to the next 5 years than the last 3 years in 64% of 583 cases (MAE 0.160 vs 0.221) | Phase 37 cards |
| 43 | Do shared cards keep amounts private, reopen the same story and draw fast enough? | Yes: 0 dollar amounts drawn in 63 pictures with amounts hidden (every canvas string recorded), 63/63 links reopened the same card, median 66 ms / p95 84 ms from click to picture; the first version's blanked amounts and broken note were replaced by shares of the portfolio | Phase 38 sharing |

**Open questions**

These are not answered yet. Phases 20 onward take up several of them.

- How do the risk models behave on portfolios with options, where losses are not linear in returns?
- Does Heston calibrate to a real option surface as well as it does to its own synthetic prices?
- How much of a stock portfolio's risk is market beta, and how much is specific to the stocks?
- What does it cost to actually liquidate a position, and how much does that add to its VaR?
- Does Merton's distance to default rank real companies sensibly when given their real balance sheets?
- Do Gaussian correlations understate joint crashes, and by how much?
