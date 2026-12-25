**qre: a quantitative risk engine, built phase by phase**

qre is a C++23 risk engine with a Python reference implementation of every model. I built it as a learning project, to learn the math used in finance by implementing it from first principles: from probability and linear algebra through option pricing, stochastic volatility, tail risk and credit, to hedging and trade execution.

**Live demo:** https://qre-risk-engine.onrender.com. It runs on a free server that sleeps after 15 idle minutes, so the first visit can take about a minute. Prices are daily closes, updated automatically each trading evening; `python_reference/qre/web/README.md` lists the demo's limits.

**How it was built**  
Every phase follows the same order:
1. Research the math (the notes behind each phase).
2. Write a Python reference implementation.
3. Write the C++ implementation.
4. Test both, including tests that check the C++ against the Python to rounding.
5. Run an experiment that asks one concrete question about the method, and write up the answer.

The experiment write-ups (in `cpp/experiments/` and `python_reference/experiments/`) record what each method gets right, where it breaks, and what I found along the way, including bugs that only an experiment exposed.

**What it can do**

| Area | What's implemented |
| :---- | :---- |
| Foundations | RNG, distributions (normal, Student-t), covariance and Cholesky, root finding (bisection, Newton, Brent), Nelder-Mead |
| Data | validated CSV loading, corporate actions, quality checks (stale prices, bad ticks, unadjusted splits), point-in-time windows |
| Pricing | Black-Scholes with Greeks and implied volatility; Monte Carlo with variance reduction; Merton jump-diffusion; Heston (closed form, simulation, calibration) |
| Advanced Monte Carlo | Sobol quasi-random numbers, Brownian bridge, pathwise and likelihood-ratio Greeks, adjoint algorithmic differentiation (AAD) |
| Risk models | historical, parametric, Monte Carlo, EWMA, filtered historical simulation, GARCH, GARCH-t, extreme value theory (POT, conditional EVT) |
| Stress testing | replay of ten crises (2007 to 2025) with beta proxies for missing history, hypothetical shocks by Gaussian conditioning, reverse stress tests |
| Validation | rolling backtests, Kupiec and Christoffersen tests, Basel traffic light, ES backtest (Z2), FZ0 scoring, Diebold-Mariano tests |
| High dimensions | PCA, Ledoit-Wolf shrinkage, random-matrix eigenvalue clipping |
| Portfolio construction | minimum variance, mean-variance, risk parity and inverse volatility, with weight limits and short positions; component VaR and ES; 10-day VaR five ways |
| Model combination | an adaptive engine that scores every model daily and combines them |
| Credit | Merton structural model, KMV asset estimation, Black-Cox first-passage default |
| Hedging | deep hedging: a neural-network policy trained to minimize CVaR, with hand-written backpropagation |
| Execution | Almgren-Chriss optimal liquidation and its efficient frontier |
| Streaming | `qre_stream`: VaR updated on every price tick in O(N + T), a lock-free single-producer/single-consumer queue, an allocation-free latency histogram, and a WebSocket/HTTP server written from scratch over POSIX sockets |
| Backend | optional accounts (scrypt, hashed session tokens), saved portfolios, and long runs as background jobs: a Postgres or SQLite record per job, a Redis queue, leases, retries and fencing; SQL migrations |
| Tools | `qre_run`, a config-driven, multi-threaded daily risk report; `qre_stream`, live risk over WebSocket; a web app (local or hosted) for analyzing, stress-testing and optimizing any portfolio (shorts allowed), with a live stream panel |

**Quick start**

    cmake -B build -S cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
    ctest --test-dir build                                    # C++ tests

    python3 -m venv .venv && source .venv/bin/activate
    pip install -e "python_reference[test,web]"               # the Python package, pytest and yfinance
    (cd python_reference && python -m pytest -q)              # Python tests

    build/apps/qre_run --config configs/daily_risk.conf       # daily risk report -> runs/daily/report.md
    qre-web --open                                            # portfolio risk app at http://127.0.0.1:8000
    build/apps/qre_stream --data data/market_data/adjusted_close.csv --holdings AAPL=100,JPM=50   # live risk on ws://127.0.0.1:8001

Run these from the repo root. `configs/README.md` documents the run configuration, `python_reference/qre/web/README.md` the app, and `docs/architecture.md` how the pieces fit together. On macOS, if the Apple compiler is too old for C++23, configure with `-DCMAKE_CXX_COMPILER=$(brew --prefix llvm)/bin/clang++`.

To see the app without installing anything but Docker, run the same image as the public demo (stored prices, no downloads):

    docker compose up --build                                 # then open http://localhost:8000

Compose also starts Postgres and Redis for accounts and background jobs (Phase 26). Locally `qre-web` keeps them in SQLite (`runs/qre.db`) with an in-memory queue; `pip install -e "python_reference[backend]"` and `DATABASE_URL` / `REDIS_URL` switch it to Postgres and Redis.

**Roadmap**

| Phase | Focus | Experiment | Status |
| :---- | :---- | :---- | :---- |
| 0 | Foundation and repository (CMake, CI, tooling) | | Done |
| 1 | Probability and randomness | 1: convergence of empirical estimators | Done |
| 2 | Calculus and linear algebra | 2: sample covariance stability as N approaches T | Done |
| 3 | Statistics and financial data | 3: volatility estimates across lookback windows | Done |
| 4 | Numerical methods and optimization | 4: Newton-Raphson failure modes | Done |
| 5 | Financial math and derivatives (Black-Scholes) | 5: implied volatility recovery by three solvers | Done |
| 6 | Monte Carlo | 6a, 6b: convergence, variance reduction, Monte Carlo vs Black-Scholes | Done |
| 7 | Portfolio simulation and risk (VaR/ES) | 7: historical vs parametric vs Monte Carlo VaR/ES | Done |
| — | Data-layer hardening | 8: how data errors distort VaR/ES | Done |
| — | Backtesting | 9: what 500 days of backtesting can prove | Done |
| — | Adaptive volatility (EWMA, GARCH, GARCH-t) | 10 to 12: EWMA and FHS, GARCH, Student-t GARCH | Done |
| 8 | Stochastic processes | 13: stochastic calculus checked numerically | Done |
| 9 | Stochastic volatility (Heston) | 14a, 14b: simulation bias, smile shape, calibration | Done |
| 10 | High-dimensional risk (RMT) | 15: shrinkage and random-matrix clipping | Done |
| 11 | Tail risk and model uncertainty | 16: extreme value theory and model risk | Done |
| 12 | Advanced Monte Carlo and AAD | 17: quasi-Monte Carlo and Greeks by AAD | Done |
| 13 | Adaptive risk engine | 18: scoring and combining models | Done |
| 14 | Production research system | 19: reproducibility, parallelism and cross-language checks | Done |
| 15 | Interactive portfolio risk app | 20: six example portfolios | Done |
| 16 | Merton credit model | 21: spreads, first passage and asset estimation | Done |
| 17 | Deep hedging | 22: neural hedging with costs and stochastic volatility | Done |
| 18 | Optimal execution | 23: Almgren-Chriss trade-offs | Done |
| 19 | Tooling: packaging, CI on two platforms, sanitizers, benchmarks | 24: where the time goes | Done |
| 20 | Stress testing and scenarios; live data in the app | 25: what past crises would do, and what VaR misses | Done |
| 21 | Portfolio construction, component risk, short positions, 10-day VaR | 26: which methods hold up out of sample | Done |
| 22 | Streaming risk engine: incremental VaR, lock-free queue, WebSocket server | 27: what each design choice buys in latency | Done |
| 23 | Hosted demo: Docker image, deploy on every merge, limits for a public server | 28: what serving from a tenth of a CPU takes | Done |
| 24 | User-friendly app: Simple / Expert, plain-English summary, tabs, explanations, phone layout | 29: does the redesign get a visitor to the answer | Done |
| 25 | Options in the portfolio: Greeks, delta to full-repricing VaR, implied-volatility moves | 30: which VaR method can be trusted for a book with options | Done |
| 26 | Backend: accounts, saved portfolios, background jobs on Postgres and Redis | 31: do jobs survive workers that crash | Done |
| 27 | Risk service: C++ HTTP/JSON API, OpenAPI, Prometheus metrics and tracing, load testing, Python package (pybind11 wheels) | 32: where the service spends its time under load | Done |
| 28 | Guided flow: pick a portfolio, two questions, then the results told one card at a time | 33: does a story show less at once without leaving anything out | Done |
| 29 | One-sentence pitch: landing with a live example, one-click example, three detail levels, remembered settings, dark mode | 34: can a first-time visitor see their first number in under a minute | Done |
| 30 | Connect your portfolio: broker export files, pasted tables and screenshots, read in the browser; latest prices for share counts | 35: can people bring their holdings in instead of typing them | Done |
| 31 | The engine in the browser: a freestanding C++ scenario kernel compiled to a 4 KB WebAssembly module; drag-to-see sliders | 36: can the C++ engine run in the browser, give the same numbers and keep up with a finger | Done |
| 32 | Market regimes: a Gaussian hidden Markov model in both engines (regime report, a ninth VaR model), portfolio weather | 37: do market "weather" regimes exist, can we see them in time, and do they help | Done |
| 33 | Live track record: nightly forecasts written before the outcome, hash-chained and committed with the prices; scoreboard with a 20-year replay | 38: how good is the record we can show, can it be trusted, and how soon does it mean anything | Done |
| 34 | Factor breakdown in both engines (OLS, Euler and sequential splits, per-holding betas) on ten nightly ETF factors; "what drives it" card | 39: how much of a portfolio's risk do simple factors explain, and do the drivers say the right thing | Done |
| 35 | Tail dependence in both engines (calm and turbulent correlations, Kendall's tau in O(n log n), empirical tail dependence); the link network card | 40: do holdings fall together more than ordinary correlation says, and does it matter | Done |
| 36 | Playable "How we worked it out": days dropping into a histogram (WebAssembly kernel), resampled futures, a crisis replay to scrub; plain words, formula and code layers | 41: do the explainers show the true numbers, run smoothly, work for everyone and read plainly | Done |
| 37 | What's in it for you: could you ride out a bad month (1-in-20 month, how often holds of a month to three years ended down, the deepest fall and its recovery), a comfort-vs-reward slider into government bonds, a watch list that flags when the bad day moves | 42: which 1-in-20 month is honest out of sample, and how much history the holding-period figures need | Done |
| 38 | Shareable cards: each card as a 1200 × 630 picture (amounts hidden by default) and a link that reopens the same story at that card; a swipe that follows the finger and leaves sliders alone | 43: do shared cards keep amounts private, reopen the right story and draw fast | Done |
| 39 | CI performance and accuracy gate: eight fixed workloads counted in instructions under valgrind against the base branch built in the same job (fail at +5%), golden results, page-weight budgets | 44: can a gate catch slowdowns on a shared machine without false alarms | Done |
| 40 | AAD tail Greeks: the sensitivity of an option book's VaR and ES to every price, implied vol, quantity and the rate in one backward pass; Euler shares of the bad days; "what moves this book's bad days" in the options tab; `qre_native.option_tail_greeks` | 45: are the gradients right, what do they cost, and does hedging the tail beat delta | Done |
| 41 | Implied-volatility surface: SVI fitted to the SPY, QQQ and AAPL option chains (forwards from put-call parity, Treasury discounting, butterfly and calendar penalties), Heston calibrated to it, the smile in the options tab and blank vols read from it | 46: how well SVI fits real chains, between and beyond the quotes, and whether it matters for risk | Done |
| 42 | Liquidity-adjusted VaR and ES: square-root market impact on each holding's daily dollar volume, risk while selling, the best participation rate; "Selling in a hurry" story card; daily volumes refreshed nightly | 47: when liquidity matters, how sure the model is, and whether selling slowly helps | Done |

Two changes from the original plan:
- **Data layer.** I hadn't planned a data layer, but by Phase 7 it was clear it was needed before going further. Real prices have gaps, stale quotes, bad prints and splits, and every later result depends on catching them.
- **Backtesting and validation.** A risk model only matters if its forecasts hold up against what actually happened. After hardening the data I added out-of-sample backtesting, and every later model is judged by it.

**Some things the experiments found**
- **Model choice vs uncertainty:** the ten risk models disagreed on next-day VaR by about ±9%, but one model's own sampling uncertainty was larger (±15%).
- **Combining models:** averaging the models beat picking the best recent one. The data could not tell the good models apart.
- **Optimizer model risk:** on two of 503 windows, the C++ and Python GARCH optimizers found different peaks of an almost flat likelihood, and VaR moved by up to 9%.
- **Quasi-Monte Carlo:** Sobol points with a Brownian bridge needed 1/4,000th of the paths plain Monte Carlo did, and AAD computed 202 sensitivities for about 2 times the cost of one price.
- **Credit:** Merton's model puts near-zero spreads on short-maturity debt (the credit spread puzzle). Estimating asset volatility from historical equity volatility understates a deteriorating firm's default probability badly.
- **Deep hedging:** a small network trained only on the tail of hedging losses matched Black-Scholes delta when trading was free. With 1% trading costs it cut the 95% CVaR of hedging losses by 21%, mostly by trading 29% less.
- **Execution:** the first reduction in execution risk away from TWAP is nearly free, and a risk-averse seller front-loads the order and finishes within a few days, however long it is allowed.
- **Stress testing:** on 5,462 crisis days, historical VaR was breached on 5.8% of days instead of 1%, and volatility-scaled models (filtered historical simulation, conditional EVT) on 2.5 to 3%. Correlations from past crises predicted 2022 badly: bonds and stocks fell together.
- **Portfolio construction:** over 20 years out of sample, minimum variance cut volatility by 23 to 53% against equal weights in every universe; mean-variance with historical average returns had the worst risk-adjusted results. In a 60/40 portfolio, stocks carry about 100% of the tail risk.
- **10-day VaR:** √10 times an adaptive 1-day model was better calibrated than GARCH multi-day forecasts, which relaxed too quickly after calm periods.
- **Streaming:** updating VaR incrementally costs 0.1 to 0.7 microseconds a tick for books of 10 to 1,000 assets, up to 717 times less than recomputing, and drifts less than 10⁻¹² from the exact value over 10 million ticks. The lock-free queue moved 27 to 53 times more messages a second than a mutex queue.
- **Options:** over 5,026 days of SPY option books, repricing every option under past price moves still breached the 99% VaR on 6.7% of days for a short straddle and 49% for a long one. Moving implied volatility with the VIX in the same scenarios brought both to about 1.3 to 1.7%; delta-normal VaR forecast gains for short straddles and was breached on up to 57% of days.
- **Background jobs:** 26 random kills of worker processes lost no job and gave none two results; interrupted jobs ran again about one lease later. Without fencing tokens, a worker that paused past its lease and woke up overwrote the newer result every time.
- **The pitch, tested:** "see how much your investments could lose on a bad day, and why, in under a minute" failed our own test at first (71 to 92 seconds for a first-time visitor). After a one-click example, a single screen for your own holdings and shorter copy, the main route takes 26 seconds and typing in five holdings 58.
- **Bring your holdings in:** exports from Fidelity, Schwab, Vanguard, E*TRADE and Robinhood, and tables pasted from a broker's site, were read exactly (210 of 210 generated files, 2,740 holdings), in the browser. Screenshots went from 55% to 96% of holdings found once the image was prepared and rows were rebuilt from word positions; a missed holding is shown as missing, never as a wrong number. From 5 holdings on, importing beats typing; at 20 it saves about 80 seconds.
- **The engine in the browser:** one freestanding C++ header compiles natively and to a 4 KB WebAssembly module with no imports. On 300 real portfolios the native, WebAssembly and JavaScript builds gave bit-for-bit identical VaR and ES (once fused multiply-adds were turned off natively). WebAssembly ran as fast as native C++ and 2 to 2.5x faster than JavaScript: 8 µs for 3 years of a portfolio, so a slider updates the bad day on the next frame, where a new mix used to mean a quarter-second analysis on the server.
- **Market weather:** a hidden Markov model recovers known regimes almost as well as the true parameters (90.6% of days right against 91.1%). On SPY, strictly out of sample, a forecast above 90% "stormy" was followed by 30% volatility over the next 20 days against 14% below 10%, and it flagged 94% of the 2008 crisis and 96% of the COVID crash. As a VaR model on its own it is middling (behind GARCH-t and filtered historical simulation), so it drives the weather card, not the bad-day figure.
- **A track record that cannot be edited:** every trading evening the demo writes down tomorrow's bad-day figure for each sample portfolio before tomorrow's prices exist, sealed in a SHA-256 chain and committed with the prices (all 1,000 tampering attempts in the test were caught). Replayed over 20 years, the figure is right at 95% (1,232 crossings against 1,226 expected) and too optimistic at 99% (1.5 times the crossings, worst in sudden shocks), and the scoreboard says so. At 99% even a model 50% too optimistic needs years of live days to expose, so the replay sits beside the live record.
- **What drives the risk:** ten ETF factors built from the stored prices explain 44% of single stocks' daily moves out of sample, against 36% for the Fama-French five factors plus momentum and 32% for the market alone. The first, exact split was misleading (Big tech: +33% "defensive", −21% "tech", because the market itself is tech-heavy); splitting sequentially, market first, reads correctly (75% "the stock market"), has no negative shares and is steadier year to year.
- **Falling together:** picking "bad days" by the portfolio's own worst returns turned a true correlation of +0.5 into −0.32; picking them by the three weeks before recovers 0.50. Measured that way, links between 276 pairs of stocks rose from 0.24 on calm days to 0.46 on turbulent ones (275 of 276 pairs), and worst days coincided 29% of the time against 17.5% for a Gaussian model with the same correlation. A t copula (about 4 degrees of freedom) explains most of the gap, but for the 99% bad-day figure fresh marginals matter more than the joint tail.
- **Explainers you can play with:** the histogram's bad-day line (WebAssembly) matches an independent quantile to 1e-17 and the crisis replay is the engine's own path; every animation frame arrived on time at 60 Hz, with no accessibility problems in light or dark, keyboard-only use and reduced motion. Two fixes came from measuring: 2,000 resampled futures left the 1-in-100 week 13% off (20,000 brings it within the seed spread), and rewriting three cards took the plain-words reading grade from 7.9 to 5.5.
- **What it means for you:** the obvious 1-in-20 month (the 5% quantile of the last 3 years' overlapping months) was beaten in 6.6% of 11,023 later months and nearly 1 in 6 in 2008, 2020 and 2022; today's EWMA volatility scaled to a month was beaten in 5.0%, and in 8.1% of crisis-year months. Three years are too few for "how often did a year's hold end down": the full history was closer to the next five years in 64% of cases, so those bars use up to 15 years.
- **Shareable cards:** in 63 cards of the five sample stories, no dollar amount was drawn on the picture with amounts hidden (checked on every string the canvas drew), every link reopened the same card, and a picture took a median 66 ms.
- **Performance gate:** instruction counts repeated exactly across runs while wall time on the same machine spread by up to 59%; planted slowdowns of +41%, +82% and +2,241% failed the gate, a changed result failed the accuracy check, and a no-op change moved every case by 0.000%. Run `python3 tools/perf_gate.py --head build/apps/qre_perf --update-golden` when a pull request changes results on purpose.
- **What moves an option book's bad days:** AAD gives every sensitivity of the ES for about one extra revaluation (8 to 820 times cheaper than bumping), exact where a "1%" bump was wrong for half the books because it reshuffled the tail. Hedging a short SPY put to minimize ES instead of to Black-Scholes delta cut the realized 99% ES by a further 24% over 2008–2026 (better in 18 of 19 years): it sells about twice the shares, because the scenarios know volatility jumps when prices fall.
- **The volatility surface:** SVI follows real SPY, QQQ and AAPL quotes to 0.2–0.4 vol points (inside the bid-ask spread for 95% of QQQ and AAPL quotes), where one vol per expiry misses by 6–10 and Heston by 2–4 (failing Feller everywhere). Straight lines between neighbouring strikes interpolate better, but beyond the last quote SVI is 4 times more accurate. Pricing every strike at the VIX, as the app did, overpriced at-the-money SPY options by 4.3 vol points and underpriced a 5% out-of-the-money put by 1.1.
- **Liquidity:** one holding adds a tenth to its 99% bad day once the stake is 5.4% of a day's trading, whatever its volatility; a diversified portfolio crosses sooner (the six large stocks at about $178 million). The impact coefficient alone moves that by a factor of 9, square-root impact makes selling slowly save little (4% at $10 billion), and volume-based liquidity looked better, not worse, in March 2020: volume is not depth. The model ranks 47 holdings like the Amihud illiquidity ratio (Spearman 0.90).
- **Guided flow:** a story card shows a quarter of the words and numbers of the full page's first screen on a laptop, every card fits one screen on a laptop or phone, and every figure of the summary is still told. Presets reach their first card in under 0.1 s on a tenth of a CPU core.
- **Usability:** on a phone the answer moved from 1,343 px down the page to 413, the page became a fifth as long, and 30 of 31 technical terms gained an explanation where they appear (none had one before).
- **Hosting:** on a tenth of a CPU core, a full eight-model analysis takes 275 seconds. Computing the examples when the image is built made them take 3 milliseconds, and refusing requests beyond a short queue kept the longest wait at 22 seconds under any load, against 85 and growing without a limit.
- **The risk service under load:** giving each worker thread its own connection let 8 idle browser-style connections starve every busy client; a poller that hands out one request at a time never starved anyone but was 2.6 times slower for a busy client, and a 200 µs linger won most of that back (39,000 → 60,000–65,000 requests a second). Looking cache hits up by their raw bytes made them 9 to 34 times faster. The same engine is a Python package, `qre_native`, that matches the pure-Python reference to 1e-12.
- **Bugs found by experiments, now fixed with regression tests:**
  - GARCH-t degrees of freedom drifting to 10¹⁶
  - a Student-t function that failed on macOS only
  - a GPD fit started outside its support

**Why Python and C++?**  
Python is for prototyping algorithms and checking closed forms; C++23 is for performance. Every C++ module is checked against its Python counterpart before I treat it as correct, which separates language-level bugs from mathematical errors. CI builds and tests both on Linux and macOS on every push to main, runs the C++ tests again under address and undefined-behavior sanitizers and the threaded code under ThreadSanitizer, and runs a daily risk report through both engines on the real data, failing if they disagree beyond 10⁻⁹. It also builds the demo's Docker image, runs it under the free host's limits and uses it as a visitor would; only a commit that passes everything is deployed.

**Repository layout**

| Path | Contents |
| :---- | :---- |
| cpp/include/qre/ | the engine (header-only): core, data, distributions, linalg, pricing, montecarlo, models, risk, stats, credit, hedging, execution, engine |
| cpp/apps/ | qre_run, qre_stream |
| cpp/tests/, python_reference/tests/ | GoogleTest and pytest suites, one file per topic |
| cpp/benchmarks/ | Google Benchmark suite (results in docs/benchmarks.md) |
| cpp/experiments/, python_reference/experiments/ | one folder per experiment: code, results (CSV) and write-up |
| python_reference/qre/ | Python reference implementations, the Python engine and the web app |
| configs/ | run configurations for qre_run and the app |
| data/ | the bundled daily prices (six large US stocks, 2021 to 2023) |
| Dockerfile, docker-compose.yml, render.yaml, deploy/ | the demo image, how it is hosted, and a smoke test that checks a running server from outside |
| docs/ | architecture, the research question behind each experiment, benchmarks, my progress log |
| tools/ | data download scripts |
