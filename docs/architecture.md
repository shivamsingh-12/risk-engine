**Architecture**

qre is two implementations of the same models, plus the tools built on them.

**Layout**

| Layer | C++ (`cpp/include/qre/`) | Python (`python_reference/qre/`) | What it holds |
| :---- | :---- | :---- | :---- |
| Foundations | `core`, `distributions`, `linalg`, `optimization`, `estimators`, `stats` | `linalg`, `stats` (numpy and scipy cover the rest) | RNG, normal and Student-t, covariance, Cholesky, shrinkage, PCA, root finding, Nelder-Mead |
| Data | `data` | `data` | CSV loading, corporate actions, quality checks, returns, rolling windows, point-in-time views |
| Pricing | `pricing`, `models`, `montecarlo`, `autodiff` | same names | Black-Scholes, Heston, Merton jumps, OU, GBM and SDE simulation, Sobol, Brownian bridge, Greeks, AAD |
| Risk | `risk` | `risk` | VaR/ES models, EWMA, GARCH, EVT, backtests, scoring, model combination, stress tests, component risk, multi-day VaR, option books (Greeks, seven VaR methods) |
| Portfolio construction | `portfolio` | `portfolio` | minimum variance, mean-variance, risk parity, the constrained QP solver |
| Applications of the models | `credit`, `hedging`, `execution` | same names | Merton credit, deep hedging, Almgren-Chriss |
| Engine | `engine`, `cpp/apps/qre_run.cpp` | `engine` | config parser, thread pool, the daily risk run, report writer |
| Streaming | `stream`, `cpp/apps/qre_stream.cpp` | `stream` (the incremental math) | lock-free SPSC queue, latency histogram, incremental VaR, synthetic feed, WebSocket/HTTP server, the pipeline |
| Service | `service`, `cpp/apps/qre_serve.cpp`, `qre_load.cpp`; `python_bindings/` | | HTTP/1.1 server (poller + worker pool), JSON, OpenAPI, Prometheus metrics, response cache; the engine as the `qre_native` Python package (pybind11) |
| App | | `web` | HTTP server, data download, analytics, React front end; starts `qre_stream` for the live panel; accounts, saved portfolios and background jobs (`db`, `accounts`, `jobs`, `backend`); `web/demo.py` is the public version |

**Design decisions**

- **Header-only C++.** Every module is a header under `cpp/include/qre/`, and the CMake target `qre` is an INTERFACE library that carries the include path and Eigen. Nothing has to be linked or installed, and each experiment and test compiles only what it includes.
- **Python is the reference, C++ is the product.** A model is written in Python first, where numpy and scipy make the math easy to check against closed forms and other libraries. The C++ version is then tested against the Python numbers to rounding, usually with the Python values hard-coded in the C++ test. A disagreement is a bug in one of them, and finding which has caught real errors (see the README's list).
- **Errors are exceptions with types.** `core/exceptions.hpp` defines the hierarchy. Functions validate their inputs and throw, and the engine and CLI turn exceptions into messages and exit codes.
- **Randomness is explicit.** Every simulation takes a seed or an RNG. Parallel work derives one stream per task from the seed and the task index, so results do not depend on the number of threads.
- **The engine is a pure function of its config.** `qre_run` reads a `key = value` file, runs every model over a rolling window, and writes CSV files, a Markdown report and a manifest with a fingerprint of the inputs and outputs. The Python engine reads the same config and writes the same files, and `qre.engine.compare` checks the two runs against each other. CI does this on every push.
- **The web app is a thin layer.** It downloads and checks prices, writes a config, runs `qre_run` (or the Python engine if there is no build), and reads the report back. The risk numbers in the browser are the engine's own.

**How a daily risk number is produced**

1. `data/csv_loader.hpp` loads and validates the price file, and `data/quality.hpp` flags stale prices, bad ticks and unadjusted splits.
2. Prices become portfolio returns under the configured weights (`risk/pipeline.hpp`).
3. For each day in the backtest, each model forecasts next-day VaR and ES from the previous `window` days (`risk/backtest.hpp`). Days are independent, so they run on the thread pool (`engine/parallel.hpp`).
4. The forecasts are scored against what happened (FZ0 loss, `risk/scoring.hpp`) and combined (`risk/adaptive.hpp`).
5. Coverage tests (Kupiec, Christoffersen, Basel traffic light, the ES Z2 test) judge each model and the combination.
6. `engine/report.hpp` writes the results.

**Testing**

- `cpp/tests/` (GoogleTest) and `python_reference/tests/` (pytest), one file per topic with matching names.
- Three kinds of test: closed forms and identities, C++ against Python values, and regression tests for bugs found by experiments (`test_regressions.cpp`).
- The C++ tests execute 97% of the lines in `cpp/include/qre/` (measured with gcov; CI reports it on every run).
- CI builds with GCC on Linux and Clang on macOS, runs both suites, runs the C++ tests again under AddressSanitizer and UndefinedBehaviorSanitizer, and compares the two engines end to end.

**The streaming pipeline (Phase 22)**

```
feed thread ──Tick──▶ SpscQueue ──▶ risk thread ──snapshot (mutex, 10/s)──▶ server thread ──WebSocket──▶ browser
 (synthetic or        (lock-free)    IncrementalRisk: O(N + T) per tick      poll(), non-blocking sockets,
  stdin quotes)                      LatencyHistogram per tick               slow clients dropped
```

- The feed and risk threads share only the queue. Each side writes one index and reads the other's with acquire/release ordering; there are no locks on the tick path.
- The risk thread publishes a snapshot a few times a second under a mutex. The server thread touches nothing else, so a slow client can delay its own updates but never a tick.
- `IncrementalRisk` keeps x (exposures), m = Σx, σ² = x'Σx and the scenario losses L = −Rx. A tick in asset i updates them with one column of Σ and one column of R, and resynchronizes from scratch every 100,000 ticks as insurance.
- The server listens on 127.0.0.1 only and rejects browser origins other than localhost.
- CI runs the queue, pipeline and server tests under ThreadSanitizer, plus `qre_stream` itself under load.

**The hosted demo (Phase 23)**

```
merge to main ──▶ GitHub Actions (all jobs) ──green──▶ Render builds the Dockerfile ──/healthz ok──▶ traffic switches
visitor ──HTTPS──▶ Render's proxy ──▶ qre.web --demo ──▶ baked result | cache | one calculation slot ──▶ qre_run
                                            └─ /stream/<token>, WebSocket passed through ──▶ that visitor's qre_stream
```

- `DemoApp` subclasses the local `App`, so both serve the same routes and numbers. It changes what a public server must: where prices come from, how much one visitor can ask for, and what an error reveals.
- The image has two stages. The compiler stays in the first; the second has Python, numpy, scipy, the two C++ programs and one price file. The examples' results are computed during the build, so a failing engine fails the build, not a visitor.
- Load is bounded at every step: 64 connections, a request rate per visitor, one calculation at a time with four waiting, a time limit on the engine, 32 MB of cached results, three streams of two minutes. Beyond a limit the answer is 429 or 503 with `Retry-After`, never a growing queue.
- `qre_stream` still listens on localhost only. The Python server checks the browser's origin and an unguessable token, then copies bytes between the two sockets.
- React and htm are served from the repo, so the page loads nothing from other sites and its Content-Security-Policy can say so.
- The container runs as an unprivileged user and also works with a read-only filesystem and no capabilities (`docker-compose.yml`).
- Prices stay current without visitors causing downloads: a scheduled workflow appends each trading day's closes (checked against the stored returns), builds and smoke-tests the image, commits, and starts a deploy through Render's deploy hook, because commits pushed by a workflow do not start CI and Render deploys only after CI passes.
- `/healthz` reports the running commit. `deploy/smoke.py URL` checks a server from outside; CI runs it against the image under 0.1 CPU and 512 MB.

**Accounts and background jobs (Phase 26)**

```
page ──POST /api/jobs──▶ server: check the request ─▶ jobs table (Postgres) ─▶ job id onto the queue (Redis)
                                                                                     │ BLMOVE ready → processing, lease
page ◀──GET /api/jobs/<id> (progress, result)── jobs table ◀── worker: claim (new token) ─▶ handler ─▶ finish if token still holds
```

- The database is the record; the queue only carries ids. Anything the queue loses, the database still has: a server that starts with an in-memory queue puts every unfinished job back in it.
- A worker holds a lease on each job it takes (120 s, renewed every 20 s). Any worker returns jobs with expired leases to the queue, so a job whose worker died runs again elsewhere: at least once, never silently dropped. The handlers compute and return, so running one twice wastes time but changes nothing.
- Each attempt claims the job with a new random token, and progress and the result are written only while that token is the job's claim. A worker that was presumed dead and comes back finds its token replaced and stops (fencing).
- Retries: 5, 20, 80 s apart; a user's mistake (a ticker with no data) fails at once and is not retried. A job is keyed by a hash of its kind and request, so pressing the button twice makes one job.
- The same SQL runs on SQLite (local, tests) and Postgres (demo, CI); a test matrix runs every backend test on both, and on the in-memory queue and Redis.
- Sessions: a random token in an HttpOnly cookie; the database keeps only its SHA-256 hash, so a copy of the database cannot be used to sign in. Passwords: scrypt. Changing requests must be JSON from the page's own origin.

**The risk service (Phase 27)**

```
client ──TCP──▶ poller thread (idle connections, poll) ──request ready──▶ worker pool ──▶ parse → validate → cache → compute
                       ▲                                                        │
                       └──────── connection handed back (after a 200 µs linger) ┘
```

- One poller thread watches every idle connection, and a fixed pool of workers serves requests. A worker gets a connection only when a request has arrived. Giving each worker its own connection let eight idle connections starve every busy client (Experiment 32).
- After answering, a worker waits up to 200 µs for the same connection's next request, and only if no other connection is queued. This won back most of the cost of handing every request over (39,000 → 60,000–65,000 requests a second for a busy client).
- The cache is looked up by the request's raw bytes before anything is parsed: a hit is 9 to 34 times faster than parsing first. Numbers are read with `std::from_chars`.
- Every answer carries a Server-Timing header (parse, validate, compute). `/metrics` serves Prometheus counters and latency histograms, and `docker compose --profile observability` starts Prometheus and Grafana with a dashboard.
- The same engine is the `qre_native` Python package (pybind11, scikit-build-core). It releases the GIL while computing and matches the pure-Python reference to 1e-12. CI builds and tests wheels for CPython 3.10–3.13 on Linux and macOS, and publishes them to PyPI on a version tag once the trusted publisher is set up.

