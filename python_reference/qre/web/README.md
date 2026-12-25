**Portfolio risk app (Phases 15 and 20 to 29)**

An interactive page for testing the risk of any portfolio: enter tickers and weights, and it shows tomorrow's VaR
and Expected Shortfall from all eight engine models and their combination, volatility (realized, EWMA, GARCH),
each holding's share of the risk, correlations, drawdowns and how the forecasts would have done in a backtest.

Phase 20 added:
- **Stress tests:** what ten past crises (2007 to 2025) would do to the portfolio today, a "what if" for shocks to
  any tickers (e.g. SPY −20%, or SPY −15% and TLT −10% together), and a reverse stress test (the market fall that
  would cost a given amount). A holding that did not trade during a crisis is replaced by its beta to SPY, and the
  page says so.
Phase 21 added:
- **Short positions:** a negative weight is a short; weights are scaled to sum to 100% (gross exposure up to 500%).
- **Component VaR and ES:** each holding's part of the 1-day VaR (normal) and ES (historical), in dollars.
- **10-day risk:** VaR and ES over 10 days by five methods (Experiment 26).
- **Suggest weights:** minimum variance, risk parity, mean-variance, inverse volatility or equal weights for the same
  holdings, with a largest-weight limit and optional shorts, and a button that applies them.

Phase 22 added:
- **Live stream:** starts `qre_stream` for the portfolio and shows value, P&L and 1-day VaR updating on every tick
  over a WebSocket, with the tick-to-risk latency. The source is a simulated market with the holdings' own
  covariance (a trading day passes in about a minute) or live Yahoo Finance quotes polled every 5 seconds. Needs
  `qre_stream` built (`cmake --build build`).

Also from Phase 20:
- **Refresh data:** downloads prices again instead of using the copy saved in the last 12 hours.
- **Live mode:** re-runs the analysis every minute. While the US market is open, the latest intraday prices
  become a provisional row for today, so today's P&L and the risk numbers move during the day; outside trading
  hours it keeps the last close.

**Run it** (from the repo root, after building the C++ engine with `cmake --build build`):

    pip install -e "python_reference[web]"      # once: the package and yfinance (the bundled data works without it)
    qre-web --open                              # or: python -m qre.web --open

The page opens at http://127.0.0.1:8000/. Options: `--port`, `--qre-run PATH` (default `build/apps/qre_run`),
`--cache-dir DIR` (default `runs/cache`). Without a built `qre_run` it falls back to the Python engine, which is
much slower for the GARCH models, so it defaults to the four fast models in that case.

**Options (Phase 25)**

The Options tab adds calls and puts on the holdings (presets: protective puts, covered calls, a sold straddle). It
shows the portfolio's value with them, the Greeks of each position, a chart of the options' profit and loss if
prices moved now (with implied volatility lower, unchanged and higher), and the one-day 99% VaR and ES by the seven
methods of `qre/risk/options.py`. The method marked ✓ is filtered historical simulation with implied-volatility
moves, which held up best in Experiment 30; it needs the VIX, which the stored data and Yahoo Finance have and the
bundled six stocks do not. Implied volatility is the visitor's own figure, the VIX for SPY, or the holding's EWMA
volatility; a later phase replaces that with implied volatilities read from option prices (`options_app.py`).

**The landing and settings (Phase 29)**

The page opens on one sentence: *See how much your investments could lose on a bad day, and why, in under a minute.*
Beside it, a real example (the first sample's results) cycles through three ideas. "Show me an example" goes straight
to that sample's story; "Use my own holdings" opens one screen with the holdings and the two questions (Enter takes a
suggestion and moves to the next box; rows add themselves). Inside a story, the amount and caution can be changed
without starting again. Settings (the header button) holds how much detail (Just the gist: four cards; Show me more:
every card with how it was worked out; Everything: the technical line on each card and the Expert full view), the
usual amount and caution, light or dark, and motion; they and the last portfolio are kept in this browser only, and
"Forget" clears them. On the demo, a request answered from stored results does not count against the rate limit.

**Bringing holdings in (Phase 30)**

"Use my own holdings" offers three ways in besides typing: a broker's export file (Fidelity, Schwab, Vanguard, E*TRADE,
Robinhood's account activity report, or any CSV with a symbol column and a shares or value column), a table copied from
a broker's website, or a screenshot of the holdings screen. Everything is read in the browser (`static/imports.js`;
screenshots with Tesseract.js); only ticker symbols are sent, to `/api/quotes`, for the latest closes that turn share
counts into values. A review table lists what was found, with tick boxes, and what was set aside and why (cash, money-
market funds, options, totals, a symbol that could not be read). The screenshot reader (~15 MB) is not in git:
`python tools/fetch_ocr.py` downloads the pinned packages and checks their sha512 hashes (the Docker build runs it);
without it the screenshot button is hidden. The reader's tests: `node --test python_reference/tests/js/imports.test.cjs`.

**Drag to see (Phase 31)**

The story's "Try a different mix" card has a slider per holding (long-only portfolios); the others make room as one
moves, and the bad day and each holding's share of the bad days are recomputed on the visitor's device as they drag.
The page fetches the daily returns once (`POST /api/scenarios`: float32, row-major, base64) and runs the scenario
kernel (`cpp/include/qre/kernel/scenario.hpp`) compiled to WebAssembly (`static/engine/qre.wasm`, rebuilt by
`cpp/wasm/build.sh`; needs clang and wasm-ld) through `static/engine.js`, which also holds a JavaScript copy as a
fallback. "Retell the story with this mix" runs the full analysis on the new weights.

**Portfolio weather (Phase 32)**

Every analysis now asks the engine for its regime report (`regimes = auto` in the run config): a Gaussian hidden
Markov model of the portfolio's daily returns with 2 or 3 regimes (calm, unsettled, stormy; chosen by BIC), fitted by
the same deterministic EM in C++ and Python. The result carries `risk.regime` (each regime's volatility, how long it
lasts, today's and the next five days' chances, and the filtered chances for every day), which the story's "Portfolio
weather" card draws as a forecast and a strip of past regimes.

**Track record (Phase 33)**

`qre.web.ledger` keeps `data/ledger/forecasts.csv`: each trading evening (the "Track record" step of
`.github/workflows/update-prices.yml`) it settles the previous forecasts with the new closes, then writes tomorrow's
forecast for each sample portfolio at 95, 97.5 and 99%, only if the stored prices are the latest close. Rows are never
rewritten; each carries a SHA-256 hash of the row before it (`python -m qre.web.ledger verify`). `GET /api/scoreboard`
serves the chain check, the live record with Kupiec, Christoffersen and traffic-light results, and the 20-year replay
(`data/ledger/replay.json`, written by Experiment 38); the header's "Track record" button shows them.

**What drives it (Phase 34)**

Each analysis also passes the engine ten factor returns built from the stored ETF prices (`qre/web/factors.py`:
market SPY, small IWM−SPY, rates IEF, credit HYG−IEF, abroad EFA−SPY, gold GLD, and tech, banks, energy and defensive
sectors against SPY) with `factor_split = sequential`. The result carries `risk.factors`: each factor's beta and share
of the portfolio's variance, the share specific to the holdings, R², and every holding's betas. The story's "Mostly …"
card draws them.

**Falling together (Phase 35)**

For two or more holdings the run config adds `dependence = on`; the result carries `risk.dependence`: for each pair,
the correlation on calm and on turbulent days (days split by the portfolio's volatility over the 21 days before),
Kendall's tau and how often both have one of their worst 5% or 10% days on the same day, plus the weighted averages.
The story's "together" card draws them as a network whose links tighten from calm to rough days.

**How we worked it out, playable (Phase 36)**

Each card's "How we worked it out" panel has a "Play with it" button where it helps: the bad-day card drops the past
days into a histogram and lets a slider move the line (computed by the WebAssembly kernel on the portfolio's own
returns), the "worse" card draws 20,000 resampled futures, and the crisis card replays the worst crisis day by day.
At the "Everything" detail level the panel also shows the formula and the code behind the card. Reduced motion shows
the finished pictures at once.

**What's in it for you (Phase 37)**

Two cards turn the numbers into decisions. "Could you ride out a bad month?" gives a 1-in-20 month (today's EWMA
volatility scaled to 21 trading days, the estimate that held up in Experiment 42) and, from up to 15 years of prices,
how often holds of a month, six months, a year and three years ended below where they started, plus the deepest fall
and how long it took to recover (`analytics.ride_out`). "How much swing is right for you?" moves part of the money into
short or medium-term government bonds (SHY or IEF) and shows the bad day, a bad month, the average year and the deepest
fall for 101 mixes, computed in the page (WebAssembly kernel and `QreEngine.stats`). The story's last card can watch the
portfolio: the welcome screen then re-checks it against the newest prices (filtered historical simulation) and flags a
move larger than the chosen 10, 20 or 30%. Watches stay in the browser.

**Share a card (Phase 38)**

Every story card has "Share this card": a 1200 x 630 picture drawn on a canvas from the card's own numbers (no
screenshot library, so it works under the Content-Security-Policy), the phone's share menu where files can be shared,
a download, and a link (`?story=...`: holdings, caution, card, and the amount only if shown) that reopens the same
story at that card. Amounts are hidden by default: figures become shares of the portfolio. Swiping between cards
follows the finger and ignores touches that start on sliders, buttons and charts.

**What moves an option book's bad days (Phase 40)**

The options tab adds the sensitivities of the book's ES under the recommended method, computed by AAD
(`qre.risk.tail_greeks`, C++ `risk/tail_greeks.hpp`): how much the bad days change if each underlying rises 1%,
each position's share of them (an Euler allocation that adds up to 100%; negative means a hedge), and the change if a
position's implied volatility rises one point.

**The volatility surface (Phase 41)**

`data/surfaces/*.json` holds SVI surfaces fitted to the SPY, QQQ and AAPL option chains (`tools/fit_surfaces.py`,
`qre.models.surface`). The options tab draws their smiles, and a blank implied volatility on one of those underlyings is
read from the surface at the option's strike and expiry, with the level moved to today's (the VIX for SPY, the EWMA
volatility otherwise). The source is shown next to each position.

**Selling in a hurry (Phase 42)**

A story card shows what selling the whole portfolio as fast as the market allows would cost (square-root impact on
each holding's daily dollar volume, `qre.risk.liquidity`), as a share of a bad day, and the amount at which liquidity
would add a tenth to it. `data/liquidity.json` holds the daily dollar volumes; `tools/update_prices.py` rewrites it
each evening from the same download as the prices.

**The story's look**

The risk story has its own look while it is on screen: deep obsidian (#0B0D12) with slate surfaces (#141821),
off-white and grey text, and one amber accent (#F59E0B) for the active chapter and primary actions; Fraunces for
headings, Plus Jakarta Sans for text, JetBrains Mono for chapter numbers and figures' notes. On a wide screen the
story is one scroll of numbered chapters (01, 02, ...) joined by a progress line; the chapter in the middle of the
screen is in focus and the others are slightly dimmed, and the dots, arrow keys and scrolling all move the focus.
Phones keep one card at a time, with the swipe. The utilities come from Tailwind (prefix `tw-`, no preflight), built
by `deploy/tailwind/build.sh` into `static/story.css` with the fonts self-hosted in `static/vendor/fonts` (the page's
Content-Security-Policy allows nothing from other sites); both are committed, and CI rebuilds and compares them.

**The guided flow (Phase 28)**

The page opens on a choice: one of the presets (each with a line saying what it is), your own holdings, or a saved
portfolio. Then two questions: how much is invested, and how cautious to be (Normal: a 1-in-20 bad day; Cautious: 1 in
100; Very cautious: the average of the 1-in-100 days); years of history and the models are under "More options".
Then the results are told one card at a time: your bad day, when it is worse than that, whether markets are calmer or
rougher than usual, whether the estimate has held up, a past crisis replayed, where the risk comes from, and a calmer
mix of the same holdings. Each card has one figure, one picture and a short paragraph, and explains its own terms on
request. Next/Back, the arrow keys or a swipe move between cards; the last one opens the full view below, offers to
retell the story with the calmer mix, or to start again. A link to a tab (`#overview`, `#risk`, …) opens the full view
directly. On the demo the presets' results are computed when the image is built, for $100,000, and scaled to the
visitor's amount, so the first card arrives at once (Experiment 33).

**Accounts and background jobs (Phase 26)**

Signing in is optional. An account saves portfolios by name and runs long work as jobs that keep going after the
page is closed: a backtest of up to ten years with the methods of your choice (Risk detail tab), and, on the public
demo, an analysis with all eight models, which is too slow to answer on the spot. The account menu lists saved
portfolios and every job with its status; a job shows a progress bar while it runs.

| Piece | File | What it does |
| :---- | :---- | :---- |
| Database | `db.py`, `migrations/*.sql` | One SQL dialect for SQLite and Postgres; numbered migrations, applied once, under a lock, checked against their checksums |
| Accounts | `accounts.py` | scrypt password hashes; session tokens stored only as SHA-256 hashes, sent in an HttpOnly, SameSite=Lax cookie (Secure on the demo), 30 days; deleting an account deletes everything saved with it |
| Jobs | `jobs.py` | The job record in the database; a queue (Redis, or in memory locally) that carries job ids; worker threads with leases, heartbeats, retries with backoff and fencing tokens |
| Routes | `backend.py` | `/api/auth/*`, `/api/me`, `/api/portfolios`, `/api/jobs`; request checks; the job handlers |

Where things are kept: `DATABASE_URL` (Postgres) if set, otherwise SQLite in `runs/qre.db` (`/tmp` on the demo);
`REDIS_URL` if set, otherwise an in-memory queue that refills itself from the database when the server starts.
`--no-accounts` turns it all off. Requests that change something must be JSON from the page's own origin, so another
site cannot submit them with a form; sign-in attempts are rate-limited per address and per username. Submitting the
same request twice returns the same job. Experiment 31 kills and freezes workers to test the guarantees
(`python_reference/experiments/job-durability/`).

**Simple and Expert (Phase 24)**

The full view opens in Simple mode: a summary in plain English (what a bad day could cost, what the worst past crisis would
do today, whether the forecasts have held up, which holding carries the most risk), then six tabs: Overview, Risk
detail, Stress tests, Options (Phase 25), Improve and Live. Expert mode, switched in the header and remembered by the browser, adds the
model-by-model tables, the statistical tests, 10-day risk and the volatility and tail statistics. Every technical term
is a button that explains it; the Glossary button lists them all. The ticker box searches company and fund names
(`tickers.py`). On phones the form folds into one line above the results. Experiment 29 measures the difference, and
`deploy/ui_check.mjs` checks it in a browser on every commit.

**The public demo (Phase 23)**

    python -m qre.web --demo                    # or docker compose up --build, from the repo root

This is the version on the project's public page. It differs from the local app:
- Prices come from the stored history (48 tickers). A scheduled GitHub Action appends each trading day's closes in the
  evening and redeploys the demo (`tools/update_prices.py`, `.github/workflows/update-prices.yml`). Visitors never
  trigger a download, and prices do not move during the day.
- The example portfolios show all eight models, computed when the image was built. Your own portfolio runs the four fast models.
- Up to 10 holdings and 5 years of history, and a limit on how many requests one visitor can make.
- Each visitor gets their own live stream for two minutes.

`demo.py` explains each limit, and Experiment 28 measures why they are needed.

**How it works**

| Piece | File | Job |
| :---- | :---- | :---- |
| Server | server.py | standard-library HTTP server; `/api/status`, `/api/examples`, `POST /api/analyze`, `POST /api/stress`, `POST /api/optimize`, `POST /api/stream/start` and `/stop`; local only |
| Data | data.py | yfinance download (adjusted closes and intraday quotes) or stored files, disk cache, alignment, quality checks |
| Stress tests | stress.py | scenario replay, shocks and reverse stress on top of `qre.risk.stress` |
| Optimizer | optimize.py | suggested weights on top of `qre.portfolio.construction` |
| Streaming | streaming.py | starts and stops `qre_stream` and pipes live quotes into it |
| Engine | runner.py | writes a config, runs `qre_run` (or the Python engine), reads the report files back |
| Analytics | analytics.py | volatility measures, GARCH persistence, risk contributions, correlations, drawdowns |
| Public demo | demo.py | the same app with limits for an internet-facing server |
| Front end | static/ | React 18 + htm (in static/vendor, with their licences), no build step; plain SVG charts |

Notes: weights are relative (they are scaled to sum to 1); negative weights are shorts. History is 2 to 15 years; a ticker that
listed recently shortens the common history for every holding (stress tests use each holding's own history back
to 2007 instead). All eight models take roughly 5 to 30 seconds, mostly GARCH-t; the four fast models take about
a second. With the bundled data source, stress tests use the stored 2005-2026 history of about 50 tickers
(`data/market_data/long_history_close.csv`). Live mode needs Yahoo Finance, checks only the regular session
(9:30 to 16:00 New York time, Monday to Friday; exchange holidays are not known to it) and adds today's row only
when every holding has a quote from today.
