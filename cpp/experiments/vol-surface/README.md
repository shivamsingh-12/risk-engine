**Experiment 46 (Phase 41): How Well Does an SVI Surface Fit Real Option Chains, and Does It Matter for Risk?**

**Objective**  
Until now the options tab priced a blank implied volatility at the VIX (for SPY) or at the holding's own EWMA volatility. That is one number for every strike and expiry, whatever the market said.

Phase 41 fits an implied-volatility surface to the stored option chains of SPY, QQQ and AAPL:
- `qre/models/surface.py` and `cpp/include/qre/models/svi.hpp`;
- `tools/fit_surfaces.py` writes the fitted surfaces to `data/surfaces/`.

Per expiry, the fit proceeds in four steps:
- the forward comes from put-call parity, with the discount factor from that day's Treasury curve;
- the out-of-the-money mid quotes are turned into Black implied volatilities;
- a raw SVI curve is fitted the quasi-explicit way;
- penalties hold off butterfly arbitrage (a negative implied density) and calendar arbitrage (total variance falling with maturity).

The options tab now reads blank vols from the surface, keeps its smile and moves its level to today's.

The questions:
1. How closely does SVI follow the quotes, against one vol per expiry and against Heston?
2. Between and beyond the quoted strikes, does it beat the obvious interpolation?
3. Does it stay free of arbitrage?
4. Does the C++ fit agree, and how fast is it?
5. Does any of it change an option's price or risk?

**Methodology**  
- *Data.* The chains of 13 Nov 2026 from Yahoo Finance, by `tools/fetch_data.py`; they are not in git. After filters, 7,958 quotes across 68 expiries from 7 days to 26 months:
  - bid above 0;
  - spread under 50% of the mid;
  - at least 7 days to expiry;
  - log-moneyness within ±1.
- *Part A, fit.* Per expiry, three models:
  - SVI;
  - a flat vol (the spread-weighted mean);
  - Heston, with 5 parameters for the whole surface, calibrated in C++ (`calibrate_heston` with per-expiry forwards) to 72 quotes, 12 strikes on each of 6 expiries.
  
  Errors are in vol points against the mid, plus the share of quotes whose model vol falls inside the bid-ask spread.
- *Part B, held out.* (i) SVI fitted to every other strike and tested on the strikes in between, against linear interpolation of the neighbours' vols. (ii) Wings: SVI fitted to the middle 70% of strikes by moneyness and tested on the outer 15% on each side, against holding the outermost quoted vol flat.
- *Part C, arbitrage.* The surfaces fitted with and without the penalties, checked on each expiry's quoted range.
- *Part D, risk.* Sell 100 SPY puts, 30 days, strike 5% below the price, on 13 Nov 2026. Price at the surface's vol and at the VIX. Then the 99% one-day ES by full revaluation under the last 250 days' moves (scaled to that day's volatility) and VIX changes.
- *Part E, C++.* The C++ SVI fit on the Python fit's exact inputs: largest difference in fitted vol, and time.

**Results**

Part A, fit (results/fit.csv, summary.csv, heston.csv), median over expiries:

| | SPY | QQQ | AAPL |
| :---- | ----: | ----: | ----: |
| Expiries / quotes | 25 / 4,121 | 22 / 3,070 | 21 / 767 |
| Median half bid-ask spread, vol points | 0.05 | 0.41 | 0.33 |
| **SVI error, vol points** | **0.41** | **0.21** | **0.20** |
| SVI inside the bid-ask spread | 23% | 95% | 96% |
| Flat vol per expiry, error | 10.5 | 9.3 | 6.0 |
| Heston (5 numbers), error on its 72 quotes | 2.2 | 2.3 | 4.3 |
| SVI on the same 72 quotes | 0.75 | 0.49 | 0.32 |

- SVI follows the quotes to a fifth or two fifths of a vol point. For QQQ and AAPL that is inside the bid-ask spread for 95% of quotes.
- SPY's spreads are a few cents, a twentieth of a vol point, which no five-number curve matches exactly. Its 0.41 points is 23% inside the spread.
- One flat vol per expiry misses by 6 to 10 points: the smile is the main shape here.
- Heston, one model for every expiry, missed by 2 to 4 points. It failed the Feller condition on all three underlyings and needed a vol of vol of 1.8 to 6.4 (kappa 8 to 24) to bend the short expiries' steep skews. That is the textbook way Heston breaks, and why the surface is SVI.
- Calibration took 54 s to 5 minutes in C++, against 0.1–0.4 s for SVI.

Part B, held-out strikes (results/held_out.csv, wings.csv), median error, vol points:

| | SPY | QQQ | AAPL |
| :---- | ----: | ----: | ----: |
| Between quoted strikes: SVI | 0.31 | 0.19 | 0.19 |
| Between quoted strikes: linear interpolation | **0.05** | **0.07** | **0.15** |
| Beyond them (wings): SVI | **1.39** | **0.80** | **0.60** |
| Beyond them: outermost vol held flat | 6.48 | 4.23 | 2.27 |

- Between densely quoted strikes, joining the neighbours with straight lines was more accurate than SVI. It passes through the quotes, and SVI smooths them.
- Beyond the last quoted strike, SVI was 3.8 to 4.7 times more accurate.
- The surface also gives a vol between expiries and for strikes nobody quoted that day, in five numbers per expiry, with arbitrage checked. Those are the cases the options tab needs, because visitors type any strike and expiry.

Part C, arbitrage left (results/arbitrage.csv), points of each expiry's 41-point grid:

| | SPY | QQQ | AAPL |
| :---- | ----: | ----: | ----: |
| Butterfly, with penalties / without | 0 / 3 | 0 / 0 | 0 / 0 |
| Calendar, with penalties / without | 39 / 42 | 5 / 9 | 2 / 13 |
| Worst calendar gap, vol points, with / without | 5.2 / 8.6 | 4.6 / 7.4 | 0.06 / 0.58 |

- The penalties removed the butterfly arbitrage and most of AAPL's calendar arbitrage.
- Some calendar crossings survive at SPY's and QQQ's quoted edges. There, a weekly and the monthly expiry a few days later disagree beyond what the quotes allow. A penalty only discourages a crossing; removing it outright would need the fits to be solved jointly. The surface is interpolated between such pairs, never used to trade them.

Part D, does it matter? (results/risk.csv), SPY on 13 Nov 2026:

| | Implied vol | Premium for 100 puts | 99% ES, one day |
| :---- | ----: | ----: | ----: |
| At the VIX | 19.3% | $389 | $2,065 |
| **At the surface (5% below the price, 30 days)** | **20.4%** | **$448** | **$2,128** |
| (The surface at the money, 30 days) | 15.0% | | |

- The VIX is a 30-day average over all strikes, skew included. Using it for every strike overpriced at-the-money options by 4.3 vol points and underpriced this put by 1.1.
- The premium differs by 15% and the ES by 3%. Experiment 45's hedging study ignored the skew (it priced puts at the VIX), so its option values were too low in the same way.

Part E, C++ against Python (results/cpp_vs_python.csv):
- The median difference in fitted vol was 1e-6 points, and the largest 0.008 for SPY and QQQ.
- One AAPL expiry landed in a different local minimum, 0.8 points apart. The two Nelder-Mead implementations take different paths.
- C++ fitted a whole surface in 0.14–0.37 s against 13–22 s in Python, 36 to 153 times faster.

**In the product**
- The options tab draws "The market's implied volatility, by strike" for SPY, QQQ and AAPL (30, 91 and 365 days).
- Blank implied vols for those three now come from the surface. The smile is kept, and the level is moved to today's by the VIX for SPY, or by the EWMA volatility otherwise. The source is shown next to each position.
- The surfaces load from `data/surfaces/*.json`, so the hosted demo has them. Refit with `python3 tools/fit_surfaces.py` after `tools/fetch_data.py`.
- The performance gate has a new `svi_surface` case.

**Limits**
- One day's chains. Keeping the smile and moving only its level is an assumption ("sticky moneyness"). It was not tested here, because that needs chains from many days. Nor can this experiment say whether the surface would have priced the next day's quotes better than the VIX.
- Yahoo's quotes are snapshots with some stale strikes, especially far out of the money and on long expiries.
- Mid quotes, no dividends model beyond what the forward implies, European pricing for American-style AAPL options. The early-exercise premium is small for out-of-the-money options with no dividend near.

Run: `python3 tools/fit_surfaces.py`, then `cmake --build build --target surface_fit` and `python3 cpp/experiments/vol-surface/surface_experiment.py build` (about 10 minutes, mostly the Heston calibrations).
