**Experiment 39 (Phase 34): How Much of a Portfolio's Risk Do Simple Factors Explain, and Do the Drivers Say the Right Thing?**

**Objective**  
Phase 34 adds a factor breakdown to both engines (`cpp/include/qre/risk/factors.hpp`, `qre/risk/factors.py`). The portfolio's daily returns are regressed on a set of factor returns, and its variance is split exactly into one share per factor plus what is specific to the holdings. A new story card ("Mostly the stock market") turns that into plain words. The app's factors are ten ETF-based yardsticks built nightly from the stored prices: the stock market, small companies, interest rates, company credit, markets abroad, gold, and tech, bank, oil and defensive stocks against the market. The questions:
1. How much of a portfolio's daily risk do these factors explain, in sample and out of sample, compared with the market alone (CAPM) and with the academic Fama-French five factors plus momentum?
2. How stable is the split from year to year?
3. Do the drivers read correctly for portfolios whose make-up we know?
4. Do the C++ and Python engines agree?

**Methodology**  
- *Models.* Three factor sets, each fitted by ordinary least squares on 756 days (three years, the app's window):
  - **CAPM:** SPY alone.
  - **FF5+MOM:** Kenneth French's market, size, value, profitability, investment and momentum (daily, to 30 Sep 2026; published months late, so unusable live).
  - **The app's ten factors.**
- *Explained.* Windows ending at each year end from 2008 to 2025 (up to 15 per series), on days common to all three data sets (12 Apr 2007 to 30 Sep 2026). The series are the five sample portfolios and the single stocks in the stored history (25 with enough history; PARA counts for only one window).
  - In-sample R² for each window.
  - Out-of-sample R²: the window's betas applied to the next 252 days' factor returns, scored as 1 − SSE/SST.
- *Stability.* The mean absolute change in each share (factors and specific) between consecutive windows, for the sample portfolios.
- *Two ways to split the variance.* With the app's factors, both are compared:
  - **Euler:** the factors as they are; each share is β_k(Σ_f β)_k.
  - **Sequential:** each factor is first replaced by what is left of it after the factors before it (market first), so shares are β_k² var(g_k).
  
  The fit, R² and residuals are identical either way; only the split differs.
- *Face validity.* The latest window (to 21 Dec 2026) for each sample portfolio: its top three drivers under each split, and how many negative shares appear.
- *C++ against Python.* The CI configuration, now with `factors = configs/ci_factors.csv` and `factor_split = sequential`, run by both engines.

**Results**

How much is explained (results/explained_summary.csv; per series in explained.csv):

| Series | Model | Mean R² in sample | Mean R² out of sample | Median out of sample |
| :---- | :---- | :---- | :---- | :---- |
| 25 single stocks | CAPM | 0.369 | 0.301 | 0.319 |
| 25 single stocks | FF5+MOM | 0.467 | 0.362 | 0.355 |
| 25 single stocks | **app** | **0.514** | **0.435** | **0.440** |
| 5 sample portfolios | CAPM | 0.703 | 0.659 | 0.721 |
| 5 sample portfolios | FF5+MOM | 0.781 | 0.722 | 0.768 |
| 5 sample portfolios | **app** | **0.933** | **0.914** | **0.897** |

Stability, mean absolute change in a share from one year's window to the next (results/stability.csv): CAPM 0.040, FF5+MOM 0.020, app with the Euler split 0.015, **app with the sequential split 0.010**.

Face validity, latest window (results/latest_drivers.csv):

| Portfolio | Split | Top three drivers | Negative shares | Specific | Market beta |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Six large stocks | Euler | market +78%, defensive **−7%**, energy +2% | 3 | 27% | 0.97 |
| | sequential | market +46%, tech +11%, energy +7% | 0 | 27% | 0.58 |
| Big tech | Euler | market +51%, **defensive +33%, tech −21%** | 1 | 11% | 0.92 |
| | sequential | market +75%, small +5%, defensive +4% | 0 | 11% | 1.34 |
| 60/40 stocks and bonds | Euler | market +94%, rates +6% | 0 | 0% | 0.60 |
| | sequential | market +94%, rates +5% | 0 | 0% | 0.60 |
| Multi-asset | Euler | market +77%, gold +13%, rates +9% | 1 | 1% | 0.54 |
| | sequential | market +76%, rates +10%, abroad +7% | 0 | 1% | 0.53 |
| Long stocks, short financials | Euler | market +60%, rates +22%, banks +17% | 3 | 4% | 0.55 |
| | sequential | market +67%, rates +23%, banks +5% | 0 | 4% | 0.61 |

C++ against Python (results/cpp_vs_python.csv): largest relative difference 9.7e-15 in factors.csv and 1.5e-14 in factor_betas.csv.

**Discussion**  
*Ten ETFs explain more than the academic factors, and keep explaining out of sample.* On single stocks, the app's factors explained 44% of next year's daily moves (median), against 36% for Fama-French plus momentum and 32% for the market alone. The sector tilts (tech, banks, oil, defensive) capture what moves big companies day to day, which value and profitability spreads do only loosely.

For the sample portfolios the R² is higher still (0.90 out of sample), but that flatters the app's set. Four of the five samples hold ETFs (SPY, TLT, GLD, XLF) that are themselves the factors' building blocks. The single stocks are the fair comparison.

*The first version said the wrong thing for big tech.* With the factors as they are (Euler split), Big tech's risk came out as 33% "defensive stocks" and −21% "tech stocks". The arithmetic was exact but the story was absurd. The cause is that the sector factors are all "sector minus the market", and the market is now dominated by tech. So tech-minus-market and defensive-minus-market move against each other (correlation −0.79 over the last three years), and the split shuffles risk between them.

Splitting sequentially fixes the reading:
- **Market first.** The market takes everything it can explain, and each later factor counts only what it adds.
- **Big tech now reads as 75% "the stock market".** That is accurate: these companies are the market. Its market beta of 1.34 is now the familiar one-factor beta, which the card uses for "when the market moves 10%, this moves about 13%".
- **No negative shares anywhere.** The Euler split had 8 across the five samples.
- **Steadier from year to year:** 0.010 against 0.015 mean change in a share.

The fit and every prediction are unchanged, as the identical out-of-sample R² rows show.

*The rest reads as expected.*
- **60/40:** market plus rates.
- **Multi-asset:** market, rates and abroad.
- **Long stocks, short financials:** a large rates share (from TLT) and a banks share, which comes from the short position. A short exposure adds risk too.
- **Six large stocks:** 27% specific risk, the most of any sample. Six single companies carry plenty of company news.

**Limitations**  
- The sequential split depends on the order of the factors. The app's order (market, small, rates, credit, abroad, gold, tech, banks, energy, defensive) is a choice: a factor late in the list can only claim what the earlier ones left.
- Stability numbers average over different numbers of shares (2 for CAPM, 11 for the app), so they compare models only roughly.
- The ETF factors are long-short spreads between ETFs, not the characteristic-sorted portfolios of the academic models. They describe what moved, not why stocks earn returns.
- Shares describe the analysis window (three years). A portfolio's drivers in a crisis can differ from its drivers on average.
- Fama-French data end on 30 Sep 2026. The comparison windows stop there, while the app's own factors run to the last stored close.

**Conclusion**  
Ten ETF factors built from the stored prices explain the most:
- 44% of single stocks' daily moves out of sample, against 36% for Fama-French plus momentum and 32% for the market alone.
- About 90% for the sample portfolios.

Splitting the variance sequentially, market first, turned an exact but misleading breakdown into one that reads correctly ("Big tech: 75% the stock market"). It also has no negative shares and is steadier from year to year. Both engines produce the same breakdown to 1e-14.

**File Paths**  
- `cpp/include/qre/risk/factors.hpp`, `python_reference/qre/risk/factors.py`: the factor model (OLS by QR, Euler and sequential splits, per-holding betas)
- `cpp/include/qre/engine/{config,engine,report}.hpp`, `python_reference/qre/engine/{config,engine,report,compare}.py`: `factors = <csv>`, `factor_split = euler | sequential`, factors.csv and factor_betas.csv (compared in CI)
- `python_reference/qre/web/factors.py`: the app's ten ETF factors; `python_reference/qre/web/runner.py` (`read_factors`), `server.py` (`_factors`)
- `python_reference/qre/web/static/app.js`: `FactorBars` and the "drivers" story card
- `configs/ci_factors.csv`, `configs/ci_smoke.conf`: CI's C++-against-Python run with factors
- `cpp/tests/test_factors.cpp`, `python_reference/tests/test_factors.py`: the tests
- `python_reference/experiments/factors/factor_experiment.py`, results/: explained.csv, explained_summary.csv, stability.csv, latest_drivers.csv, cpp_vs_python.csv
