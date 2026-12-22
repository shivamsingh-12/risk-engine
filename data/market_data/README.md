**Market data**

| File | Contents | Source |
| :---- | :---- | :---- |
| adjusted_close.csv | daily adjusted closes for AAPL, JPM, XOM, JNJ, PG, CAT, 2021 to 2023 (753 days) | Yahoo Finance, by `tools/pull_bundled_data.py` |
| long_history_close.csv | daily adjusted closes for 50 stocks, ETFs and indices from January 2005, updated each trading evening (blank before a ticker listed) | Yahoo Finance, by `tools/fetch_data.py`; new days appended by `tools/update_prices.py` |

`adjusted_close.csv` is the bundled data that every experiment up to Phase 18, the default config and CI use. `long_history_close.csv` is used by Experiment 25 and the app's stress tests. Both are committed so that results reproduce without a network connection.

`tools/update_prices.py` runs each trading evening (`.github/workflows/update-prices.yml`). It appends new days instead of downloading everything again, so old rows never change; `qre/data/update.py` explains how, and which downloads it refuses. PARA's prices from late October 2026 are wrong (the symbol now returns another security's prices), so the update skips PARA and the public demo does not offer it; its earlier history is unchanged. The 25 days appended on 22 December 2026 still include PARA's wrong prices.

The experiment write-ups up to Experiment 28 used the file as it ended on 13 November 2026. Since the file now grows each trading day, reruns include more data; to reproduce them exactly, check out that version: `git show 7429864:data/market_data/long_history_close.csv`.

`tools/fetch_data.py` downloads the larger data sets used from Phase 20 on (long price histories, volumes, option chains, factors, yields, balance sheets) into `data/`, and records what it fetched in `data/FETCHED.md`.
