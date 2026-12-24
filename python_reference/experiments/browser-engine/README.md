**Experiment 36 (Phase 31): Can the C++ Engine Run in the Browser, Give the Same Numbers, and Keep Up With a Finger?**

**Objective**  
Phase 31 adds a "Try a different mix" card. You drag a slider to move money between holdings, and the bad day, and each holding's share of the losses on bad days, are worked out again as you drag. The work is done by a new piece of C++: the scenario kernel (`cpp/include/qre/kernel/scenario.hpp`). It is freestanding (no standard library, no allocation, no exceptions), so the same header compiles natively and to WebAssembly with plain clang. The result is a 4 KB module that imports nothing. The page gets the portfolio's daily returns once (`/api/scenarios`); after that nothing goes back to the server. The questions:
1. Do the native build, the WebAssembly build, the JavaScript copy and the Python reference give the same numbers on real portfolios?
2. How long does one recomputation take, by engine and size, and how does that compare with what changing the mix took before (a new analysis on the server)?
3. In the page, does the number keep up with a slider?

**Methodology**  
- *Agreement.* 300 random portfolios from the stored price history: 2 to 25 holdings, Dirichlet-random weights, 2, 3, 5, 10 or 15 years, confidence 95, 97.5 or 99%, horizon 1 or 10 days. They use exactly the returns the page receives (float32 from `/api/scenarios`). 307 random baskets were refused by the app's data checks, mostly a suspected unadjusted split in one ticker, and were redrawn. Reported: the largest difference from the Python reference (`qre/risk/scenario.py`, built on the engine's existing `var_es` and `component` functions) in VaR, ES, the ES split and volatility; whether the tail-day counts match; and whether VaR and ES are bit-for-bit equal to the native build.
- *Speed.* Median time of one recomputation for 250, 750, 2,500 and 3,750 days × 2, 10 and 25 holdings:
  - native C++ (g++ -O3 -march=native -ffp-contract=off), median of 200;
  - WebAssembly and JavaScript in Node 22, median of 200;
  - both in Chromium. The page's clock is coarsened to 0.1 ms, so these are the median of 11 batches of 200 calls.
  
  For comparison: re-running the analysis on the server for a new mix with the four fast models, which is what changing the mix meant until now (4 random 6-holding portfolios, 3 years, local server).
- *In the page.* The demo in Chromium. Open the example's "Try a different mix" card, then set the first slider to 100 positions one after another. Each step is timed from the input event to the next frame, and counted if the number on screen changed. Also measured: the module's size, its fetch-and-compile time, and requests sent while dragging (in `deploy/ui_check.mjs`).

**Results**

Agreement on 300 real portfolios (results/agreement.csv):

| Engine | Largest difference from Python: VaR | ES | each holding's ES share | volatility (relative) | Tail-day counts that differ | VaR and ES equal to native, bit for bit |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| native C++ | 2.8e-17 | 9.7e-17 | 0 | 2.3e-15 | 0 | 300/300 |
| WebAssembly | 2.8e-17 | 9.7e-17 | 0 | 2.3e-15 | 0 | 300/300 |
| JavaScript | 2.8e-17 | 9.7e-17 | 0 | 2.3e-15 | 0 | 300/300 |

Time for one recomputation, microseconds (results/speed.csv):

| Days × holdings | Native C++ | WebAssembly (Node) | JavaScript (Node) | WebAssembly (Chromium) | JavaScript (Chromium) | Recomputations per 60 Hz frame |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 250 × 2 | 1.8 | 3.6 | 2.6 | 3.5 | 3.5 | 4,571 |
| 750 × 10 (the demo's 3 years) | 7.4 | 6.1 | 14.6 | 8.0 | 14.0 | 2,000 |
| 750 × 25 | 12.8 | 13.2 | 29.1 | 13.0 | 27.5 | 1,230 |
| 2,500 × 10 | 24.5 | 25.1 | 49.1 | 26.0 | 46.0 | 615 |
| 2,500 × 25 | 41.3 | 41.3 | 102.0 | 43.0 | 88.0 | 372 |
| 3,750 × 25 (15 years, the most the app takes) | 65.8 | 62.0 | 158.1 | 88.5 | 128.0 | 180 |

Re-running the analysis on the server for a new mix (four fast models, local server): median 0.26 s (0.21 to 0.27, results/server_reanalysis.csv). That is about 30,000 times the 8 µs the page now needs for the same 3 years.

In the page (results/drag.csv):

| Measure | Result |
| :---- | :---- |
| Module size | 4,117 bytes |
| Fetch and compile | 8.2 ms |
| Card ready after "Show me an example" | 0.35 s (story, then the returns) |
| Slider steps whose number changed | 99 of 100 (one position rounded to the same dollar) |
| Input to the next frame | median 16.6 ms, 95th percentile 18.3 ms, worst 19.4 ms |
| Requests to the server while dragging | 0 |

**Discussion**  
*Same lines of C++, same numbers.* VaR and ES were bit-for-bit identical across native C++, WebAssembly and JavaScript in all 300 portfolios. The tiny differences from Python (below 10⁻¹⁶) come from numpy adding each day's row in another order. Bit-for-bit agreement needed two decisions:
- **ES is summed in the original order of the days**, as the engine does, not in sorted order.
- **The native build turns off fused multiply-adds** (-ffp-contract=off). With them on, 11 of 300 portfolios differed in the last bit, because WebAssembly has no fused multiply-add and computes w·r with two roundings.

The kernel finds VaR with a quickselect instead of a sort. It still matches the engine's interpolated quantile exactly: the next order statistic is the smallest value above the selected position. The tests (`cpp/tests/test_scenario_kernel.cpp`) check this on ties, sizes 1 to 300, and every position.

*WebAssembly is as fast as native here.* For the largest case, native C++ and WebAssembly in Node take the same time (62 to 66 µs), and both are about 2.5× faster than JavaScript. The difference is in the inner loops, where WebAssembly keeps doubles unboxed and uses 128-bit SIMD. In Chromium, even 15 years of 25 holdings is 180 recomputations per frame. The slider is limited by the screen refresh, not by the arithmetic: every step showed its new number on the very next frame.

*What changed for a visitor.* Before, seeing a new mix meant changing numbers in a form and waiting for an analysis, about 0.26 s locally and more on the 0.1-CPU demo plus the network. Now it follows the finger. The server sends the returns once, about 35 KB for 3 years of 6 holdings, and computes nothing more.

**Limitations**  
- The sliders use historical simulation only, one of the eight methods. Their number differs from the story's combined estimate, and the card says so ("Retell the story with this mix" runs the full analysis).
- Long-only portfolios only: the sliders split 100% of the money between the holdings. With a short position the card says so and shows nothing to drag.
- Returns are sent as float32. All engines here use the same float32-rounded returns, but those differ from the server's float64 analysis by about 10⁻⁸ in each return.
- Timings are on a 2-core cloud machine without a GPU. A phone will be slower, but the headroom (180 to 4,500 recomputations per frame) is large.
- The JavaScript fallback is used only where WebAssembly is unavailable. The page checks which engine loaded, and the browser check fails if it isn't WebAssembly.

**Conclusion**  
Yes. The scenario kernel runs in the browser as a 4 KB WebAssembly module with no imports. It gives the same VaR and ES as the native build, bit for bit, on 300 real portfolios. It recomputes 3 years of a portfolio in about 8 µs, as fast as native code and 2 to 2.5 times faster than JavaScript. Dragging a slider updates the bad day on the next frame with no requests to the server, where a new mix used to take a quarter-second analysis.

**File Paths**  
- `cpp/include/qre/kernel/scenario.hpp`: the freestanding scenario kernel
- `cpp/wasm/qre_wasm.cpp`, `cpp/wasm/build.sh`: the WebAssembly module and its build (clang, wasm-ld)
- `python_reference/qre/web/static/engine/qre.wasm`: the built module (4 KB)
- `python_reference/qre/web/static/engine.js`: loader, JavaScript copy, returns decoding
- `python_reference/qre/web/static/app.js`: `WhatIf`, the "Try a different mix" card
- `python_reference/qre/web/server.py`: `/api/scenarios`
- `python_reference/qre/risk/scenario.py`: the Python reference
- `cpp/tests/test_scenario_kernel.cpp`, `python_reference/tests/test_scenario.py`, `python_reference/tests/js/scenario_run.cjs`: the tests
- `python_reference/experiments/browser-engine/`: browser_engine_experiment.py, bench_native.cpp, run_engines.cjs, browser_part.mjs, results/ (agreement.csv, speed.csv, server_reanalysis.csv, drag.csv)
