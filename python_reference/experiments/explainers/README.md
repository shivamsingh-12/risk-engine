**Experiment 41 (Phase 36): Do the Playable Explainers Show the True Numbers, Run Smoothly, Work for Everyone, and Read Plainly?**

**Objective**  
Every story card has a "How we worked it out" panel. Phase 36 makes three of them playable, and adds two more layers for each card at the "Everything" detail level: the formula and the code.
- **Your bad day:** the portfolio's past days drop into a histogram one by one. A slider then moves the bad-day line from 1 day in 10 to 1 in 200, and the sentence says how many past days crossed it and what that loss is. The line is computed by the same C++ kernel as the sliders (Phase 31), compiled to WebAssembly, on the portfolio's own daily returns.
- **When it's worse than that:** 20,000 possible next months are built by drawing past days at random. 80 of them are drawn as lines, with the worst 1 in 20 (or 1 in 100) in red, and a slider sets how far ahead to look.
- **If a past crisis happened again:** the worst crisis is replayed day by day on today's holdings, with a slider to scrub through it and a "Play it from the start" button.

There is no user study here. The questions are the ones that can be measured:
1. Are the explainers' numbers the true numbers?
2. Do they run smoothly?
3. Do they work by keyboard, in dark mode, and with reduced motion?
4. Are the plain-words layers actually plain?

**Methodology**  
- *Fidelity.*
  - (a) The histogram line at 20 levels from 90% to 99.5%, against a quantile written independently in the test script (full sort, numpy's linear interpolation) on the same daily returns.
  - (b) The futures explainer's figure, with 2,000 paths (the first version) and 20,000 (now), against 200,000 paths, for 1, 5, 20 and 60 days ahead at 95% and 99%. The spread over 20 seeds is reported too.
  - (c) The crisis replay's last value and deepest fall, against the engine's stress result for all 10 available crises.
- *Smoothness.* In Chromium: the time between frames while the days drop in, the time from moving a slider to the next frame, and the time to open the futures explainer.
- *Everyone.* axe-core 4.14.1 on each open explainer, in light and dark themes with reduced motion on. Each slider was moved with the keyboard alone (arrow keys, Home), and the test recorded whether the finished picture appeared at once with no animation.
- *Plain words.* The Flesch-Kincaid grade of every card's plain-words layer (11 cards in the example story), before and after rewriting the three hardest.

**Results**

Fidelity (results/fidelity_histogram.csv, fidelity_fan.csv, fidelity_crisis.csv):

| Check | Largest difference |
| :---- | :---- |
| Histogram line against an independent quantile (20 levels) | 1.4e-17 |
| Crisis replay against the engine's stress result (10 crises: last value and deepest fall) | 0 (identical) |

| Days ahead | Level | Error, 2,000 paths | Error, 20,000 paths | Seed spread, 20,000 |
| :---- | :---- | :---- | :---- | :---- |
| 1 | 95% | 0.7% | 1.9% | 1.2% |
| 1 | 99% | 8.5% | 8.5% | 3.3% |
| 5 | 95% | 3.7% | 0.7% | 1.1% |
| 5 | 99% | **13.4%** | **0.2%** | 2.2% |
| 20 | 95% | 2.8% | 1.5% | 1.3% |
| 20 | 99% | 0.2% | 0.3% | 1.2% |
| 60 | 95% | 0.8% | 0.6% | 2.2% |
| 60 | 99% | 5.9% | 2.8% | 1.4% |

Smoothness (results/smoothness.csv):
- **Days dropping in:** 83 frames at a median of 16.7 ms (95th percentile 16.7 ms, slowest 16.8 ms), so every frame was on time at 60 Hz.
- **Sliders:** moving one updated the sentence on the next frame (16.6 ms).
- **Futures explainer:** opens in 35 ms with 20,000 paths.

Everyone (results/everyone.csv): 0 accessibility problems in all 6 combinations (3 explainers × light and dark). Every slider worked from the keyboard. With reduced motion, every explainer showed its finished picture at once.

Plain words (results/plain_words.csv, plain_words_before.csv):

| | Mean grade (11 cards) | Cards above grade 10 |
| :---- | :---- | :---- |
| First version | 7.9 | 3 (weather 10.7, drivers 12.5, calmer mix 12.6) |
| After rewriting those three | **5.5** | 0 (highest: Your bad day, 7.9) |

**Discussion**  
*The pictures show the real numbers.* The histogram's line comes from the WebAssembly kernel, and it matches a quantile written independently to 1e-17. The crisis replay draws the engine's own value path, so its end and its deepest fall are exactly the engine's.

The explainer's line is not the card's headline figure, and it says so ("on this past alone"). The card averages eight methods; the explainer shows the plainest one, the past days themselves, so a visitor can see where a bad day comes from. For the example portfolio at 1 in 100, that is $1,829 against the card's $2,438. The "How we worked it out" text explains the difference.

*2,000 futures were not enough.* The first version resampled 2,000 paths. For a 1-in-100 week, that missed the converged figure by 13%, because there are only 20 paths in that tail. With 20,000 paths the error is within the spread between seeds (0.2% here, 2.2% typical), and the explainer still opens in 35 ms.

The one exception is the next single day at 1 in 100, which stays 8.5% off at any number of paths. With one day ahead there are only 751 distinct outcomes (the past days themselves). The 1% point sits in a gap between two of them, and different draws land on different sides of it. More paths cannot fix a gap in the data, so the "worse" card's figure for one day comes from the past days directly, not from the futures.

*Smooth and inclusive by construction.* The animation adds about 9 days per frame and never misses a frame. Each slider is a native range input with spoken values ("1 day in 20", "day 120"), so it works with arrow keys and screen readers. With reduced motion (the system setting or the app's own), there is nothing to wait for.

*Plain words needed a second pass.* Three plain-words layers read above grade 10. The cause was long sentences listing ten yardsticks or explaining an optimiser in one breath. Rewritten as short sentences with the same facts, they dropped to grades 2.5 to 4.1, and the mean fell from 7.9 to 5.5. The formula and code layers stay technical on purpose: they are for the visitor who taps "The formula".

**Limitations**  
- No visitors were tested. Whether playing with an explainer improves understanding needs a study with people. This experiment only shows that the explainers are correct, smooth, accessible and plainly written.
- Flesch-Kincaid counts sentence length and syllables, not whether an idea is clear. Its syllable counter is a heuristic.
- The futures resample single days independently, so they ignore that rough days cluster (Phase 32's regimes). They illustrate how bad days compound, not a forecast.
- Frame timing was measured on a desktop Chromium. Phones were not measured.

**Conclusion**  
Yes, on everything measurable:
- **True numbers:** the histogram line matches an independent quantile to 1e-17, and the crisis replay is exactly the engine's stress path.
- **Smooth:** every animation frame arrives on time at 60 Hz, and sliders answer on the next frame.
- **For everyone:** no accessibility problems in light or dark, every slider works by keyboard, and reduced motion shows the finished picture at once.
- **Plain:** after a rewrite, the plain-words layers average grade 5.5.

Two fixes came from the measurements: ten times more futures (the 1-in-100 week was 13% off with 2,000), and shorter sentences in three cards.

**File Paths**  
- `python_reference/qre/web/static/app.js`: `HowPanel` (plain words, formula, code), `HistogramPlay`, `FanPlay`, `CrisisPlay`, `FORMULA`, `CODE`
- `python_reference/qre/web/static/style.css`: the explainers' styles
- `cpp/include/qre/kernel/scenario.hpp`, `python_reference/qre/web/static/engine.js`: the kernel the histogram line runs on (Phase 31)
- `deploy/ui_check.mjs`: browser check that the explainer drops the days in and moves the line
- `python_reference/experiments/explainers/explainer_experiment.mjs`, results/: fidelity_histogram.csv, fidelity_fan.csv, fidelity_crisis.csv, smoothness.csv, everyone.csv, plain_words.csv, plain_words_before.csv
