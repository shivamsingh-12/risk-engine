**Experiment 44 (Phase 39): Can a CI Gate Catch Slowdowns on a Shared Machine Without Crying Wolf?**

**Objective**  
Phase 39 adds a performance and accuracy gate to CI:
- `cpp/apps/qre_perf.cpp` holds eight fixed workloads, each with inputs from a fixed seed:
  - the browser's scenario kernel;
  - a GARCH-t fit;
  - the hidden Markov model;
  - the factor model;
  - the dependence report;
  - Ledoit-Wolf shrinkage with minimum-variance weights;
  - Heston pricing;
  - the full production run of `configs/ci_smoke.conf` on one thread.
- `tools/perf_gate.py` runs each one under valgrind's callgrind and counts the instructions inside `qre_perf_measured()`, so input generation and process start are not counted.
- The new `perf-gate` CI job builds the same harness against the base branch and fails a case that needs more than 5% more instructions.
- Each case's results must also match `configs/perf_golden.json`, so an unintended change in numbers fails too.
- The page's own files must stay within gzipped size budgets.

The questions:
1. Is the measurement stable enough on a shared machine to gate on at 5%?
2. Does the gate catch real slowdowns and changed results, without failing on changes that do nothing?

**Methodology**  
- *Stability.* Each case 5 times under callgrind (3 for the 16.8-billion-instruction engine run) and 5 times natively (best of 3 each), on this project's 2-core cloud workspace, with the same compiler as CI (g++ 13.3, Ubuntu 24.04, Release). The spread is max/min − 1.
- *Detection.* Five copies of `cpp/` with planted changes, each built like CI and compared case by case with the clean build, using the gate's own functions:
  - P0: a comment added to the kernel;
  - P1: the kernel computes the portfolio's losses twice;
  - P2: the GARCH-t likelihood takes each day's log twice (same value);
  - P3: Kendall's tau back to the O(n²) pair count;
  - P4: the regime model's EM stops at a looser tolerance (1e-5 instead of 1e-8).

**Results**

Stability (results/stability.csv):

| Case | Instructions | Spread, instructions | Wall time, median | Spread, wall time |
| :---- | ----: | ----: | ----: | ----: |
| kernel_scenario | 71.0 M | **0** | 11.0 ms | 56% |
| garch_fit | 187.5 M | **0** | 30.8 ms | 59% |
| hmm_fit | 539.6 M | **0** | 66.6 ms | 17% |
| factor_fit | 139.1 M | **0** | 17.1 ms | 2.6% |
| dependence | 96.5 M | **0** | 29.5 ms | 2.8% |
| ledoit_wolf | 60.7 M | **0** | 9.3 ms | 5.4% |
| heston_price | 733.1 M | **0** | 114.1 ms | 4.1% |
| engine_ci | 16,836.6 M | **0** | 2,144.6 ms | 3.2% |

Instruction counts repeated to the last instruction. On the same machine, wall times spread by up to 59%, and by more than 5% for four of the eight cases. A wall-time gate at 5% would have failed changes that did nothing.

Detection (results/detection.csv), change in instructions against the clean build:

| Plant | Case it targets | Change | Results | Gate |
| :---- | :---- | ----: | :---- | :---- |
| P0 comment only | none | **0.000% on all 8** | same | pass |
| P1 kernel losses twice | kernel_scenario | +82.2% | same | **fails** |
| P2 GARCH-t log twice | garch_fit | +40.7% | same | **fails** |
| P3 naive Kendall | dependence | +2,241% | same | **fails** |
| P4 looser HMM tolerance | hmm_fit | −91.3% (faster) | **changed** | **fails** (results) |

- Across the 40 plant × case pairs, nothing failed that should have passed.
- Cases a plant did not touch moved by at most 0.01%, except where the plant really reached them.
- P3's 23-fold slower Kendall's tau moved the whole engine run by only +0.65%, below any sensible threshold. Small, separate workloads are what make a slowdown in one step visible.
- P4 ran 91% faster but changed the regime model's answers, and the accuracy check caught it. Its effect on the engine run's final figures stayed under the 1e-8 tolerance.
- A first version of P2 planted the duplicate work in the normal-GARCH likelihood, which no case uses (the fit case uses Student-t errors, and the CI configuration has no GARCH model). The gate rightly saw no change. It measures what runs, not what the code looks like.

Page weight (configs/perf_golden.json): budgets are the current gzipped size plus 15%, rounded up to a KiB. The page's own code totals 93 KiB gzipped: app.js 72.8, style.css 8.6, imports.js 6.5, engine.js 2.9, the WebAssembly kernel 2.0, index.html 0.3.

**How it runs in CI**  
The `perf-gate` job takes about 4 minutes, alongside the other jobs:
- it builds `qre_perf` for this change and, in a git worktree, for the base commit with the same harness;
- the base build reads this change's configuration and data, so both run the same inputs;
- a base that cannot build or run a case (an older engine without a newer feature) gets no speed comparison for that case, with a note, rather than a failure;
- a table of every case goes to the job summary.

A pull request that changes results on purpose runs `python3 tools/perf_gate.py --head build/apps/qre_perf --update-golden` and commits the file, so the change is visible in review.

**Limits**
- Instructions are not time. Cache misses, memory bandwidth and threading do not show up, and the engine case runs on one thread. The gate catches doing more work, not a work pattern that becomes slower on the same instruction count.
- The comparison only holds for one compiler and its flags (the job pins g++-13 on ubuntu-latest). The golden results are checked there only, because other compilers round differently in the last bits.
- Two of the planted slowdowns were large. The threshold was not probed with a planted change of a few percent.

Run: `python3 python_reference/experiments/perf-gate/gate_experiment.py BUILD_DIR` from the repo root (about 15 minutes).
