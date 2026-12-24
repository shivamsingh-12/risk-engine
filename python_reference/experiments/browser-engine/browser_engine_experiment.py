"""Experiment 36 (Phase 31): can the C++ engine run in the browser, give the same numbers, and keep up with a finger?

    g++ -O3 -march=native -ffp-contract=off -std=c++20 -I../../../cpp/include bench_native.cpp -o /tmp/bench_native
    QRE_RUN=.../qre_run python browser_engine_experiment.py [http://localhost:8000]   (the URL adds the browser part)

1. Agreement. 300 random portfolios of 2 to 25 holdings from the stored price history (2, 3, 5, 10 or 15 years;
   95, 97.5 or 99%; 1 or 10 days), with exactly the returns the page receives (/api/scenarios: float32). The scenario
   kernel's answers -- native C++, WebAssembly, and the JavaScript copy -- against the Python reference.
2. Speed per recomputation (median of 200), for 250 to 3,750 days and 2 to 25 holdings: native C++ (-O3
   -march=native), WebAssembly and JavaScript in Node, and both in Chromium. Against them: re-running the full
   analysis on the server for a new mix, which is what changing the mix meant before (the four fast models).
3. In the page (needs the URL): drag a slider through 100 positions and time each input to the updated number on
   screen, and the module's size and load time.
Results go to results/*.csv.
"""
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qre.risk.scenario import scenario_risk                # noqa: E402
from qre.web import data, server                            # noqa: E402

URL = sys.argv[1] if len(sys.argv) > 1 else None
NATIVE = os.environ.get("BENCH_NATIVE", "/tmp/bench_native")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
app = server.App(tempfile.mkdtemp(), fetchers={"stored": data.long_history_fetcher},
                 qre_run=os.environ.get("QRE_RUN"))
UNIVERSE = [t for t in data.hd.load_price_csv(data.LONG_HISTORY).tickers if not t.startswith("^")]
rng = np.random.default_rng(36)


def returns_for(tickers, years):
    d = app.scenarios({"holdings": [{"ticker": t, "weight": 1} for t in tickers], "years": years, "source": "stored"})
    import base64
    r = np.frombuffer(base64.b64decode(d["returns"]), dtype="<f4").reshape(d["rows"], d["cols"]).astype(float)
    return r


def write_cases(cases, path, reps):
    with open(path, "wb") as f:
        for c in cases:
            r, w = c["r"], c["w"]
            f.write(struct.pack("<4i", r.shape[0], r.shape[1], c["h"], reps))
            f.write(struct.pack("<d", c["c"]))
            f.write(np.ascontiguousarray(r, dtype="<f8").tobytes())
            f.write(np.asarray(w, dtype="<f8").tobytes())


def run(cases, reps):
    path = os.path.join(tempfile.mkdtemp(), "cases.bin")
    write_cases(cases, path, reps)
    native = json.loads(subprocess.run([NATIVE, path], capture_output=True, text=True, check=True).stdout)
    node = json.loads(subprocess.run(["node", os.path.join(HERE, "run_engines.cjs"), path], capture_output=True,
                                     text=True, check=True, timeout=600).stdout)
    return native, node


def csv(name, rows):
    with open(os.path.join(RES, name), "w") as f:
        f.write("\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


# ------------------------------------------------------------------ 1. agreement
print("1. agreement on 300 portfolios")
cases = []
skipped = 0
while len(cases) < 300:
    n = int(rng.integers(2, 26))
    tickers = list(rng.choice(UNIVERSE, size=n, replace=False))
    years = int(rng.choice([2, 3, 5, 10, 15]))
    try:
        r = returns_for(tickers, years)
    except data.DataError:                         # the app refuses these too (e.g. a suspected unadjusted split)
        skipped += 1
        continue
    w = rng.dirichlet(np.ones(n))
    cases.append({"r": r, "w": w, "c": float(rng.choice([0.95, 0.975, 0.99])), "h": int(rng.choice([1, 10]))})
native, node = run(cases, 1)
diff = {k: {"var": 0.0, "es": 0.0, "contrib": 0.0, "vol_rel": 0.0, "tail_mismatch": 0, "bitwise_var_es": 0}
        for k in ("native", "wasm", "js")}
for c, nat, nd in zip(cases, native, node):
    ref = scenario_risk(c["r"], c["w"], c["c"], c["h"])
    for name, x in (("native", nat), ("wasm", nd["wasm"]), ("js", nd["js"])):
        d = diff[name]
        d["var"] = max(d["var"], abs(x["var"] - ref.var))
        d["es"] = max(d["es"], abs(x["es"] - ref.es))
        d["contrib"] = max(d["contrib"], float(np.max(np.abs(np.array(x["contrib"]) - ref.contrib))))
        d["vol_rel"] = max(d["vol_rel"], abs(x["vol"] - ref.vol_annual) / ref.vol_annual)
        d["tail_mismatch"] += int(x["tail_days"] != ref.tail_days)
    for name, x in (("wasm", nd["wasm"]), ("js", nd["js"])):
        diff[name]["bitwise_var_es"] += int(x["var"] == nat["var"] and x["es"] == nat["es"])
    diff["native"]["bitwise_var_es"] += 1
rows = [["engine", "portfolios", "max_abs_diff_var", "max_abs_diff_es", "max_abs_diff_contrib", "max_rel_diff_vol",
         "tail_day_count_mismatches", "var_and_es_bitwise_equal_to_native"]]
for name, d in diff.items():
    rows.append([name, len(cases), f"{d['var']:.3e}", f"{d['es']:.3e}", f"{d['contrib']:.3e}", f"{d['vol_rel']:.3e}",
                 d["tail_mismatch"], d["bitwise_var_es"]])
    print("  ", rows[-1])
csv("agreement.csv", rows)
print(f"   ({skipped} random baskets refused by the data checks and redrawn)")

# ------------------------------------------------------------------ 2. speed per recomputation
print("2. speed")
grid, gcases = [], []
for days in (250, 750, 2500, 3750):
    for n in (2, 10, 25):
        while True:
            tickers = list(rng.choice(UNIVERSE, size=n, replace=False))
            try:
                r = returns_for(tickers, 15)[-days:]
                break
            except data.DataError:
                pass
        grid.append((days, n))
        gcases.append({"r": r, "w": rng.dirichlet(np.ones(n)), "c": 0.99, "h": 1})
native, node = run(gcases, 200)
browser = {}
if URL:
    browser = json.loads(subprocess.run(["node", os.path.join(HERE, "browser_part.mjs"), URL, "speed", json.dumps(grid)],
                                        capture_output=True, text=True, check=True, timeout=900).stdout)
rows = [["days", "holdings", "native_us", "wasm_node_us", "js_node_us", "wasm_chromium_us", "js_chromium_us",
         "recomputations_per_60hz_frame_wasm_chromium"]]
for (days, n), nat, nd in zip(grid, native, node):
    b = browser.get(f"{days}x{n}", {})
    wc = b.get("wasm")
    rows.append([days, n, f"{nat['us']:.1f}", f"{nd['wasm']['us']:.1f}", f"{nd['js']['us']:.1f}",
                 f"{wc:.1f}" if wc else "", f"{b['js']:.1f}" if b.get("js") else "",
                 int(16000 // wc) if wc else ""])
    print("  ", rows[-1])
csv("speed.csv", rows)

if app.qre_run:
    print("   the old way: a new mix re-analysed on the server (four fast models)")
    t = []
    for k in range(5):
        tickers = list(rng.choice(UNIVERSE, size=6, replace=False))
        w = rng.dirichlet(np.ones(6))
        try:
            returns_for(tickers, 3)
        except data.DataError:
            continue
        t0 = time.perf_counter()
        app.analyze({"holdings": [{"ticker": a, "weight": float(b)} for a, b in zip(tickers, w)], "years": 3,
                     "source": "stored", "models": "fast"})
        t.append(time.perf_counter() - t0)
    csv("server_reanalysis.csv", [["runs", "median_s", "min_s", "max_s"],
                                  [len(t), f"{statistics.median(t):.2f}", f"{min(t):.2f}", f"{max(t):.2f}"]])
    print(f"   median {statistics.median(t):.2f} s")

# ------------------------------------------------------------------ 3. in the page
if URL:
    print("3. in the page")
    page = json.loads(subprocess.run(["node", os.path.join(HERE, "browser_part.mjs"), URL, "drag", "[]"],
                                     capture_output=True, text=True, check=True, timeout=900).stdout)
    csv("drag.csv", [list(page.keys()), list(page.values())])
    print("  ", page)
