"""Experiment 38 (Phase 33): how good is the record we can show, can it be trusted, and how soon does it mean anything?

    QRE_RUN=.../qre_run python track_record_experiment.py          (writes data/ledger/replay.json for the scoreboard)

1. The replay. The app's forecast (eight models, averaged with equal weights) for each sample portfolio, every day
   from 2006 to the last stored close, made only from the 250 days before it, by the C++ engine: breaches against
   expected, Kupiec and Christoffersen tests, and the Basel-style traffic light for the whole period and for each
   calendar year, at 99, 97.5 and 95%.
2. Fidelity. (a) The ledger's forecast (Python, the nightly code) against the forecast the app shows (C++ engine) on
   the same prices, for every sample portfolio and level. (b) The ledger run day by day over the last 60 stored trading
   days (as if each evening were real) against the replay's forecasts for the same days.
3. Tamper evidence. 1,000 random edits of the walked-forward ledger, five kinds (change a digit, delete a row, swap two
   rows, insert a copied row, flip a breach), each checked with verify().
4. How soon does it mean anything? Exact power of the Kupiec test (5% level) to flag a model whose true breach rate is
   1, 1.25, 1.5, 2 or 3 times the promised one, after 60 to 2,500 settled days, at 99% and 95%.
5. Cost: time of one nightly update (settle and forecast, five portfolios).
Results go to results/*.csv.
"""
import copy
import csv as csvmod
import json
import os
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.stats import binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.risk import backtest as bt              # noqa: E402
from qre.web import data, ledger, runner, server  # noqa: E402
from qre.web.demo import DemoApp, StoredPrices    # noqa: E402

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
QRE_RUN = os.environ.get("QRE_RUN")
LEVELS = (0.99, 0.975, 0.95)


def csv(name, rows):
    with open(os.path.join(RES, name), "w") as f:
        f.write("\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


def tests(b, c):
    n, k = len(b), int(sum(b))
    return k, n * (1 - c), bt.kupiec_pof(n, k, 1 - c)[1], bt.christoffersen_independence(np.array(b))[1], \
        bt.traffic_light(k, n, 1 - c)


sp = StoredPrices()
books = ledger.portfolios()

# ------------------------------------------------------------------ 1. the replay
print("1. replay")
replay = {"made": None, "models": list(ledger.MODELS), "window": 250, "portfolios": []}
overall = [["portfolio", "confidence", "from", "to", "days", "breaches", "expected", "kupiec_p", "christoffersen_p",
            "traffic_light"]]
years = [["portfolio", "confidence", "year", "days", "breaches", "expected", "traffic_light"]]
forecasts = {}
for name, tickers, w in books:
    w = w / w.sum()
    d, _, p = sp(tickers, "2005-01-01", "9999-12-31")
    d, p, _ = data.prepare(d, tickers, p, min_rows=400)
    work = tempfile.mkdtemp()
    runner.write_price_csv(os.path.join(work, "p.csv"), d, tickers, p)
    with open(os.path.join(work, "run.conf"), "w") as fh:
        fh.write(f"data = {work}/p.csv\nweights = {', '.join(f'{a}={float(b)!r}' for a, b in zip(tickers, w))}\n"
                 f"confidence = {', '.join(map(str, LEVELS))}\nwindow = 250\nmodels = {', '.join(ledger.MODELS)}\n"
                 f"combination = equal\nburn = 1\noutput = {work}/r\n")
    t0 = time.time()
    subprocess.run([QRE_RUN, "--config", os.path.join(work, "run.conf")], check=True, capture_output=True)
    print(f"   {name}: {time.time() - t0:.0f} s")
    entry = {"portfolio": name, "levels": []}
    for c in LEVELS:
        rows = runner._rows(os.path.join(work, "r", f"forecasts_{'%g' % (100 * c)}.csv"))
        rows = [r for r in rows if r["combined_var"] != ""]
        forecasts[(name, c)] = {r["date"]: float(r["combined_var"]) for r in rows}
        dates = [r["date"] for r in rows]
        b = [float(r["loss"]) > float(r["combined_var"]) for r in rows]
        k, e, kp, cp, tl = tests(b, c)
        overall.append([f'"{name}"', c, dates[0], dates[-1], len(b), k, f"{e:.1f}", f"{kp:.3f}", f"{cp:.3f}", tl])
        per = []
        for y in sorted({x[:4] for x in dates}):
            by = [x for x, dd in zip(b, dates) if dd[:4] == y]
            if len(by) < 120:
                continue                                         # a part year (the first and the current)
            ky = int(sum(by))
            light = bt.traffic_light(ky, len(by), 1 - c)
            per.append({"year": int(y), "days": len(by), "breaches": ky, "expected": round(len(by) * (1 - c), 2), "light": light})
            years.append([f'"{name}"', c, y, len(by), ky, f"{len(by) * (1 - c):.1f}", light])
        entry["levels"].append({"confidence": c, "from": dates[0], "to": dates[-1], "days": len(b), "breaches": k,
                                "expected": round(e, 1), "kupiec_p": round(kp, 4), "christoffersen_p": round(cp, 4),
                                "traffic_light": tl, "years": per})
    replay["portfolios"].append(entry)
replay["made"] = max(e["levels"][0]["to"] for e in replay["portfolios"])
csv("replay_overall.csv", overall)
csv("replay_by_year.csv", years)
lights = [["confidence", "years", "green", "yellow", "red"]]
for c in LEVELS:
    ys = [r for r in years[1:] if r[1] == c]
    lights.append([c, len(ys)] + [sum(r[6] == z for r in ys) for z in ("green", "yellow", "red")])
csv("replay_lights.csv", lights)
for r in overall[1:] + lights[1:]:
    print("  ", r)
os.makedirs(os.path.dirname(ledger.REPLAY), exist_ok=True)
with open(ledger.REPLAY, "w") as fh:
    json.dump(replay, fh, indent=1)

# ------------------------------------------------------------------ 2. fidelity
print("2. fidelity")
app = DemoApp(qre_run=QRE_RUN)
rows = [["portfolio", "confidence", "ledger_var", "app_var", "relative_difference_var", "relative_difference_es"]]
for name, tickers, w in books:
    d, p = ledger.history(sp, tickers, sp.last_date)
    f = ledger.forecast(p, w / w.sum())
    out = server.App.analyze(app, {"holdings": [{"ticker": a, "weight": float(b)} for a, b in zip(tickers, w)],
                                   "models": "all", "source": "stored", "confidence": list(LEVELS), "years": 3})
    nd = {x["confidence"]: (x["var"], x["es"]) for x in out["risk"]["next_day"] if x["model"] == "combined"}
    for c in LEVELS:
        rows.append([f'"{name}"', c, f"{f[c][0]:.10f}", f"{nd[c][0]:.10f}", f"{abs(f[c][0] / nd[c][0] - 1):.1e}",
                     f"{abs(f[c][1] / nd[c][1] - 1):.1e}"])
csv("fidelity_now.csv", rows)
print(f"   ledger vs app, largest relative difference {max(float(r[4]) for r in rows[1:]):.1e} (VaR), "
      f"{max(float(r[5]) for r in rows[1:]):.1e} (ES)")

walk = os.path.join(tempfile.mkdtemp(), "ledger.csv")
all_days = sp.table.dates
days = [x for x in all_days if x <= sp.table.dates[-1]][-61:]
t_night = []
for x in days:
    t0 = time.perf_counter()
    ledger.update(sp, walk, as_of=x)
    t_night.append(time.perf_counter() - t0)
L = ledger.read(walk)
fc = {(r["data_to"], r["portfolio"], float(r["confidence"])): float(r["var"]) for r in L if r["kind"] == "forecast"}
oc = [r for r in L if r["kind"] == "outcome"]
diffs, agree, n = [], 0, 0
for r in oc:
    key = (r["portfolio"], float(r["confidence"]))
    rv = forecasts[key].get(r["day"])                           # the replay's forecast for the same day
    if rv is None:
        continue
    lv = fc[(r["data_to"], r["portfolio"], float(r["confidence"]))]
    diffs.append(abs(lv / rv - 1))
    n += 1
csv("fidelity_walk.csv", [["nights", "rows", "settled_outcomes", "compared_with_replay", "max_relative_difference",
                           "median_relative_difference", "chain"],
                          [len(days), len(L), len(oc), n, f"{max(diffs):.1e}", f"{np.median(diffs):.1e}",
                           "intact" if ledger.verify(L)[0] else "BROKEN"]])
print(f"   walk-forward {len(days)} nights: {len(oc)} outcomes, against the replay max {max(diffs):.1e}")

# ------------------------------------------------------------------ 3. tamper evidence
print("3. tamper evidence")
rng = random.Random(38)
kinds = ["change a digit", "delete a row", "swap two rows", "insert a copied row", "flip a breach"]
found = {k: [0, 0] for k in kinds}
for i in range(1000):
    k = kinds[i % 5]
    rows = copy.deepcopy(L)
    j = rng.randrange(len(rows) - 1)
    if k == "change a digit":
        r = rows[j]
        field = "var" if r["kind"] == "forecast" else "loss"
        s = r[field]
        pos = rng.choice([q for q, ch in enumerate(s) if ch.isdigit()])
        r[field] = s[:pos] + str((int(s[pos]) + rng.randrange(1, 10)) % 10) + s[pos + 1:]
    elif k == "delete a row":
        del rows[j]
    elif k == "swap two rows":
        m = rng.randrange(len(rows))
        while m == j:
            m = rng.randrange(len(rows))
        rows[j], rows[m] = rows[m], rows[j]
    elif k == "insert a copied row":
        rows.insert(j, dict(rows[rng.randrange(len(rows))]))
    else:
        cand = [q for q, r in enumerate(rows) if r["kind"] == "outcome"]
        j = rng.choice(cand)
        rows[j]["breach"] = "0" if rows[j]["breach"] == "1" else "1"
    found[k][1] += 1
    found[k][0] += not ledger.verify(rows)[0]
rows = [["edit", "tries", "detected"]] + [[f'"{k}"', v[1], v[0]] for k, v in found.items()]
csv("tamper.csv", rows)
print("  ", {k: f"{v[0]}/{v[1]}" for k, v in found.items()})

# ------------------------------------------------------------------ 4. power of the live record
print("4. power")
rows = [["confidence", "true_rate_multiple", "days", "power_kupiec_5pct"]]
for c in (0.99, 0.95):
    a = 1 - c
    for mult in (1.0, 1.25, 1.5, 2.0, 3.0):
        for n in (60, 125, 250, 500, 1000, 2500):
            ks = np.arange(n + 1)
            reject = np.array([bt.kupiec_pof(n, int(k), a)[1] < 0.05 for k in ks])
            power = float(binom.pmf(ks, n, a * mult)[reject].sum())
            rows.append([c, mult, n, f"{power:.3f}"])
csv("power.csv", rows)
for r in rows[1:]:
    if r[2] in (250, 1000):
        print("  ", r)

# ------------------------------------------------------------------ 5. cost
csv("nightly_cost.csv", [["nights", "median_s", "max_s"], [len(t_night), f"{np.median(t_night):.2f}", f"{max(t_night):.2f}"]])
print(f"5. nightly update: median {np.median(t_night):.2f} s, max {max(t_night):.2f} s")
