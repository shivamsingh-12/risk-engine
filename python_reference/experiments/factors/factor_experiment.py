"""Experiment 39 (Phase 34): how much of a portfolio's risk do simple factors explain, does it hold out of sample, and
do the app's plain-words drivers say the right thing?

    python factor_experiment.py [FF_CSV]      (FF_CSV: Kenneth French's five factors and momentum, daily, in percent;
                                               tools/fetch_data.py saves it as data/factors/ff5_mom_daily.csv)

Three factor models, each fitted by ordinary least squares on three years of daily returns (the app's window):
    CAPM      the market alone (SPY)
    FF5+MOM   Fama-French market, size, value, profitability, investment, and momentum (the academic standard;
              published months late, so not usable live)
    app       the app's ten ETF factors (qre.web.factors), updated every evening
1. Explained, in sample: R^2 over windows ending at each year end 2008-2025, for the five sample portfolios and the 26
   single stocks in the stored history.
2. Explained, out of sample: betas from the window, then the next 252 days' returns predicted from those days' factor
   returns; out-of-sample R^2 = 1 - sum of squared errors / sum of squares about the mean.
3. Stability: how much each portfolio's factor shares move between consecutive windows (mean absolute change), with
   the app's factors split two ways: Euler (correlated factors as they are) and sequential (orthogonalized in order,
   market first; what the app uses).
4. Face validity: the latest window's largest drivers for each sample portfolio, both splits, and how many negative
   shares each split shows.
5. C++ against Python on the CI configuration (factors from configs/ci_factors.csv).
Results go to results/*.csv.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.risk import factors                     # noqa: E402
from qre.web import data, factors as wf          # noqa: E402
from qre.web.demo import EXAMPLES                # noqa: E402

FF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "factors", "ff5_mom_daily.csv")
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
STOCKS = ["AAL", "AAPL", "AMZN", "BA", "BAC", "CAT", "CCL", "F", "GOOGL", "GS", "INTC", "JNJ", "JPM", "KO", "M", "META",
          "MSFT", "NVDA", "PARA", "PG", "T", "TSLA", "VZ", "WBD", "WMT", "XOM"]


def csv(name, rows):
    with open(os.path.join(RES, name), "w") as f:
        f.write("\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


# ------------------------------------------------------------------ the data, on common days
ff = np.genfromtxt(FF, delimiter=",", names=True, dtype=None, encoding="utf-8")
ff_dates = [str(x) for x in ff["date"]]
ff_cols = ["MktRF", "SMB", "HML", "RMW", "CMA", "MOM"]
FFm = np.column_stack([ff[c] for c in ff_cols]) / 100.0
ad, an, av = wf.factor_returns()
names = sorted({t for e in EXAMPLES for t, _ in e["holdings"]} | set(STOCKS) | {"SPY"})
d, t, p = data.long_history_fetcher(names, "2005-01-01", "9999-12-31")
p = np.asarray(p, dtype=float)
col = {x: i for i, x in enumerate(t)}
ret = p[1:] / p[:-1] - 1.0
rdates = d[1:]
common = sorted(set(rdates) & set(ff_dates) & set(ad))
ri = {x: i for i, x in enumerate(rdates)}
fi = {x: i for i, x in enumerate(ff_dates)}
ai = {x: i for i, x in enumerate(ad)}
R = ret[[ri[x] for x in common]]
FFX = FFm[[fi[x] for x in common]]
APP = av[[ai[x] for x in common]]
MKT = R[:, [col["SPY"]]]
MODELS = {"CAPM": (MKT, ["market"], False), "FF5+MOM": (FFX, ["market", "size", "value", "profitability", "investment",
                                                                 "momentum"], False),
          "app": (APP, an, False), "app (sequential)": (APP, an, True)}
print(f"common days {common[0]} to {common[-1]} ({len(common)})")


def series():
    out = {}
    for e in EXAMPLES:
        w = np.array([float(x) for _, x in e["holdings"]])
        w = w / w.sum()
        out[e["name"]] = (R[:, [col[x] for x, _ in e["holdings"]]], w, "sample")
    for s in STOCKS:
        out[s] = (R[:, [col[s]]], np.array([1.0]), "stock")
    return out


# year-end windows of 756 days (three years), and the 252 days after each
ends = [i for i in range(1, len(common)) if common[i][:4] != common[i - 1][:4]]   # first day of each year
ends = [i for i in ends if i >= 756 and common[i - 1][:4] >= "2008" and i + 252 <= len(common)]
rows_in = [["series", "kind", "model", "windows", "mean_r2_in", "mean_r2_out"]]
stab = [["portfolio", "model", "mean_abs_change_in_shares"]]
summary = {}
for name, (A, w, kind) in series().items():
    y = A @ w
    ok = np.all(np.isfinite(A), axis=1)
    for model, (F, fn, seq) in MODELS.items():
        r2_in, r2_out, prev, moves = [], [], None, []
        for e in ends:
            a, b = e - 756, e
            if not ok[a:b + 252].all():
                continue
            f = factors.fit(y[a:b], F[a:b], fn, sequential=seq)
            r2_in.append(f.r2)
            yo, Fo = y[b:b + 252], F[b:b + 252]
            g = factors.fit(y[a:b], F[a:b], fn) if seq else f     # same fitted model; betas on the raw factors
            pred = g.alpha + Fo @ g.beta
            r2_out.append(1 - np.sum((yo - pred) ** 2) / np.sum((yo - yo.mean()) ** 2))
            sh = np.append(f.shares, f.specific_share)
            if prev is not None:
                moves.append(np.mean(np.abs(sh - prev)))
            prev = sh
        if not r2_in:
            continue
        rows_in.append([f'"{name}"', kind, model, len(r2_in), f"{np.mean(r2_in):.3f}", f"{np.mean(r2_out):.3f}"])
        summary.setdefault((kind, model), []).append((np.mean(r2_in), np.mean(r2_out)))
        if kind == "sample":
            stab.append([f'"{name}"', model, f"{np.mean(moves):.3f}"])
csv("explained.csv", rows_in)
csv("stability.csv", stab)
agg = [["kind", "model", "series", "mean_r2_in", "mean_r2_out", "median_r2_out"]]
for (kind, model), v in sorted(summary.items()):
    v = np.array(v)
    agg.append([kind, model, len(v), f"{v[:, 0].mean():.3f}", f"{v[:, 1].mean():.3f}", f"{np.median(v[:, 1]):.3f}"])
    print("  ", agg[-1])
csv("explained_summary.csv", agg)

# ------------------------------------------------------------------ 4. face validity, the app's model, latest window
print("4. latest window, the app's factors")
d2, n2, v2 = wf.factor_returns()
last = d2[-756:]
rows = [["portfolio", "split", "r2", "beta_market", "top_driver", "share", "second", "share2", "third", "share3",
         "negative_shares", "specific"]]
for e in EXAMPLES:
    tick = [x for x, _ in e["holdings"]]
    w = np.array([float(x) for _, x in e["holdings"]])
    w = w / w.sum()
    dd, _, pp = data.long_history_fetcher(tick, last[0], last[-1])
    pp = np.asarray(pp, dtype=float)
    rr = pp[1:] / pp[:-1] - 1.0
    idx = {x: i for i, x in enumerate(dd[1:])}
    keep = [x for x in last if x in idx and np.all(np.isfinite(rr[idx[x]]))]
    y = rr[[idx[x] for x in keep]] @ w
    F = v2[[d2.index(x) for x in keep]]
    for split, seq in (("euler", False), ("sequential", True)):
        f = factors.fit(y, F, n2, sequential=seq)
        o = np.argsort(-np.abs(f.shares))
        rows.append([f'"{e["name"]}"', split, f"{f.r2:.2f}", f"{f.beta[0]:.2f}"]
                    + sum([[n2[o[i]], f"{f.shares[o[i]]:+.2f}"] for i in range(3)], [])
                    + [int((f.shares < -0.005).sum()), f"{f.specific_share:.2f}"])
        print("  ", rows[-1])
csv("latest_drivers.csv", rows)

# ------------------------------------------------------------------ 5. C++ against Python
qre_run = os.environ.get("QRE_RUN")
if qre_run:
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    subprocess.run([qre_run, "--config", "configs/ci_smoke.conf", "--output", a], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "qre.engine.run", "--config", "configs/ci_smoke.conf", "--output", b], cwd=ROOT,
                   env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python_reference")), check=True, capture_output=True)
    from qre.engine.compare import compare_csv
    rows = [["file", "largest_relative_difference", "column"]]
    for fname in ("factors.csv", "factor_betas.csv"):
        worst = compare_csv(os.path.join(a, fname), os.path.join(b, fname))
        c, (dd_, _) = max(worst.items(), key=lambda kv: kv[1][0])
        rows.append([fname, f"{dd_:.2e}", c])
        print("  ", rows[-1])
    csv("cpp_vs_python.csv", rows)
