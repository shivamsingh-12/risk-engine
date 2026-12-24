"""Experiment 40 (Phase 35): do holdings fall together more than ordinary correlation says, and does it matter for
the bad-day figure?

    QRE_RUN=.../qre_run python tail_experiment.py

1. Measuring it honestly. Simulated jointly normal returns with a fixed correlation of 0.5: the correlation on the
   portfolio's own worst 10% of days (the first version's "bad days"), against days picked by the past 21 days'
   volatility (the app's), against all days. A measure that finds a change where there is none is wrong.
2. Real data. Every pair of the 26 stocks and the sample portfolios' holdings, 2007 to 2026: correlation on calm and
   on turbulent days, and the empirical tail dependence at 5% against what a Gaussian dependence with the same
   correlation gives (simulated with the same number of days) and what a fitted Student-t copula gives.
3. Does it matter? Each sample portfolio's 99% one-day VaR from 20,000 simulated days with the holdings' own past
   returns as marginals, joined by a Gaussian copula or by a t copula (correlation from Kendall's tau, degrees of
   freedom by maximum likelihood), refitted every year on the past three years, against plain historical simulation
   on the same window: breaches against expected, 2008 to 2026.
4. C++ against Python on the CI configuration, and the time the engine spends on this.
Results go to results/*.csv.
"""
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.risk import backtest as bt               # noqa: E402
from qre.risk import dependence                   # noqa: E402
from qre.web import data                          # noqa: E402
from qre.web.demo import EXAMPLES                 # noqa: E402

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
rng = np.random.default_rng(40)
STOCKS = ["AAL", "AAPL", "AMZN", "BA", "BAC", "CAT", "CCL", "F", "GOOGL", "GS", "INTC", "JNJ", "JPM", "KO", "M", "META",
          "MSFT", "NVDA", "PG", "T", "TSLA", "VZ", "WMT", "XOM"]


def engine_cost(qre_run):
    """The dependence step's own cost: 25 holdings, three years (300 pairs). Run alone: python tail_experiment.py cost"""
    from qre.web import runner
    tick = STOCKS[:24] + ["SPY"]
    dd_, _, p_ = data.long_history_fetcher(tick, "2024-01-01", "2026-12-31")
    dd_, p_, _ = data.prepare(dd_, tick, p_, min_rows=380)
    times = {"days": len(dd_)}
    for on in (False, True):
        work = tempfile.mkdtemp()
        runner.write_price_csv(os.path.join(work, "p.csv"), dd_, tick, p_)
        with open(os.path.join(work, "c.conf"), "w") as fh:
            fh.write(f"data = {work}/p.csv\nweights = " + ", ".join(f"{x}=0.04" for x in tick) +
                     "\nconfidence = 0.99\nwindow = 250\nmodels = historical\nburn = 1\n" +
                     ("dependence = on\n" if on else "") + f"output = {work}/r\n")
        t1 = time.perf_counter()
        for _ in range(5):
            subprocess.run([qre_run, "--config", os.path.join(work, "c.conf")], check=True, capture_output=True)
        times[on] = (time.perf_counter() - t1) / 5
    return times


def csv(name, rows):
    with open(os.path.join(RES, name), "w") as f:
        f.write("\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


if sys.argv[1:] == ["cost"]:
    print(engine_cost(os.environ["QRE_RUN"]))
    sys.exit(0)


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


# ------------------------------------------------------------------ 1. measuring it honestly
print("1. jointly normal returns, correlation 0.5")
rows = [["trial", "all_days", "own_worst_10pct_days", "turbulent_by_past_volatility", "calm_by_past_volatility"]]
vals = []
for k in range(200):
    T = 3000
    z = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], size=T) * 0.01
    port = z.mean(axis=1)
    worst = port <= np.quantile(port, 0.10)
    d = dependence.analyze(z, [0.5, 0.5], ["A", "B"])
    vals.append((corr(z[:, 0], z[:, 1]), corr(z[worst, 0], z[worst, 1]), d.avg["corr_stress"], d.avg["corr_calm"]))
v = np.array(vals)
for i in range(3):
    rows.append([i] + [f"{x:.3f}" for x in v[i]])
rows.append(["mean of 200"] + [f"{x:.3f}" for x in v.mean(axis=0)])
rows.append(["sd of 200"] + [f"{x:.3f}" for x in v.std(axis=0)])
csv("measuring.csv", rows)
print("   mean:", [f"{x:.3f}" for x in v.mean(axis=0)])

# ------------------------------------------------------------------ 2. real data
print("2. real data, 2007-2026")
names = sorted(set(STOCKS) | {t for e in EXAMPLES for t, _ in e["holdings"]})
d0, t0, p0 = data.long_history_fetcher(names, "2007-01-01", "9999-12-31")
P = np.asarray(p0, dtype=float)
col = {x: i for i, x in enumerate(t0)}
RET = P[1:] / P[:-1] - 1.0


def tcopula_nu(U, Rm, grid=(2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100)):
    """Degrees of freedom by maximum likelihood over a grid, with the correlation fixed by Kendall's tau."""
    best, bll = None, -np.inf
    Rinv = np.linalg.inv(Rm)
    _, logdet = np.linalg.slogdet(Rm)
    n = Rm.shape[0]
    for nu in grid:
        X = stats.t.ppf(U, nu)
        q = np.einsum("ij,jk,ik->i", X, Rinv, X)
        ll = (stats.multivariate_t(np.zeros(n), Rm, df=nu).logpdf(X) - stats.t.logpdf(X, nu).sum(axis=1)).sum() \
            if n > 1 else 0.0
        del q
        if ll > bll:
            best, bll = nu, ll
    return best


def tau_corr(R):
    n = R.shape[1]
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = np.sin(np.pi / 2 * stats.kendalltau(R[:, i], R[:, j]).statistic)
    w, V = np.linalg.eigh(M)                                 # nearest positive definite, if the taus disagree
    M = V @ np.diag(np.maximum(w, 1e-6)) @ V.T
    dd = np.sqrt(np.diag(M))
    return M / np.outer(dd, dd)


def lam(U, q=0.05):
    return float(np.mean((U[:, 0] <= q) & (U[:, 1] <= q))) / q


rows = [["a", "b", "days", "corr_all", "corr_calm", "corr_turbulent", "lambda05_empirical", "lambda05_gaussian",
         "lambda05_t", "nu_t"]]
pairs = [(a, b) for i, a in enumerate(STOCKS) for b in STOCKS[i + 1:]]
for a, b in pairs:
    X = RET[:, [col[a], col[b]]]
    X = X[np.all(np.isfinite(X), axis=1)]
    T = len(X)
    d = dependence.analyze(X, [0.5, 0.5], [a, b])
    U = np.column_stack([stats.rankdata(X[:, j]) / (T + 1) for j in range(2)])
    Rm = tau_corr(X)
    G = rng.multivariate_normal([0, 0], Rm, size=T)
    lg = np.mean([lam(np.column_stack([stats.rankdata(g) / (T + 1) for g in rng.multivariate_normal([0, 0], Rm, size=T).T]))
                  for _ in range(20)])
    nu = tcopula_nu(U, Rm)
    lt = np.mean([lam(stats.t.cdf(rng.multivariate_normal([0, 0], Rm, size=T) /
                                  np.sqrt(rng.chisquare(nu, size=(T, 1)) / nu), nu)) for _ in range(20)])
    del G
    rows.append([a, b, T, f"{d.avg['corr_all']:.3f}", f"{d.avg['corr_calm']:.3f}", f"{d.avg['corr_stress']:.3f}",
                 f"{d.avg['lambda_05']:.3f}", f"{lg:.3f}", f"{lt:.3f}", nu])
csv("pairs.csv", rows)
A = np.array([[float(x) for x in r[3:9]] for r in rows[1:]])
nus = np.array([float(r[9]) for r in rows[1:]])
summ = [["pairs", "mean_corr_all", "mean_corr_calm", "mean_corr_turbulent", "pairs_turbulent_above_calm",
         "mean_lambda05_empirical", "mean_lambda05_gaussian", "mean_lambda05_t", "pairs_empirical_above_gaussian",
         "median_nu"],
        [len(A), f"{A[:, 0].mean():.3f}", f"{A[:, 1].mean():.3f}", f"{A[:, 2].mean():.3f}", int((A[:, 2] > A[:, 1]).sum()),
         f"{A[:, 3].mean():.3f}", f"{A[:, 4].mean():.3f}", f"{A[:, 5].mean():.3f}", int((A[:, 3] > A[:, 4]).sum()),
         float(np.median(nus))]]
csv("pairs_summary.csv", summ)
print("  ", dict(zip(summ[0], summ[1])))

# ------------------------------------------------------------------ 3. does it matter for the 99% VaR?
print("3. copula VaR backtest")


def sim_losses(Xw, w, kind, n=20000):
    T, N = Xw.shape
    if kind == "historical":
        return -(Xw @ w)
    Rm = tau_corr(Xw)
    if kind == "gaussian":
        U = stats.norm.cdf(rng.multivariate_normal(np.zeros(N), Rm, size=n))
    else:
        Uw = np.column_stack([stats.rankdata(Xw[:, j]) / (T + 1) for j in range(N)])
        nu = tcopula_nu(Uw, Rm)
        Z = rng.multivariate_normal(np.zeros(N), Rm, size=n) / np.sqrt(rng.chisquare(nu, size=(n, 1)) / nu)
        U = stats.t.cdf(Z, nu)
    sims = np.column_stack([np.quantile(Xw[:, j], U[:, j]) for j in range(N)])  # the holdings' own past returns
    return -(sims @ w)


rows = [["portfolio", "method", "days", "breaches", "expected", "ratio", "kupiec_p"]]
dates = d0[1:]
years = sorted({x[:4] for x in dates if "2008" <= x[:4] <= "2026"})
for e in EXAMPLES:
    tick = [x for x, _ in e["holdings"]]
    w = np.array([float(x) for _, x in e["holdings"]])
    w = w / w.sum()
    X = RET[:, [col[x] for x in tick]]
    ok = np.all(np.isfinite(X), axis=1)
    res = {m: [0, 0] for m in ("historical", "gaussian", "t")}
    for y in years:
        idx = [i for i, x in enumerate(dates) if x[:4] == y and ok[i]]
        if not idx:
            continue
        start = idx[0]
        win = [i for i in range(max(0, start - 756), start) if ok[i]]
        if len(win) < 700:
            continue
        Xw = X[win]
        realized = -(X[idx] @ w)
        for m in res:
            v99 = float(np.quantile(sim_losses(Xw, w, m), 0.99))
            res[m][0] += int((realized > v99).sum())
            res[m][1] += len(idx)
    for m, (k, n) in res.items():
        rows.append([f'"{e["name"]}"', m, n, k, f"{0.01 * n:.1f}", f"{k / (0.01 * n):.2f}", f"{bt.kupiec_pof(n, k, 0.01)[1]:.3f}"])
        print("  ", rows[-1])
csv("copula_var.csv", rows)
pooled = [["method", "days", "breaches", "expected", "ratio"]]
for m in ("historical", "gaussian", "t"):
    k = sum(int(r[3]) for r in rows[1:] if r[1] == m)
    n = sum(int(r[2]) for r in rows[1:] if r[1] == m)
    pooled.append([m, n, k, f"{0.01 * n:.1f}", f"{k / (0.01 * n):.2f}"])
csv("copula_var_pooled.csv", pooled)

# ------------------------------------------------------------------ 4. C++ against Python, and cost
qre_run = os.environ.get("QRE_RUN")
if qre_run:
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    subprocess.run([qre_run, "--config", "configs/ci_smoke.conf", "--output", a], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([sys.executable, "-m", "qre.engine.run", "--config", "configs/ci_smoke.conf", "--output", b], cwd=ROOT,
                   env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python_reference")), check=True, capture_output=True)
    from qre.engine.compare import compare_csv
    worst = compare_csv(os.path.join(a, "dependence.csv"), os.path.join(b, "dependence.csv"))
    c, (dd, _) = max(worst.items(), key=lambda kv: kv[1][0])
    times = engine_cost(qre_run)
    csv("cpp_vs_python.csv", [["file", "largest_relative_difference", "column", "engine_seconds_without",
                                "engine_seconds_with_kendall_n2", "engine_seconds_with_kendall_nlogn", "holdings", "days"],
                               ["dependence.csv", f"{dd:.2e}", c, f"{times[False]:.2f}", "0.65",   # O(n^2): first run
                                f"{times[True]:.2f}", 25, times["days"]]])
    print(f"4. C++ vs Python {dd:.2e}; engine {times[False]:.2f} s -> {times[True]:.2f} s with dependence (25 holdings)")
