"""Experiment 37 (Phase 32): do the market's "weather" regimes exist, can we see them in time, and do they help?

    QRE_RUN=.../qre_run python regime_experiment.py

1. Recovery. Simulated regime-switching returns (3 regimes, then 2), 40 seeds each at 750 and 2,500 days. How close
   are the fitted volatilities, how often is each day's regime right (Viterbi with the fitted parameters, against the
   same with the true parameters, the best possible), and how often does BIC pick the true number of regimes?
2. Seeing them in time. SPY, 2005 to 2026, strictly out of sample: every 21 trading days the model is refitted on the
   previous 1,000 days only, then gives P(stormy tomorrow) for each of the next 21 days from the data up to the day
   before. Against what happened next: the next day's move and the next 20 days' realized volatility, by bucket of
   P(stormy); the VIX on the same day; and the share of days flagged stormy (P > 0.5) in five crises and a calm year.
3. Does it make a better VaR? The engine's regime model ("hmm": two regimes on the last 250 days, tomorrow's loss a
   mixture) backtested by the C++ engine against five of the eight existing models, on the five sample portfolios,
   2005 to 2026, at 99% and 97.5%: breaches, Kupiec and Christoffersen p-values, traffic light, mean FZ0 (lower is
   better) and its rank.
4. C++ against Python: the CI configuration (four models plus hmm, regimes = auto) run by both engines.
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
from qre.models import hmm                       # noqa: E402
from qre.web import data, runner                 # noqa: E402

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
QRE_RUN = os.environ.get("QRE_RUN")


def csv(name, rows):
    with open(os.path.join(RES, name), "w") as f:
        f.write("\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


# ------------------------------------------------------------------ 1. recovery on simulated data
TRUE = {3: (np.array([[0.98, 0.02, 0.0], [0.03, 0.95, 0.02], [0.0, 0.05, 0.95]]),
            np.array([0.0008, 0.0, -0.002]), np.array([0.006, 0.012, 0.03])),
        2: (np.array([[0.98, 0.02], [0.06, 0.94]]), np.array([0.0006, -0.0015]), np.array([0.008, 0.025]))}


def simulate(k, T, seed):
    A, mu, sd = TRUE[k]
    rng = np.random.default_rng(seed)
    s, x, ss = 0, np.empty(T), np.empty(T, dtype=int)
    u = rng.random(T)
    z = rng.standard_normal(T)
    for t in range(T):
        s = int(np.searchsorted(np.cumsum(A[s]), u[t]))
        ss[t] = s
        x[t] = mu[s] + sd[s] * z[t]
    return x, ss


print("1. recovery")
rows = [["true_regimes", "days", "seeds", "vol_error_calm_pct", "vol_error_stormy_pct", "day_accuracy_fitted",
         "day_accuracy_true_params", "bic_picks_true_k"]]
for k in (3, 2):
    for T in (750, 2500):
        err0, errk, acc, acc_true, pick = [], [], [], [], 0
        for seed in range(40):
            x, s = simulate(k, T, 1000 * k + seed)
            f = hmm.fit(x, k)
            A, mu, sd = TRUE[k]
            truth = hmm.HMMFit(k=k, pi=np.full(k, 1 / k), A=A, mu=mu, sigma=sd, loglik=0, iterations=0, converged=True,
                               filtered=None, smoothed=None)
            err0.append(abs(f.sigma[0] / sd[0] - 1))
            errk.append(abs(f.sigma[-1] / sd[-1] - 1))
            acc.append(float((hmm.viterbi(x, f) == s).mean()))
            acc_true.append(float((hmm.viterbi(x, truth) == s).mean()))
            pick += int(hmm.choose(x).k == k)
        rows.append([k, T, 40, f"{100 * np.median(err0):.1f}", f"{100 * np.median(errk):.1f}", f"{np.mean(acc):.3f}",
                     f"{np.mean(acc_true):.3f}", f"{pick}/40"])
        print("  ", rows[-1])
csv("recovery.csv", rows)

# ------------------------------------------------------------------ 2. out of sample on SPY
print("2. SPY, out of sample")
dates, ticks, prices = data.long_history_fetcher(["SPY", "^VIX"], "2001-01-01", "2100-01-01")
prices = np.asarray(prices, dtype=float)
ok = np.isfinite(prices).all(axis=1)
dates = [d for d, o in zip(dates, ok) if o]
spy, vix = prices[ok, 0], prices[ok, 1]
r = spy[1:] / spy[:-1] - 1.0
rdates, rvix = dates[1:], vix[1:]
FIT, STEP = 1000, 21
p_storm = np.full(r.size, np.nan)                   # P(stormy on day t | returns before t)
p_calm = np.full(r.size, np.nan)                    # P(calm on day t | returns before t)
ks = []
for start in range(FIT, r.size, STEP):
    f = hmm.choose(r[start - FIT:start])
    ks.append(f.k)
    end = min(start + STEP, r.size)
    x = r[start - FIT:end]
    _, alpha, _, _ = hmm._forward_backward(x, f.pi, f.A, f.mu, f.sigma)
    for t in range(start, end):
        nxt = alpha[t - (start - FIT) - 1] @ f.A                # filtered to t-1, one step ahead
        p_storm[t], p_calm[t] = nxt[-1], nxt[0]
fwd20 = np.full(r.size, np.nan)
for t in range(r.size - 20):
    fwd20[t] = r[t:t + 20].std(ddof=1) * np.sqrt(252)
have = np.isfinite(p_storm)
rows = [["p_stormy_bucket", "days", "next_day_abs_move_annualized", "next_20_day_vol", "vix_mean"]]
edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
for lo, hi in zip(edges, edges[1:]):
    m = have & (p_storm >= lo) & (p_storm < hi)
    m20 = m & np.isfinite(fwd20)
    rows.append([f"{lo:.1f}-{min(hi, 1):.1f}", int(m.sum()),
                 f"{np.mean(np.abs(r[m])) * np.sqrt(np.pi / 2) * np.sqrt(252):.3f}" if m.any() else "",
                 f"{np.mean(fwd20[m20]):.3f}" if m20.any() else "", f"{np.mean(rvix[m]):.1f}" if m.any() else ""])
    print("  ", rows[-1])
corr = np.corrcoef(p_storm[have], rvix[have])[0, 1]
rows.append(["corr(P stormy, VIX)", int(have.sum()), "", "", f"{corr:.3f}"])
rows.append(["regimes chosen by BIC at each refit", len(ks), f"2: {ks.count(2)}", f"3: {ks.count(3)}", ""])
print(f"   corr with VIX {corr:.3f}; refits {len(ks)} (2 regimes {ks.count(2)}, 3 regimes {ks.count(3)})")
csv("spy_out_of_sample.csv", rows)
EPISODES = [("Global financial crisis", "2008-09-15", "2009-03-31"), ("Euro debt crisis", "2011-08-01", "2011-10-31"),
            ("China and oil sell-off", "2015-08-18", "2016-02-29"), ("COVID crash", "2020-02-24", "2020-04-30"),
            ("2022 bear market", "2022-01-03", "2022-10-14"), ("Calm year 2017", "2017-01-03", "2017-12-29")]
rows = [["episode", "from", "to", "days", "share_flagged_stormy", "share_not_calm", "mean_p_stormy", "realized_vol"]]
for name, a, b in EPISODES:
    m = have & np.array([a <= d <= b for d in rdates])
    rows.append([f'"{name}"', a, b, int(m.sum()), f"{np.mean(p_storm[m] > 0.5):.2f}", f"{np.mean(p_calm[m] < 0.5):.2f}",
                 f"{np.mean(p_storm[m]):.2f}",
                 f"{r[m].std(ddof=1) * np.sqrt(252):.2f}"])
    print("  ", rows[-1])
csv("episodes.csv", rows)
with open(os.path.join(RES, "spy_p_stormy.csv"), "w") as fh:          # the series, for a chart
    fh.write("date,p_stormy,vix\n")
    for d, p, v in zip(rdates, p_storm, rvix):
        if np.isfinite(p):
            fh.write(f"{d},{p:.4f},{v:.2f}\n")

# ------------------------------------------------------------------ 3. the regime VaR model in the backtest
if QRE_RUN:
    print("3. backtest of the regime model (C++ engine)")
    from qre.web.demo import EXAMPLES
    models = ["historical", "ewma", "fhs", "garch", "garch_t", "hmm"]
    rows = [["portfolio", "confidence", "model", "days", "breaches", "expected", "kupiec_p", "christoffersen_p",
             "traffic_light", "mean_fz0", "fz0_rank"]]
    for ex in EXAMPLES:
        tickers = [t for t, _ in ex["holdings"]]
        w = np.array([float(x) for _, x in ex["holdings"]])
        w = w / w.sum()
        d, t, p = data.long_history_fetcher(tickers, "2005-01-01", "2100-01-01")
        d, p, _ = data.prepare(d, tickers, p, min_rows=400)
        work = tempfile.mkdtemp()
        out = os.path.join(work, "report")
        runner.write_price_csv(os.path.join(work, "p.csv"), d, tickers, p)
        with open(os.path.join(work, "run.conf"), "w") as fh:
            fh.write(f"data = {work}/p.csv\nweights = {', '.join(f'{a}={float(b)!r}' for a, b in zip(tickers, w))}\n"
                     f"confidence = 0.99, 0.975\nwindow = 250\nmodels = {', '.join(models)}\ncombination = equal\n"
                     f"burn = 100\noutput = {out}\n")
        subprocess.run([QRE_RUN, "--config", os.path.join(work, "run.conf")], check=True, capture_output=True)
        summ = runner._rows(os.path.join(out, "backtest_summary.csv"))
        for c in ("0.99", "0.975"):
            part = [s for s in summ if s["confidence"] == c and s["model"] != "combined"]
            order = sorted(part, key=lambda s: float(s["mean_fz0"]))
            for s in part:
                rows.append([f'"{ex["name"]}"', c, s["model"], s["n_obs"], s["breaches"], f"{float(s['expected']):.1f}",
                             f"{float(s['kupiec_p']):.3f}", f"{float(s['christoffersen_p']):.3f}", s["traffic_light"],
                             f"{float(s['mean_fz0']):.4f}", order.index(s) + 1])
            h = [s for s in part if s["model"] == "hmm"][0]
            print(f"   {ex['name']:<32} {c}: hmm {h['breaches']} breaches ({float(h['expected']):.0f} expected), "
                  f"Kupiec {float(h['kupiec_p']):.3f}, FZ0 rank {order.index(h) + 1}/{len(part)}")
    csv("backtest.csv", rows)
    agg = {}
    for row in rows[1:]:
        key = (row[2], row[1])
        a = agg.setdefault(key, [0, 0.0, 0, 0, 0, 0])
        a[0] += int(row[4]); a[1] += float(row[5]); a[2] += int(row[10]); a[3] += 1
        a[4] += row[8] == "green"; a[5] += float(row[7]) >= 0.05
    out = [["confidence", "model", "breaches_over_expected", "mean_fz0_rank", "green_lights", "christoffersen_pass"]]
    for (m, c), a in sorted(agg.items(), key=lambda kv: (kv[0][1], kv[1][2])):
        out.append([c, m, f"{a[0] / a[1]:.2f}", f"{a[2] / a[3]:.1f}", f"{a[4]}/{a[3]}", f"{a[5]}/{a[3]}"])
    csv("backtest_by_model.csv", out)

    # ------------------------------------------------------------------ 4. C++ against Python
    print("4. C++ against Python (configs/ci_smoke.conf)")
    a, b = tempfile.mkdtemp(), tempfile.mkdtemp()
    subprocess.run([QRE_RUN, "--config", "configs/ci_smoke.conf", "--output", a], cwd=ROOT, check=True, capture_output=True)
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python_reference"))
    subprocess.run([sys.executable, "-m", "qre.engine.run", "--config", "configs/ci_smoke.conf", "--output", b], cwd=ROOT,
                   env=env, check=True, capture_output=True)
    from qre.engine.compare import compare_csv, report_files
    rows = [["file", "largest_relative_difference", "column"]]
    for fname in report_files(a):
        worst = compare_csv(os.path.join(a, fname), os.path.join(b, fname))
        col, (d, _) = max(worst.items(), key=lambda kv: kv[1][0])
        rows.append([fname, f"{d:.2e}", col])
        print("  ", rows[-1])
    csv("cpp_vs_python.csv", rows)
