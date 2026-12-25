"""Experiment 47 (Phase 42): when does liquidity matter for a portfolio's bad day, and how sure can we be?

Data: the stored daily closes and share volumes, 2005 to 13 Nov 2026 (tools/fetch_data.py; the volumes stay out of
git). ADV = median daily dollar volume of the last 20 trading days; sigma and covariance from the last 250 days.
Model: qre.risk.liquidity (square-root impact, Y = 1, at most one day's volume a day, 2 bp half-spread), 99% one day.
  A  where: for each stored stock and fund, and each sample portfolio, the size at which selling it as fast as possible
     costs 10% (and 50%) of its one-day VaR
  B  when: a $1 billion position in the six large stocks and in four thinner names, every month end 2007-2026: cost as
     a share of VaR, and what moved it (volatility, volume)
  C  model risk: the 10% size under Y = 0.5, 1, 1.5 and under linear instead of square-root impact
  D  how fast: for portfolios of $1m to $50 billion, the participation rate that minimizes liquidity-adjusted ES, and
     what it saves against selling as fast as possible
  E  a check against data: across the stored tickers, does the model's cost per dollar (sigma / sqrt(ADV)) rank them
     like the Amihud illiquidity ratio (mean |return| per dollar traded, the standard empirical measure)?
Run:  python3 python_reference/experiments/liquidity/liquidity_experiment.py   (under a minute)"""
import csv
import math
import os
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.data import hardening as hd  # noqa: E402
from qre.risk import liquidity as lq  # noqa: E402
from qre.web.demo import EXAMPLES  # noqa: E402

OUT = os.path.join(HERE, "results")
SIX = ["AAPL", "CAT", "JNJ", "JPM", "PG", "XOM"]
THIN = ["AAL", "M", "CCL", "F"]


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load():
    c = hd.load_price_csv(os.path.join(ROOT, "data", "market_data", "long_history_close.csv"))
    rows = list(csv.reader(open(os.path.join(ROOT, "data", "market_data", "long_history_volume.csv"))))
    vt = rows[0][1:]
    vd = [r[0] for r in rows[1:]]
    vol = np.array([[float(x) if x else np.nan for x in r[1:]] for r in rows[1:]])
    idx = {d: i for i, d in enumerate(c.dates)}
    keep = [i for i, d in enumerate(vd) if d in idx]
    tick = [t for t in vt if t in c.tickers and not t.startswith("^")]
    P = np.array([[c.prices[idx[vd[i]], c.tickers.index(t)] for t in tick] for i in keep])
    V = np.array([[vol[i, vt.index(t)] for t in tick] for i in keep])
    return [vd[i] for i in keep], tick, P, V


def last_good(P, V, cols):
    """The last row with a price and a volume for every column."""
    ok = np.isfinite(P[:, cols]).all(axis=1) & np.isfinite(V[:, cols]).all(axis=1)
    return int(np.nonzero(ok)[0][-1])


def state(P, V, cols, t, window=250):
    """ADV and daily covariance at row t for the given columns."""
    adv = np.array([lq.adv_from_history(P[:t + 1, j], V[:t + 1, j], 20) for j in cols])
    W = P[t - window:t + 1, cols]
    W = W[np.isfinite(W).all(axis=1)]                    # a few rows have a volume but no close: skip them
    R = W[1:] / W[:-1] - 1
    return adv, np.atleast_2d(np.cov(R, rowvar=False, ddof=1))


def part_a(dates, tick, P, V):
    rows = []
    for j, name in enumerate(tick):
        adv, cov = state(P, V, [j], last_good(P, V, [j]))
        if not np.isfinite(adv).all() or not np.isfinite(cov).all():
            continue
        s10 = lq.size_where_cost_reaches([1.0], adv, cov, 0.10)
        s50 = lq.size_where_cost_reaches([1.0], adv, cov, 0.50)
        rows.append({"holding": name, "adv_usd": adv[0], "sigma_daily": math.sqrt(cov[0, 0]), "size_10pct": s10,
                     "size_50pct": s50, "size_10pct_in_days_of_volume": s10 / adv[0]})
    rows.sort(key=lambda r: r["size_10pct"])
    for e in EXAMPLES:
        names = [x for x, _ in e["holdings"]]
        if any(x not in tick for x in names):
            continue
        w = np.array([float(x) for _, x in e["holdings"]])
        w = w / np.abs(w).sum() if w.min() < 0 else w / w.sum()
        cols = [tick.index(x) for x in names]
        adv, cov = state(P, V, cols, last_good(P, V, cols))
        rows.append({"holding": "portfolio: " + e["name"], "adv_usd": float("nan"), "sigma_daily": float("nan"),
                     "size_10pct": lq.size_where_cost_reaches(w, adv, cov, 0.10), "size_50pct": lq.size_where_cost_reaches(w, adv, cov, 0.50),
                     "size_10pct_in_days_of_volume": float("nan")})
    write("where.csv", rows)
    return rows


def part_b(dates, tick, P, V):
    rows = []
    ends = [i for i in range(1, len(dates)) if dates[i][:7] != dates[i - 1][:7] and dates[i - 1] >= "2007-01"]
    for i in ends:
        t = i - 1
        row = {"date": dates[t]}
        for label, names in (("six", SIX), ("thin", THIN)):
            cols = [tick.index(x) for x in names]
            adv, cov = state(P, V, cols, t)
            if not (np.isfinite(adv).all() and np.isfinite(cov).all()):
                row[f"{label}_cost_over_var"] = float("nan")
                continue
            v = np.full(len(names), 1e9 / len(names))
            r = lq.liquidity_risk(v, adv, cov, 0.99, half_spread=0.0)
            row[f"{label}_cost_over_var"] = r.immediate_cost / r.var
            row[f"{label}_portfolio_vol"] = math.sqrt(float(v @ cov @ v)) / 1e9 * math.sqrt(252)
            row[f"{label}_adv_bn"] = float(adv.sum()) / 1e9
        rows.append(row)
    write("through_time.csv", rows)
    return rows


def part_c(dates, tick, P, V):
    rows = []
    for label, names in (("six large stocks", SIX), ("four thinner names", THIN), ("SPY", ["SPY"])):
        cols = [tick.index(x) for x in names]
        adv, cov = state(P, V, cols, last_good(P, V, cols))
        w = np.full(len(names), 1 / len(names))
        z = float(ndtri(0.99))
        var1 = z * math.sqrt(float(w @ cov @ w))
        sig = np.sqrt(np.diag(cov))
        for model, y in (("square root, Y=0.5", 0.5), ("square root, Y=1", 1.0), ("square root, Y=1.5", 1.5)):
            rows.append({"portfolio": label, "model": model, "size_10pct": lq.size_where_cost_reaches(w, adv, cov, 0.10, y=y)})
        # linear impact: cost = Y sigma (Q / ADV) Q, so cost / VaR grows like the size: size where it is 10%
        c1 = float((sig * w * w / adv).sum())
        rows.append({"portfolio": label, "model": "linear, Y=1", "size_10pct": 0.10 * var1 / c1})
    write("model_risk.csv", rows)
    return rows


def part_d(dates, tick, P, V):
    rows = []
    for label, names in (("six large stocks", SIX), ("four thinner names", THIN)):
        cols = [tick.index(x) for x in names]
        adv, cov = state(P, V, cols, last_good(P, V, cols))
        for size in (1e6, 1e8, 1e9, 1e10, 5e10):
            v = np.full(len(names), size / len(names))
            r = lq.liquidity_risk(v, adv, cov, 0.99)
            rows.append({"portfolio": label, "size": size, "var": r.var, "immediate_cost": r.immediate_cost,
                         "les_immediate": r.les_immediate, "best_participation": r.best_participation, "best_days": r.best_days,
                         "les_best": r.les_best, "saving": 1 - r.les_best / r.les_immediate, "cost_over_var": r.immediate_cost / r.var})
    write("how_fast.csv", rows)
    return rows


def part_e(dates, tick, P, V):
    am, model, names = [], [], []
    for j, name in enumerate(tick):
        t = last_good(P, V, [j])
        r = P[t - 251:t + 1, j][1:] / P[t - 251:t + 1, j][:-1] - 1
        dv = (P[t - 250:t + 1, j] * V[t - 250:t + 1, j])
        ok = np.isfinite(r) & np.isfinite(dv) & (dv > 0)
        if ok.sum() < 200:
            continue
        am.append(float(np.mean(np.abs(r[ok]) / dv[ok])))
        adv = lq.adv_from_history(P[:t + 1, j], V[:t + 1, j], 20)
        model.append(float(np.std(r[ok], ddof=1) / math.sqrt(adv)))
        names.append(name)
    rho = spearmanr(am, model).statistic
    rows = [{"holding": n, "amihud": a, "sigma_over_sqrt_adv": m} for n, a, m in zip(names, am, model)]
    write("amihud.csv", rows)
    return rho, len(names)


def main():
    os.makedirs(OUT, exist_ok=True)
    dates, tick, P, V = load()
    a = part_a(dates, tick, P, V)
    for r in a[:5] + a[-12:]:
        print({k: (f"{v:,.3g}" if isinstance(v, float) else v) for k, v in r.items()})
    b = part_b(dates, tick, P, V)
    for lab in ("six", "thin"):
        x = [(r["date"], r[f"{lab}_cost_over_var"]) for r in b if math.isfinite(r.get(f"{lab}_cost_over_var", float("nan")))]
        vals = np.array([v for _, v in x])
        print(lab, "median", np.median(vals), "max", max(x, key=lambda q: q[1]), "min", min(x, key=lambda q: q[1]))
        for y in ("2008-10", "2008-11", "2020-03", "2020-04", "2022-06"):
            print("  ", y, [round(v, 4) for d, v in x if d.startswith(y)])
    for r in part_c(dates, tick, P, V):
        print(r)
    for r in part_d(dates, tick, P, V):
        print({k: (f"{v:,.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    rho, n = part_e(dates, tick, P, V)
    print("Spearman rank correlation, Amihud vs sigma/sqrt(ADV):", rho, "over", n, "tickers")


if __name__ == "__main__":
    main()
