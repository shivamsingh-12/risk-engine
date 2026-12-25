"""Experiment 42 (Phase 37): can a portfolio's history say what a bad month, and holding on, look like?

Part A, the 1-in-20 month. At every month end from 2008 to 2026, for 40 single holdings and the five sample
portfolios, estimate the loss over the next 21 trading days that is exceeded 1 time in 20, five ways, on the
trailing window; then count how often the next 21 days lost more.
  overlap-3y   the app: 5% quantile of the overlapping 21-day compound returns, last 3 years
  overlap-10y  the same on the last 10 years
  sqrt-time    sqrt(21) x the 5% one-day historical VaR, last 3 years
  normal       21-day normal with the daily mean and sd x sqrt(21), last 3 years
  bootstrap    20,000 sums of 21 days drawn independently from the last 3 years
  ewma-normal  1.645 x today's EWMA volatility (lambda 0.94) x sqrt(21), zero mean
  fhs-sqrt     the 5% quantile of the 3-year standardized days x today's EWMA volatility x sqrt(21)
Part B, the share of 1-year holds that ended down. At each year end 2009..2021, the share from the trailing 3 years
and from all the history since 2005, against the share in the following 5 years.
Run:  python3 experiments/riding-it-out/ride_experiment.py   (about a minute)"""
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.web.demo import EXAMPLES  # noqa: E402

M, Q = 21, 0.05


def load():
    with open(os.path.join(ROOT, "data", "market_data", "long_history_close.csv")) as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    dates = [r[0] for r in body]
    px = np.array([[float(x) if x else np.nan for x in r[1:]] for r in body])
    return dates, head[1:], px


def series(dates, names, px):
    out = {}
    for j, n in enumerate(names):
        if n.startswith("^") or n in ("PARA", "WBD", "USO"):
            continue
        out[n] = px[:, j]
    for e in EXAMPLES:
        t = [x for x, _ in e["holdings"]]
        w = np.array([float(x) for _, x in e["holdings"]])
        w = w / np.abs(w).sum() if w.min() < 0 else w / w.sum()
        cols = np.array([px[:, names.index(x)] for x in t]).T
        r = cols[1:] / cols[:-1] - 1
        ok = ~np.isnan(r).any(axis=1)
        rp = np.where(ok, r @ w, np.nan)
        v = np.full(px.shape[0], np.nan)
        first = int(np.argmax(ok)) + 1
        v[first - 1] = 100.0
        for i in range(first, px.shape[0]):
            v[i] = v[i - 1] * (1 + rp[i - 1]) if not math.isnan(rp[i - 1]) else v[i - 1]
        out["portfolio: " + e["name"]] = v
    return out


def estimates(v_hist, rng):
    v3 = v_hist[-(3 * 252 + 1):]
    r3 = v3[1:] / v3[:-1] - 1
    m3 = v3[M:] / v3[:-M] - 1
    v10 = v_hist[-(10 * 252 + 1):]
    m10 = v10[M:] / v10[:-M] - 1
    boot = np.prod(1 + rng.choice(r3, size=(20000, M)), axis=1) - 1
    mu, sd = r3.mean(), r3.std(ddof=1)
    lam, var = 0.94, r3[:60].var()
    for x in r3:
        var = lam * var + (1 - lam) * x * x
    z = (r3 - r3.mean()) / sd
    return {"ewma-normal": 1.6448536269514722 * math.sqrt(var * M),
            "fhs-sqrt": -np.quantile(z, Q) * math.sqrt(var * M),
            "overlap-3y": -np.quantile(m3, Q),
            "overlap-10y": -np.quantile(m10, Q) if v_hist.size >= 10 * 252 + 1 else np.nan,
            "sqrt-time": -np.quantile(r3, Q) * math.sqrt(M),
            "normal": -(M * mu - 1.6448536269514722 * sd * math.sqrt(M)),
            "bootstrap": -np.quantile(boot, Q)}


def part_a(dates, ser):
    rng = np.random.default_rng(42)
    ends = [i for i in range(1, len(dates)) if dates[i][:7] != dates[i - 1][:7] and dates[i] >= "2008-01"]
    ends = [i - 1 for i in ends]
    meth = ["ewma-normal", "fhs-sqrt", "overlap-3y", "overlap-10y", "sqrt-time", "normal", "bootstrap"]
    tally = {k: [0, 0] for k in meth}
    port = {k: [0, 0] for k in meth}
    crisis = {k: [0, 0] for k in meth}
    for name, v in ser.items():
        for i in ends:
            if i + M >= v.size:
                continue
            hist = v[:i + 1]
            hist = hist[~np.isnan(hist)]
            if hist.size < 3 * 252 + 1 or np.isnan(v[i + M]) or np.isnan(v[i]):
                continue
            est = estimates(hist, rng)
            loss = -(v[i + M] / v[i] - 1)
            for k in meth:
                if math.isnan(est[k]):
                    continue
                b = loss > est[k]
                tally[k][0] += b; tally[k][1] += 1
                if name.startswith("portfolio"):
                    port[k][0] += b; port[k][1] += 1
                if dates[i][:4] in ("2008", "2020", "2022"):
                    crisis[k][0] += b; crisis[k][1] += 1
    rows = []
    for k in meth:
        n, x = tally[k][1], tally[k][0]
        p = x / n
        lr = -2 * ((n - x) * math.log((1 - Q) / (1 - p)) + x * math.log(Q / p)) if 0 < p < 1 else float("nan")
        rows.append({"method": k, "windows": n, "breaches": x, "rate": round(p, 4),
                     "portfolios_rate": round(port[k][0] / port[k][1], 4), "portfolio_windows": port[k][1],
                     "crisis_years_rate": round(crisis[k][0] / crisis[k][1], 4), "kupiec_lr": round(lr, 1)})
    return rows


def part_b(dates, ser):
    yr_ends = [i - 1 for i in range(1, len(dates)) if dates[i][:4] != dates[i - 1][:4] and "2010" <= dates[i][:4] <= "2022"]
    rows = []
    for name, v in ser.items():
        for i in yr_ends:
            if i + 5 * 252 >= v.size:
                continue
            hist = v[:i + 1]
            hist = hist[~np.isnan(hist)]
            if hist.size < 3 * 252 + 1:
                continue
            f = v[i:i + 5 * 252 + 1]
            if np.isnan(f).any():
                continue
            y3 = hist[-(3 * 252 + 1):]
            s3 = float(((y3[252:] / y3[:-252]) < 1).mean())
            sall = float(((hist[252:] / hist[:-252]) < 1).mean())
            fut = float(((f[252:] / f[:-252]) < 1).mean())
            rows.append({"series": name, "date": dates[i], "share_3y": s3, "share_all": sall, "share_next5y": fut,
                         "years_all": round(hist.size / 252, 1)})
    return rows


def main():
    dates, names, px = load()
    ser = series(dates, names, px)
    a = part_a(dates, ser)
    with open(os.path.join(HERE, "results", "bad_month.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0])); w.writeheader(); w.writerows(a)
    for r in a:
        print(r)
    b = part_b(dates, ser)
    with open(os.path.join(HERE, "results", "year_down.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b[0])); w.writeheader(); w.writerows(b)
    e3 = np.array([abs(r["share_3y"] - r["share_next5y"]) for r in b])
    ea = np.array([abs(r["share_all"] - r["share_next5y"]) for r in b])
    s3 = np.array([r["share_3y"] for r in b])
    summary = {"cases": len(b), "mae_3y": round(float(e3.mean()), 3), "mae_all": round(float(ea.mean()), 3),
               "all_closer_share": round(float((ea < e3).mean()), 3),
               "share_3y_zero_or_one": round(float(((s3 == 0) | (s3 == 1)).mean()), 3),
               "median_years_all": float(np.median([r["years_all"] for r in b]))}
    print(summary)
    with open(os.path.join(HERE, "results", "year_down_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary)); w.writeheader(); w.writerow(summary)


if __name__ == "__main__":
    main()
