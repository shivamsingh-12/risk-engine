"""Experiment 45, parts A and C (Phase 40): are AAD's tail sensitivities right, and do they hedge the bad days better?

Part A, accuracy. 200 random option books on SPY, QQQ, AAPL, XLF and TLT (shares, calls and puts), each valued on a
random date from 2010 to 2026 with that day's last 250 daily moves and the VIX's relative changes as scenarios
(the options tab's full-revaluation method). AAD's ES gradient (qre.risk.tail_greeks) against central differences
with relative bumps from 1e-1 to 1e-9: the relative error of each, and how often a bump moved the tail set.
Part C, hedging. Every trading day from 2008 to 2026: sell one 30-day put on SPY 5% below the price (implied vol
= the VIX), hedge with SPY shares, hold for one day, then reprice with the next close and VIX. Hedges:
  none           the put alone
  delta          Black-Scholes delta: buy -delta shares
  ES-optimal     the share count that minimizes the book's 1-day 99% ES under the last 250 days' moves (filtered to
                 today's volatility) and VIX changes; ES is convex in the count, and its derivative there is AAD's
                 es_qty, so a bisection on that derivative finds it
Realized daily P&L per strategy over 4,700 days: its 99% and 97.5% ES, standard deviation and worst day.
Run from the repo root:  python3 cpp/experiments/tail-greeks/tail_greeks_experiment.py   (a few minutes)"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.risk import options as op  # noqa: E402
from qre.risk import tail_greeks as tg  # noqa: E402
from qre.risk.ewma import ewma_vol_path  # noqa: E402
from qre.risk.var_es import var_es_from_losses  # noqa: E402

OUT = os.path.join(HERE, "results")
TICK = ["SPY", "QQQ", "AAPL", "XLF", "TLT"]


def load():
    with open(os.path.join(ROOT, "data", "market_data", "long_history_close.csv")) as f:
        rows = list(csv.reader(f))
    head = rows[0]
    cols = [head.index(t) for t in TICK + ["^VIX"]]
    dates, px = [], []
    for r in rows[1:]:
        try:
            v = [float(r[c]) for c in cols]
        except ValueError:
            continue
        dates.append(r[0]); px.append(v)
    px = np.array(px)
    return dates, px[:, :-1], px[:, -1]


def part_a(dates, P, vix):
    rng = np.random.default_rng(45)
    logr = np.diff(np.log(P), axis=0)
    vrel = vix[1:] / vix[:-1]
    start = next(i for i, d in enumerate(dates) if d >= "2010-01-01")
    rows = []
    bumps = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9]
    for b in range(200):
        t = int(rng.integers(max(start, 251), len(dates) - 1))
        spots = P[t]
        R = logr[t - 250:t]
        vr = vrel[t - 250:t]
        book = []
        for k in range(int(rng.integers(2, 13))):
            j = int(rng.integers(0, 5))
            if rng.random() < 0.25:
                book.append(op.Position(j, "stock", float(rng.choice([-1, 1]) * rng.integers(10, 200))))
            else:
                book.append(op.Position(j, str(rng.choice(["call", "put"])), float(rng.choice([-1, 1]) * 100 * rng.integers(1, 6)),
                                        float(spots[j] * rng.uniform(0.85, 1.15)), float(rng.uniform(7, 365)) / 365,
                                        float(vix[t] / 100 * rng.uniform(0.7, 1.6))))
        c = float(rng.choice([0.95, 0.975, 0.99]))
        a = tg.tail_greeks(book, spots, 0.0, R, c, vr)
        base_tail = set(np.nonzero(-op.pnl_full(book, spots, 0.0, R, vr) >= a.var)[0])
        for h in bumps:
            errs, moved = [], 0
            for j in range(5):
                if not any(p.underlying == j for p in book):
                    continue
                for sgn_spots in (1, -1):
                    s = spots.copy(); s[j] *= 1 + sgn_spots * h
                    L = -op.pnl_full(book, s, 0.0, R, vr)
                    moved += set(np.nonzero(L >= var_es_from_losses(L, c)[0])[0]) != base_tail
                up, dn = spots.copy(), spots.copy()
                up[j] *= 1 + h; dn[j] *= 1 - h
                fd = (var_es_from_losses(-op.pnl_full(book, up, 0.0, R, vr), c)[1]
                      - var_es_from_losses(-op.pnl_full(book, dn, 0.0, R, vr), c)[1]) / (2 * h * spots[j])
                scale = max(abs(a.es_spot[j]), 1e-3 * a.es / spots[j])
                errs.append(abs(fd - a.es_spot[j]) / scale)
            rows.append({"book": b, "date": dates[t], "positions": len(book), "confidence": c, "bump": h,
                         "max_rel_error": max(errs), "tail_set_moved": moved})
    with open(os.path.join(OUT, "accuracy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for h in bumps:
        e = np.array([r["max_rel_error"] for r in rows if r["bump"] == h])
        mv = np.array([r["tail_set_moved"] for r in rows if r["bump"] == h])
        summary.append({"bump": h, "median_error": float(np.median(e)), "p90_error": float(np.quantile(e, 0.9)),
                        "share_over_1pct": float((e > 0.01).mean()), "books_where_tail_moved": float((mv > 0).mean())})
        print(summary[-1], flush=True)
    with open(os.path.join(OUT, "accuracy_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)


def es_optimal_shares(put, spots, R, vr, c, lo=-5000.0, hi=5000.0):
    """Minimize ES over the share count h of a [put, h shares] book: bisection on d ES / d h (AAD's es_qty)."""
    def slope(h):
        book = [put, op.Position(0, "stock", h)]
        return tg.tail_greeks(book, spots, 0.0, R, c, vr).es_qty[1]
    a, b = slope(lo), slope(hi)
    if a > 0 or b < 0:
        return lo if a > 0 else hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if slope(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 0.5:
            break
    return 0.5 * (lo + hi)


def part_c(dates, P, vix):
    spy = P[:, 0]
    logr = np.diff(np.log(spy))
    vrel = vix[1:] / vix[:-1]
    path = ewma_vol_path(logr, 0.94)
    start = next(i for i, d in enumerate(dates) if d >= "2008-01-01")
    out = {"none": [], "delta": [], "es_optimal": []}
    shares = {"delta": [], "es_optimal": []}
    for t in range(max(start, 252), len(dates) - 1):
        s, v = spy[t], vix[t] / 100
        put = op.Position(0, "put", -100.0, 0.95 * s, 30 / 365, v)
        R = logr[t - 250:t].reshape(-1, 1)
        filt = R / path[t - 250:t].reshape(-1, 1) * path[t]
        vr = vrel[t - 250:t]
        d, _, _, _ = op.bs_greeks(s, put.strike, 0.0, v, put.expiry, "put")
        h_delta = -put.quantity * d
        h_es = es_optimal_shares(put, np.array([s]), filt, vr, 0.99)
        # one day later: new price, new VIX, one day less
        s1, v1 = spy[t + 1], vix[t + 1] / 100
        dput = put.quantity * (op.bs_price(s1, put.strike, 0.0, v1, put.expiry - 1 / 252, "put")
                               - op.bs_price(s, put.strike, 0.0, v, put.expiry, "put"))
        out["none"].append(float(dput))
        out["delta"].append(float(dput + h_delta * (s1 - s)))
        out["es_optimal"].append(float(dput + h_es * (s1 - s)))
        shares["delta"].append(h_delta); shares["es_optimal"].append(h_es)
    rows = []
    for k, pnl in out.items():
        x = np.array(pnl)
        v99, e99 = var_es_from_losses(-x, 0.99)
        v975, e975 = var_es_from_losses(-x, 0.975)
        rows.append({"hedge": k, "days": len(x), "es_99": e99, "es_975": e975, "var_99": v99, "std": float(x.std(ddof=1)),
                     "worst_day": float(-x.min()), "mean": float(x.mean()),
                     "mean_shares": float(np.mean(shares[k])) if k in shares else 0.0})
        print(rows[-1], flush=True)
    # the same, split by period
    with open(os.path.join(OUT, "hedging.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    days = [dates[t] for t in range(max(start, 252), len(dates) - 1)]
    yrs = []
    for y in sorted(set(d[:4] for d in days)):
        idx = [i for i, d in enumerate(days) if d[:4] == y]
        row = {"year": y}
        for k in out:
            x = np.array(out[k])[idx]
            row[f"es_975_{k}"] = var_es_from_losses(-x, 0.975)[1]
        yrs.append(row)
    with open(os.path.join(OUT, "hedging_by_year.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(yrs[0])); w.writeheader(); w.writerows(yrs)
    better = sum(r["es_975_es_optimal"] < r["es_975_delta"] for r in yrs)
    print(f"ES-optimal beat delta in {better} of {len(yrs)} years (97.5% ES)")


def main():
    os.makedirs(OUT, exist_ok=True)
    dates, P, vix = load()
    part_a(dates, P, vix)
    part_c(dates, P, vix)


if __name__ == "__main__":
    main()
