"""Experiment 46 (Phase 41): how well does an SVI surface fit real option chains, and does it matter for risk?

Data: the stored chains of SPY, QQQ and AAPL on 13 Nov 2026 (tools/fetch_data.py, Yahoo Finance; not in git) and
that day's Treasury yields. Every part uses the out-of-the-money mid quotes of qre/models/surface.py.
  A  fit:        per expiry, the mid implied vols against SVI (one shape per expiry), a flat vol per expiry (the
                 spread-weighted mean) and Heston (5 numbers for the whole surface, calibrated in C++ to 6 expiries)
  B  held out:   SVI fitted to every other strike, tested on the strikes in between, against linear interpolation of
                 the neighbours' implied vols; and (wings) fitted to the middle 70% of strikes by moneyness, tested on
                 the 15% on each side, against holding the outermost quoted vol flat
  C  arbitrage:  the same fits without the butterfly and calendar penalties
  D  risk:       a short 30-day SPY put 5% below the price, priced and risked with the surface's vol against the VIX
  E  C++:        the C++ SVI fit (cpp/include/qre/models/svi.hpp) on the same inputs: agreement and speed
Run from the repo root after building surface_fit:  python3 cpp/experiments/vol-surface/surface_experiment.py BUILD_DIR
"""
import csv
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.models import surface as sf  # noqa: E402
from qre.risk import options as op  # noqa: E402
from qre.risk.ewma import ewma_vol_path  # noqa: E402

OUT = os.path.join(HERE, "results")
TICKERS = ("SPY", "QQQ", "AAPL")


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def chain(t):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "options", f"{t}_chain.csv"))))
    spot, asof = float(rows[0]["spot"]), rows[0]["asof"]
    curve = sf.treasury_curve(os.path.join(ROOT, "data", "rates", "treasury_par_yields.csv"), asof)
    return rows, spot, asof, curve


def heston_quotes(slices, n_exp=6, per=12):
    """Call-equivalent quotes for the Heston calibration: 6 expiries spread over the curve, 12 strikes each."""
    idx = np.unique(np.linspace(0, len(slices) - 1, n_exp).round().astype(int))
    q = []
    for i in idx:
        sl = slices[i]
        keep = np.unique(np.linspace(0, sl.k.size - 1, per).round().astype(int))
        for j in keep:
            K, iv = sl.strike[j], sl.iv[j]
            price = sl.D * sf.black(sl.F, K, iv, sl.T, True)
            d1 = (math.log(sl.F / K) + 0.5 * iv * iv * sl.T) / (iv * math.sqrt(sl.T))
            vega = sl.D * sl.F * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * math.sqrt(sl.T)
            q.append((K, sl.T, sl.F, sl.D, price, vega, i, j))
    return q


def heston_vol(p, K, T, F, D):
    from qre.models.heston import heston_price
    price = heston_price(p, F * D, K, -math.log(D) / T, T)
    v = sf.black_vol(price / D, F, K, T, True)
    return v


def main():
    build = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build")
    os.makedirs(OUT, exist_ok=True)
    fit_rows, held, arb, cpp_rows, heston_rows = [], [], [], [], []
    for t in TICKERS:
        rows, spot, asof, curve = chain(t)
        t0 = time.perf_counter()
        surf, stats, slices = sf.fit_surface(t, rows, spot, asof, curve=curve)
        py_secs = time.perf_counter() - t0
        free, _, _ = sf.fit_surface(t, rows, spot, asof, curve=curve, arbitrage=False)
        # A: SVI and flat per expiry
        for sl, p in zip(slices, surf.svi):
            wt = sf.slice_weights(sl)
            model = np.sqrt(np.maximum(p.w(sl.k), 1e-12) / sl.T)
            flat = np.average(sl.iv, weights=wt * sl.iv ** 2)       # back to vol-space weights
            for name, m in (("svi", model), ("flat", np.full_like(sl.iv, flat))):
                inside = (m >= sl.iv_bid - 1e-9) & (m <= sl.iv_ask + 1e-9)
                fit_rows.append({"ticker": t, "expiry": sl.expiry, "days": round(sl.T * 365), "quotes": sl.k.size, "model": name,
                                 "rmse_vol_pts": 100 * float(np.sqrt(np.mean((m - sl.iv) ** 2))),
                                 "max_vol_pts": 100 * float(np.abs(m - sl.iv).max()), "inside_spread": float(inside.mean()),
                                 "median_half_spread_pts": 50 * float(np.median(sl.iv_ask - np.maximum(sl.iv_bid, 0)))})
        # B: every other strike
        for sl in slices:
            if sl.k.size < 12:
                continue
            tr, te = np.arange(0, sl.k.size, 2), np.arange(1, sl.k.size - 1, 2)
            wt = sf.slice_weights(sl)
            p, _ = sf.fit_svi(sl.k[tr], sl.iv[tr] ** 2 * sl.T, wt[tr])
            svi_iv = np.sqrt(np.maximum(p.w(sl.k[te]), 1e-12) / sl.T)
            lin_iv = np.interp(sl.k[te], sl.k[tr], sl.iv[tr])
            for name, m in (("svi", svi_iv), ("linear", lin_iv)):
                held.append({"ticker": t, "expiry": sl.expiry, "days": round(sl.T * 365), "model": name, "test_quotes": te.size,
                             "rmse_vol_pts": 100 * float(np.sqrt(np.mean((m - sl.iv[te]) ** 2))),
                             "inside_spread": float(((m >= sl.iv_bid[te] - 1e-9) & (m <= sl.iv_ask[te] + 1e-9)).mean())})
        # C: arbitrage with and without the penalties
        for name, s_ in (("penalized", surf), ("free", free)):
            c = sf.check(s_)
            arb.append({"ticker": t, "fit": name, "slices": len(s_.svi), **c,
                        "worst_calendar_vol_pts": worst_calendar(s_)})
        # E: the C++ fit on the same inputs
        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "slices.csv")
            with open(sp, "w") as fh:
                fh.write("slice,T,k,w,weight\n")
                for i, sl in enumerate(slices):
                    wt = sf.slice_weights(sl)
                    for kk, ww, wi in zip(sl.k, sl.iv ** 2 * sl.T, wt):
                        fh.write(f"{i},{float(sl.T)!r},{float(kk)!r},{float(ww)!r},{float(wi)!r}\n")
            qp = os.path.join(tmp, "quotes.csv")
            hq = heston_quotes(slices)
            with open(qp, "w") as fh:
                fh.write("strike,T,forward,discount,price,vega\n")
                for q in hq:
                    fh.write(",".join(repr(float(x)) for x in q[:6]) + "\n")
            out_svi, out_h = os.path.join(tmp, "svi.csv"), os.path.join(tmp, "heston.csv")
            r = subprocess.run([os.path.join(build, "experiments", "surface_fit"), sp, out_svi, qp, out_h], capture_output=True, text=True, check=True)
            print(t, r.stdout.strip(), flush=True)
            cpp = list(csv.DictReader(open(out_svi)))
            hres = list(csv.DictReader(open(out_h)))[0]
        diffs, ms = [], 0.0
        for sl, p, c in zip(slices, surf.svi, cpp):
            q = sf.SVI(*(float(c[x]) for x in ("a", "b", "rho", "m", "s")))
            diffs.append(100 * float(np.abs(np.sqrt(q.w(sl.k) / sl.T) - np.sqrt(p.w(sl.k) / sl.T)).max()))
            ms += float(c["ms"])
        cpp_rows.append({"ticker": t, "slices": len(slices), "max_vol_diff_pts": max(diffs), "median_vol_diff_pts": float(np.median(diffs)),
                         "python_seconds": py_secs, "cpp_ms": ms, "speedup": py_secs * 1000 / ms})
        # Heston on all quotes of the six expiries it saw
        from qre.models.heston import HestonParams
        hp = HestonParams(*(float(hres[x]) for x in ("kappa", "theta", "sigma", "rho", "v0")))
        errs_h, errs_s = [], []
        for q in hq:
            sl, j = slices[q[6]], q[7]
            v = heston_vol(hp, sl.strike[j], sl.T, sl.F, sl.D)
            if v is not None:
                errs_h.append(v - sl.iv[j])
            errs_s.append(math.sqrt(surf.svi[q[6]].w(sl.k[j]) / sl.T) - sl.iv[j])
        heston_rows.append({"ticker": t, "quotes": len(hq), "kappa": hp.kappa, "theta": hp.theta, "sigma": hp.sigma, "rho": hp.rho,
                            "v0": hp.v0, "feller": int(hres["feller"]), "heston_rmse_vol_pts": 100 * float(np.sqrt(np.mean(np.square(errs_h)))),
                            "svi_rmse_vol_pts_same_quotes": 100 * float(np.sqrt(np.mean(np.square(errs_s)))), "calibration_ms": float(hres["ms"])})
        print(heston_rows[-1], flush=True)
    write("fit.csv", fit_rows)
    write("held_out.csv", held)
    write("arbitrage.csv", arb)
    write("cpp_vs_python.csv", cpp_rows)
    write("heston.csv", heston_rows)
    summary = []
    for t in TICKERS:
        for m in ("svi", "flat"):
            x = [r for r in fit_rows if r["ticker"] == t and r["model"] == m]
            summary.append({"ticker": t, "part": "A fit", "model": m, "median_rmse_vol_pts": float(np.median([r["rmse_vol_pts"] for r in x])),
                            "inside_spread": float(np.average([r["inside_spread"] for r in x], weights=[r["quotes"] for r in x]))})
        for m in ("svi", "linear"):
            x = [r for r in held if r["ticker"] == t and r["model"] == m]
            summary.append({"ticker": t, "part": "B held out", "model": m, "median_rmse_vol_pts": float(np.median([r["rmse_vol_pts"] for r in x])),
                            "inside_spread": float(np.average([r["inside_spread"] for r in x], weights=[r["test_quotes"] for r in x]))})
    write("summary.csv", summary)
    for r in summary + arb + cpp_rows:
        print(r)
    part_wings()
    part_d()


def part_wings():
    rows = []
    for t in TICKERS:
        rows_, spot, asof, curve = chain(t)
        slices = sf.slices_from_chain(rows_, spot, asof, curve=curve)
        for sl in slices:
            n = sl.k.size
            if n < 20:
                continue
            lo, hi = int(0.15 * n), n - int(0.15 * n)
            tr = np.arange(lo, hi)
            te = np.r_[np.arange(0, lo), np.arange(hi, n)]
            wt = sf.slice_weights(sl)
            p, _ = sf.fit_svi(sl.k[tr], sl.iv[tr] ** 2 * sl.T, wt[tr])
            svi_iv = np.sqrt(np.maximum(p.w(sl.k[te]), 1e-12) / sl.T)
            flat_iv = np.interp(sl.k[te], sl.k[tr], sl.iv[tr])        # np.interp holds the end values flat outside
            for name, m in (("svi", svi_iv), ("flat ends", flat_iv)):
                rows.append({"ticker": t, "expiry": sl.expiry, "days": round(sl.T * 365), "model": name, "test_quotes": te.size,
                             "rmse_vol_pts": 100 * float(np.sqrt(np.mean((m - sl.iv[te]) ** 2)))})
    write("wings.csv", rows)
    for t in TICKERS:
        for m in ("svi", "flat ends"):
            x = [r["rmse_vol_pts"] for r in rows if r["ticker"] == t and r["model"] == m]
            print(t, m, "median", float(np.median(x)), "slices", len(x))


def worst_calendar(s):
    worst = 0.0
    grids = [np.linspace(lo, hi, 41) for lo, hi in s.k_range]
    for i in range(len(s.svi) - 1):
        g = grids[i + 1]
        short = np.clip(s.svi[i].w(g) - s.svi[i + 1].w(g), 0, None)
        if short.max() > 0:
            T = s.T[i + 1]
            worst = max(worst, 100 * float((np.sqrt(s.svi[i].w(g) / T) - np.sqrt(np.maximum(s.svi[i + 1].w(g), 1e-12) / T)).max()))
    return worst


def part_d():
    """Short 100 SPY puts, 30 days, 5% below the price, on 13 Nov 2026: priced at the surface's vol and at the VIX,
    then risked by full revaluation under the last 250 days' moves (filtered to today's volatility) and VIX changes."""
    rows, spot, asof, curve = chain("SPY")
    surf, _, _ = sf.fit_surface("SPY", rows, spot, asof, curve=curve)
    with open(os.path.join(ROOT, "data", "market_data", "long_history_close.csv")) as f:
        lh = list(csv.reader(f))
    head = lh[0]
    i_spy, i_vix = head.index("SPY"), head.index("^VIX")
    hist = [(r[0], float(r[i_spy]), float(r[i_vix])) for r in lh[1:] if r[0] <= asof and r[i_spy] and r[i_vix]]
    spy = np.array([h[1] for h in hist])
    vix = np.array([h[2] for h in hist])
    vix_now = vix[-1] / 100
    logr = np.diff(np.log(spy))
    path = ewma_vol_path(logr, 0.94)
    R = (logr[-250:] / path[-251:-1] * path[-1]).reshape(-1, 1)
    vr = vix[-250:] / vix[-251:-1]
    T = 30 / 365
    out = []
    for label, vol in (("VIX (flat)", vix_now), ("surface", float(surf.vol(0.95 * spot, T)))):
        book = [op.Position(0, "put", -100, 0.95 * spot, T, vol)]
        price = op.book_value(book, np.array([spot]), 0.0) / -100
        res = op.option_var_es(book, np.array([spot]), 0.0, 0.99, np.array([[path[-1] ** 2]]), R, vr, 1, n_mc=0)
        out.append({"implied_vol": label, "vol": float(vol), "put_price": float(price), "premium_received": float(100 * price),
                    "var_99": res["hist_full_vol"]["var"], "es_99": res["hist_full_vol"]["es"]})
        print(out[-1])
    out.append({"implied_vol": "surface ATM 30 days", "vol": float(surf.vol(surf.forward(T), T)), "put_price": 0, "premium_received": 0, "var_99": 0, "es_99": 0})
    write("risk.csv", out)


if __name__ == "__main__":
    if "--wings" in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        part_wings()
    else:
        main()
