"""Phase 35 reference: do the holdings fall together? Dependence on ordinary days and on bad days.

For each pair of holdings, over the analysis window:
    corr_all      Pearson correlation of daily returns, every day
    corr_calm     the same on calm days: the portfolio's volatility over the 21 days before at or below its median
    corr_stress   the same on turbulent days: that volatility at or above its 80th percentile
    tau           Kendall's tau-b (rank correlation, ties counted as in scipy.stats.kendalltau)
    lambda_q      empirical lower-tail dependence at q = 5% and 10%: with pseudo-observations u = rank / (n + 1)
                  (average ranks for ties), C_n(q, q) / q, the share of a holding's worst q-days on which the other
                  also had one of its worst q-days. Independence gives q; a Gaussian dependence gives less than the
                  correlation suggests in the far tail, falling to 0 as q -> 0; a t-dependence stays above 0.
and for the portfolio, the |w_i w_j|-weighted averages of each.

Days are split by how rough the recent past was, not by the day's own return: picking the portfolio's worst days and
then measuring correlation among them squeezes the range of returns and pulls the correlation towards zero (the
first version did that, and found "bad-day" correlations below the everyday ones; Experiment 40). The window ends the
day before, so a day's own returns never decide its group (with the day inside, unrelated holdings showed a bad-day
correlation of 0.2). The first 21 days, which have no full window, are in neither group.
Matches cpp/include/qre/risk/dependence.hpp.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, rankdata

QS = (0.05, 0.10)


@dataclass
class Dependence:
    pairs: list          # dicts: a, b, corr_all, corr_calm, corr_stress, tau, lambda_05, lambda_10
    avg: dict            # weighted averages of the same keys
    stress_days: int
    calm_days: int
    threshold: float     # the 80th percentile of the portfolio's trailing 21-day volatility (daily)


def _corr(x, y):
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt((xc @ xc) * (yc @ yc))
    return float(xc @ yc / den) if den > 0 else 0.0


def _quantile(x, q):
    """Linear interpolation between order statistics (numpy's default), written out to match the C++."""
    s = np.sort(x)
    h = (len(s) - 1) * q
    lo = int(np.floor(h))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (h - lo) * (s[hi] - s[lo]))


def analyze(returns, weights, tickers):
    R = np.asarray(returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    T, N = R.shape
    if N < 2:
        raise ValueError("need at least two holdings")
    if T < 100 or not np.all(np.isfinite(R)):
        raise ValueError("need at least 100 finite days")
    port = R @ w
    vol = np.full(T, np.nan)
    for t in range(21, T):
        vol[t] = port[t - 21:t].std(ddof=1)
    v = vol[21:]
    hi, mid = _quantile(v, 0.80), _quantile(v, 0.50)
    stress = np.zeros(T, dtype=bool)
    calm = np.zeros(T, dtype=bool)
    stress[21:] = v >= hi
    calm[21:] = v <= mid
    lo = hi
    U = np.column_stack([rankdata(R[:, j]) / (T + 1) for j in range(N)])
    pairs = []
    keys = ["corr_all", "corr_calm", "corr_stress", "tau", "lambda_05", "lambda_10"]
    acc = {k: 0.0 for k in keys}
    wsum = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            x, y = R[:, i], R[:, j]
            p = {"a": tickers[i], "b": tickers[j], "corr_all": _corr(x, y), "corr_calm": _corr(x[calm], y[calm]),
                 "corr_stress": _corr(x[stress], y[stress]), "tau": float(kendalltau(x, y).statistic)}
            for q in QS:
                p[f"lambda_{int(round(q * 100)):02d}"] = float(np.sum((U[:, i] <= q) & (U[:, j] <= q))) / (T * q)
            pairs.append(p)
            ww = abs(w[i] * w[j])
            wsum += ww
            for k in keys:
                acc[k] += ww * p[k]
    avg = {k: (acc[k] / wsum if wsum > 0 else 0.0) for k in keys}
    return Dependence(pairs=pairs, avg=avg, stress_days=int(stress.sum()), calm_days=int(calm.sum()), threshold=lo)
