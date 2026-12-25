"""Phase 15: volatility and structure of a portfolio, for the app's charts and tables.

All on simple daily returns r_t = P_t / P_{t-1} - 1 with the given (daily-rebalanced) weights w, annualized with
sqrt(252) where stated. Risk-model numbers (VaR/ES, backtests) come from the engine; this module adds the
descriptive side:
  realized vol        std(r_p) sqrt(252) over the whole period and the last 20 / 60 / 250 days
  EWMA vol            RiskMetrics recursion (lambda = 0.94), today's value
  GARCH(1,1)          next-day and long-run vol, persistence alpha + beta and the half-life of a shock,
                      ln(0.5) / ln(alpha + beta) days
  risk contributions  RC_i = w_i (Sigma w)_i / sigma_p, which sum to sigma_p (Euler); shown as % of portfolio vol
  component VaR/ES    (Phase 21) each holding's part of the 1-day VaR and ES: parametric (normal) and historical
                      (its average loss on the tail days), last 250 days; they sum to the portfolio figure
  10-day VaR/ES       (Phase 21) four methods from qre.risk.horizon on the last 500 days (Experiment 26)
  diversification     DR = sum |w_i| sigma_i / sigma_p; 1 means no diversification benefit (with shorts, a hedge
                      also raises it)
  drawdown            1 - V_t / max_{s<=t} V_s on the value index V
  riding it out       (Phase 37) the 1-in-20 month (21 trading days; EWMA volatility x sqrt(21)), and from the longest
                      history available the share of overlapping 1, 6, 12 and 36-month holds that ended below their
                      start and how long the deepest fall took to happen and to recover (Experiment 42)
"""
import math

import numpy as np

from qre.risk import component as cr
from qre.risk import ewma as ew
from qre.risk import garch as gh
from qre.risk import horizon as hz
from qre.risk import var_es as ve

TRADING_DAYS = 252
ANN = math.sqrt(TRADING_DAYS)


def _vol(x):
    return float(np.std(x, ddof=1) * ANN) if len(x) > 1 else float("nan")


def rolling_vol(r, n):
    out = np.full(r.size, np.nan)
    if r.size >= n:
        c1 = np.concatenate([[0.0], np.cumsum(r)])
        c2 = np.concatenate([[0.0], np.cumsum(r * r)])
        s1, s2 = c1[n:] - c1[:-n], c2[n:] - c2[:-n]
        var = np.maximum((s2 - s1 * s1 / n) / (n - 1), 0.0)
        out[n - 1:] = np.sqrt(var) * ANN
    return out


def drawdown(value):
    peak = np.maximum.accumulate(value)
    return 1.0 - value / peak


HOLDS = ((21, "1 month"), (126, "6 months"), (252, "1 year"), (756, "3 years"))


def window_returns(value, h):
    """Compound return of every overlapping h-day window of a value index (len(value) - h windows)."""
    value = np.asarray(value, dtype=float)
    return value[h:] / value[:-h] - 1.0 if value.size > h else np.array([])


def ride_out(value, dates, long_value=None, long_dates=None, q=0.05, holds=HOLDS):
    """Phase 37: what holding on looks like.

    The 1-in-20 month is 1.645 x today's EWMA volatility (lambda 0.94) x sqrt(21), zero mean: in Experiment 42 it was
    exceeded in 5.0% of 11,023 later months (the overlapping 21-day quantile of the last 3 years, the obvious
    choice, in 6.6%, and in 15.7% in 2008, 2020 and 2022, against 8.1%). Holding periods and the deepest fall come
    from the longest history given (long_value, long_dates), because 3 years hold only about 3 separate years: the
    share of 1-year holds that ended down was closer to the next 5 years' share from the full history in 64% of
    583 cases. Overlapping windows share most of their days: "separate" says how many do not."""
    value = np.asarray(value, dtype=float)
    lv = np.asarray(long_value, dtype=float) if long_value is not None else value
    ld = list(long_dates) if long_dates is not None else list(dates)
    r = value[1:] / value[:-1] - 1.0
    m = window_returns(value, 21)
    out = {"month": None, "holds": [], "fall": None, "long_start": ld[0], "long_end": ld[-1],
           "long_years": round((lv.size - 1) / TRADING_DAYS, 1)}
    if m.size >= 100:
        z = 1.6448536269514722 if abs(q - 0.05) < 1e-12 else float(-_norm_ppf(q))
        ewma_now = float(ew.ewma_vol_path(r)[-1])
        k = int(np.argmin(m))
        out["month"] = {"q": q, "loss_q": z * ewma_now * math.sqrt(21), "hist_q": float(-np.quantile(m, q)),
                        "worst": float(-m[k]), "worst_start": dates[k], "worst_end": dates[k + 21],
                        "windows": int(m.size), "ewma_daily": ewma_now}
    for h, label in holds:
        x = window_returns(lv, h)
        if x.size < 21:
            continue
        out["holds"].append({"days": h, "label": label, "down_share": float((x < 0).mean()),
                             "median": float(np.median(x)), "worst": float(x.min()), "best": float(x.max()),
                             "windows": int(x.size), "separate": int(x.size // h) + 1})
    dd = drawdown(lv)
    t = int(np.argmax(dd))
    if dd[t] > 0:
        p = int(np.argmax(lv[:t + 1]))
        back = np.nonzero(lv[t:] >= lv[p])[0]
        rec = int(t + back[0]) if back.size else None
        out["fall"] = {"depth": float(dd[t]), "peak": ld[p], "trough": ld[t], "fall_days": t - p,
                       "recovered": ld[rec] if rec is not None else None,
                       "recover_days": (rec - t) if rec is not None else None,
                       "now_below_peak": float(dd[-1])}
    return out


def _norm_ppf(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def horizon_risk(rp, h=10, confidences=(0.99, 0.975), long_window=500, seed=0):
    """h-day VaR/ES of the portfolio's daily returns by the four methods of Experiment 26."""
    rp = np.asarray(rp, dtype=float)
    long = rp[-long_window:]
    short = rp[-250:]
    fit = gh.fit_garch(long)
    out = []
    for c in confidences:
        ewma_fhs = ew.fhs_var_es(short, c)
        rows = {"sqrt_time_fhs_ewma": (ewma_fhs[0] * math.sqrt(h), ewma_fhs[1] * math.sqrt(h)),
                "sqrt_time_historical": hz.sqrt_time(short, c, h),
                "garch_normal": hz.garch_normal(long, c, h, fit=fit),
                "fhs_garch": hz.fhs_garch(long, c, h, n_paths=10_000, seed=seed, fit=fit)}
        if long.size - h + 1 >= 100:
            rows["overlapping"] = hz.overlapping(long, c, h)
        for k, (var, es) in rows.items():
            out.append({"method": k, "confidence": c, "var": float(var), "es": float(es)})
    return {"horizon_days": h, "window_days": int(long.size), "rows": out}


def components(rets, w, window=250, confidences=(0.99, 0.975)):
    recent = rets[-window:]
    cov = np.cov(recent, rowvar=False, ddof=1).reshape(w.size, w.size)
    out = {}
    for c in confidences:
        p = cr.parametric_components(w, cov, c)
        hc = cr.historical_components(recent, w, c)
        out[str(c)] = {"parametric_var": p.var, "parametric_es": p.es, "historical_var": hc.var, "historical_es": hc.es,
                       "tail_days": hc.tail_days,
                       "assets": [{"parametric_var": float(p.component_var[j]), "parametric_es": float(p.component_es[j]),
                                   "historical_var": float(hc.component_var[j]),
                                   "historical_es": float(hc.component_es[j])} for j in range(w.size)]}
    return out


def long_value(dates, prices, weights):
    """The value index of a portfolio over a (longer) price history, daily rebalanced, for ride_out."""
    prices = np.asarray(prices, dtype=float)
    rp = ve.portfolio_returns(prices[1:] / prices[:-1] - 1.0, np.asarray(weights, dtype=float))
    return 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rp)]), list(dates)


def analyze(dates, tickers, prices, weights, window=250, long=None):
    prices = np.asarray(prices, dtype=float)
    w = np.asarray(weights, dtype=float)
    rets = prices[1:] / prices[:-1] - 1.0
    rp = ve.portfolio_returns(rets, w)
    rdates = list(dates[1:])
    value = 100.0 * np.concatenate([[1.0], np.cumprod(1.0 + rp)])
    dd = drawdown(value)
    trough = int(np.argmax(dd))
    peak = int(np.argmax(value[:trough + 1])) if trough > 0 else 0

    recent = rets[-window:]
    cov = np.cov(recent, rowvar=False, ddof=1).reshape(len(tickers), len(tickers))
    sig_p = ve.portfolio_vol(w, cov)
    rc = ve.risk_contributions(w, cov)
    asset_vol = np.sqrt(np.diag(cov))
    sd = np.where(asset_vol > 0, asset_vol, 1.0)
    corr = cov / np.outer(sd, sd)

    ewma_path = ew.ewma_vol_path(rp)
    g = gh.fit_garch(rp[-window:])
    h_next = gh.forecast_variance(g, rp[-window:])
    persistence = g.alpha + g.beta
    half_life = math.log(0.5) / math.log(persistence) if 0.0 < persistence < 1.0 else float("inf")

    order = np.argsort(rp)[:5]
    five = np.array([np.prod(1.0 + rp[i:i + 5]) - 1.0 for i in range(rp.size - 4)]) if rp.size >= 5 else np.array([0.0])
    k5 = int(np.argmin(five))
    return {
        "period": {"start": dates[0], "end": dates[-1], "days": len(rp)},
        "volatility": {
            "realized_full": _vol(rp), "realized_250": _vol(rp[-250:]), "realized_60": _vol(rp[-60:]),
            "realized_20": _vol(rp[-20:]), "ewma_now": float(ewma_path[-1] * ANN),
            "garch_next_day": float(math.sqrt(h_next) * ANN), "garch_long_run": float(math.sqrt(g.long_run_var) * ANN),
            "garch_alpha": g.alpha, "garch_beta": g.beta, "garch_persistence": persistence,
            "garch_half_life_days": half_life if math.isfinite(half_life) else None,
        },
        "returns": {
            "annualized_return": float(value[-1] / 100.0) ** (TRADING_DAYS / len(rp)) - 1.0,
            "mean_daily": float(rp.mean()), "skew": float(((rp - rp.mean()) ** 3).mean() / rp.std() ** 3),
            "excess_kurtosis": float(((rp - rp.mean()) ** 4).mean() / rp.var() ** 2 - 3.0),
            "max_drawdown": float(dd[trough]), "max_drawdown_peak": dates[peak], "max_drawdown_trough": dates[trough],
            "current_drawdown": float(dd[-1]),
            "worst_days": [{"date": rdates[i], "return": float(rp[i])} for i in order],
            "worst_week": {"start": rdates[k5], "return": float(five[k5])},
        },
        "assets": [{"ticker": t, "weight": float(w[j]), "vol": float(asset_vol[j] * ANN),
                    "risk_contribution": float(rc[j] / sig_p) if sig_p > 0 else 0.0}
                   for j, t in enumerate(tickers)],
        "portfolio_vol_250": float(sig_p * ANN),
        "diversification_ratio": float((np.abs(w) @ asset_vol) / sig_p) if sig_p > 0 else 1.0,
        "gross_exposure": float(np.abs(w).sum()), "short_exposure": float(-w[w < 0].sum()),
        "components": components(rets, w, window),
        "horizon": horizon_risk(rp),
        "ride_out": ride_out(value, list(dates), *(long or (None, None))),
        "correlation": corr.tolist(),
        "series": {
            "dates": list(dates), "value": value.tolist(), "drawdown": dd.tolist(),
            "return_dates": rdates, "returns": rp.tolist(),
            "vol20": _nan_to_none(rolling_vol(rp, 20)), "vol60": _nan_to_none(rolling_vol(rp, 60)),
            "ewma": (ewma_path[1:] * ANN).tolist(),        # value after each day = forecast for the next
        },
    }


def _nan_to_none(a):
    return [None if not math.isfinite(x) else float(x) for x in a]
