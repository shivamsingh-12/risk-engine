"""Phase 25: options in the app. The portfolio's shares plus the options a visitor adds, valued by Black-Scholes and
measured by the seven methods of qre.risk.options (Experiment 30 compares them over 2007 to 2026).

Implied volatility: what the visitor enters; otherwise, for SPY, QQQ and AAPL, the implied-volatility surface fitted
to their option chains (Phase 41, data/surfaces), with its smile kept and its level moved to today's (by the VIX for
SPY, by the EWMA volatility otherwise); otherwise the underlying's EWMA volatility, or the VIX for SPY.
"""
import json
import math
import os

import numpy as np

from qre.risk import options as op
from qre.risk import tail_greeks
from qre.risk.ewma import ewma_covariance, ewma_vol_path

WINDOW = 250
LAMBDA = 0.94
MAX_OPTIONS = 8
MOVES = [x / 100 for x in range(-20, 21, 2)]                  # payoff chart: every underlying moves by this much
VOL_SHIFTS = [-0.05, 0.0, 0.10]                                # ... with implied volatility 5 points lower, same, 10 higher
METHODS = [  # key, label, what it misses
    ("delta_normal", "Delta-normal", "treats each option as its delta in shares; misses curvature and volatility"),
    ("delta_gamma_cf", "Delta-gamma (Cornish-Fisher)", "adds curvature; misses volatility and very large moves"),
    ("hist_delta_gamma", "Historical, delta-gamma", "past 250 days' moves, curvature by approximation"),
    ("hist_full", "Historical, full repricing", "past 250 days' moves, every option repriced; volatility held fixed"),
    ("hist_full_vol", "Historical, full repricing with volatility moves", "also moves implied volatility as the VIX moved"),
    ("fhs_full_vol", "Filtered historical, full repricing with volatility moves", "the same, with past moves rescaled to today's volatility"),
    ("mc_full", "Monte Carlo, full repricing", "10,000 normal scenarios from EWMA covariance; volatility held fixed"),
]


class OptionsError(ValueError):
    pass


SURFACE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "surfaces")
SMILE_DAYS = (30, 91, 365)
SMILE_MONEYNESS = [x / 100 for x in range(70, 131, 5)]
_surfaces = None


def surfaces():
    """The fitted surfaces (tools/fit_surfaces.py), loaded once; {} when there are none."""
    global _surfaces
    if _surfaces is None:
        from qre.models.surface import Surface
        _surfaces = {}
        if os.path.isdir(SURFACE_DIR):
            for f in sorted(os.listdir(SURFACE_DIR)):
                if f.endswith(".json"):
                    try:
                        j = json.load(open(os.path.join(SURFACE_DIR, f)))
                        _surfaces[j["ticker"]] = Surface.from_json(j)
                    except (OSError, ValueError, KeyError):
                        continue
    return _surfaces


def surface_level(surf, ticker, dates, vix, path_col):
    """How much higher (> 1) or lower today's volatility level is than on the surface's date, or None when the data
    does not reach that date. The VIX for SPY when it has both days; the EWMA volatility otherwise."""
    if surf.asof not in dates:
        return None, None
    i = list(dates).index(surf.asof)
    if ticker == "SPY" and vix is not None and np.isfinite(vix[i]) and np.isfinite(vix[-1]) and vix[i] > 0:
        return float(vix[-1] / vix[i]), "VIX"
    return float(path_col[-1] / path_col[i]), "EWMA"


def parse_options(raw, universe):
    """Check the visitor's option rows. Returns [(ticker, kind, strike_pct, days, contracts, vol or None)]."""
    if not isinstance(raw, list) or not raw:
        raise OptionsError("add at least one option")
    if len(raw) > MAX_OPTIONS:
        raise OptionsError(f"at most {MAX_OPTIONS} options")
    out = []
    for i, o in enumerate(raw, 1):
        if not isinstance(o, dict):
            raise OptionsError(f"option {i} is not an object")
        t = str(o.get("underlying", "")).strip().upper()
        if t not in universe:
            raise OptionsError(f"option {i}: {t or 'the underlying'} must be one of the holdings ({', '.join(universe)})")
        kind = o.get("kind")
        if kind not in ("call", "put"):
            raise OptionsError(f"option {i}: choose call or put")
        try:
            strike = float(o.get("strike_pct", 100))
            days = float(o.get("days", 30))
            contracts = float(o.get("contracts", 1))
            vol = o.get("vol")
            vol = None if vol in (None, "") else float(vol) / 100
        except (TypeError, ValueError):
            raise OptionsError(f"option {i}: strike, days, contracts and volatility must be numbers") from None
        if not 50 <= strike <= 200:
            raise OptionsError(f"option {i}: the strike must be 50% to 200% of today's price")
        if not 1 <= days <= 730:
            raise OptionsError(f"option {i}: expiry must be 1 to 730 days away")
        if not (contracts != 0 and abs(contracts) <= 1000 and math.isfinite(contracts)):
            raise OptionsError(f"option {i}: contracts must be between -1,000 and 1,000, and not 0 (negative = sold)")
        if vol is not None and not 0.01 <= vol <= 3:
            raise OptionsError(f"option {i}: implied volatility must be 1% to 300%")
        out.append((t, kind, strike, days, contracts, vol))
    return out


def run_options(dates, tickers, prices, weights, value, rows, vix=None, confidence=0.99):
    """dates/prices: aligned daily closes for `tickers` (the holdings; options are on these); weights: the stock
    holdings' weights (fractions of `value`); rows: parse_options output; vix: closes aligned with dates, or None."""
    p = np.asarray(prices, float)
    if p.shape[0] < WINDOW + 2:
        raise OptionsError(f"options need at least {WINDOW + 2} days of prices")
    spots = p[-1]
    logr = np.diff(np.log(p), axis=0)
    R = logr[-WINDOW:]
    cov = ewma_covariance(logr[-2 * WINDOW:] if len(logr) >= 2 * WINDOW else logr, LAMBDA)
    paths = np.column_stack([ewma_vol_path(logr[:, j], LAMBDA) for j in range(len(tickers))])     # (n + 1, m)
    filtered = R / paths[-WINDOW - 1:-1] * paths[-1]          # each past day's move at today's volatility
    vol_rel, notes = None, []
    if vix is not None:
        v = np.asarray(vix, float)
        if np.isfinite(v[-WINDOW - 1:]).all() and (v[-WINDOW - 1:] > 0).all():
            vol_rel = v[-WINDOW:] / v[-WINDOW - 1:-1]
    if vol_rel is None:
        notes.append("This data source has no VIX history, so the methods that move implied volatility are left out.")

    surf_all, levels, smiles = surfaces(), {}, []
    for j, t in enumerate(tickers):
        if t in surf_all:
            lv, by = surface_level(surf_all[t], t, dates, vix, paths[:, j])
            if lv is not None:
                levels[t] = (lv, by)
                sv = surf_all[t]
                smiles.append({"ticker": t, "asof": sv.asof, "level": lv, "level_by": by, "moneyness": SMILE_MONEYNESS,
                               "days": list(SMILE_DAYS), "vols": [(sv.vol_moneyness(np.array(SMILE_MONEYNESS), d / 365) * lv).tolist() for d in SMILE_DAYS]})
    book, labels, used_vol = [], [], []
    for j, (t, w) in enumerate(zip(tickers, weights)):
        if w:
            book.append(op.Position(j, "stock", w * value / spots[j]))
            labels.append(f"{t} shares")
            used_vol.append(None)
    for t, kind, strike_pct, days, contracts, vol in rows:
        j = tickers.index(t)
        if vol is None and t in levels:
            lv, by = levels[t]
            vol = float(surf_all[t].vol_moneyness(strike_pct / 100, days / 365) * lv)
            source = f"surface ({surf_all[t].asof} smile, today's level by the {by})"
        elif vol is None:
            vol = vix[-1] / 100 if (t == "SPY" and vol_rel is not None) else float(paths[-1, j] * math.sqrt(op.TRADING_DAYS))
            source = "VIX" if t == "SPY" and vol_rel is not None else "EWMA"
        else:
            source = "entered"
        book.append(op.Position(j, kind, contracts * 100, spots[j] * strike_pct / 100, days / 365, vol))
        labels.append(f"{'Long' if contracts > 0 else 'Short'} {abs(contracts):g} {t} {kind}{'s' if abs(contracts) != 1 else ''}, "
                      f"strike {strike_pct:g}% ({spots[j] * strike_pct / 100:,.2f}), {days:g} days")
        used_vol.append((vol, source))

    risk = op.option_var_es(book, spots, 0.0, confidence, cov, R, vol_rel, 1, n_mc=10_000, seed=25)
    fhs = op.option_var_es(book, spots, 0.0, confidence, cov, filtered, vol_rel, 1, n_mc=0)
    if vol_rel is not None:
        risk["fhs_full_vol"] = fhs["hist_full_vol"]
    g = risk["greeks"]
    positions = []
    for pos, label, uv in zip(book, labels, used_vol):
        pg = op.book_greeks([pos], spots, 0.0)
        j = pos.underlying
        positions.append({"label": label, "underlying": tickers[j], "kind": pos.kind, "value": pg["value"],
                          "delta_shares": float(pg["delta"][j]), "dollar_delta": float(pg["dollar_delta"][j]),
                          "dollar_gamma_1pct": float(pg["dollar_gamma"][j]) * 0.5e-4, "vega_point": pg["vega_total"],
                          "theta_day": pg["theta_day"], "vol": None if uv is None else uv[0], "vol_source": None if uv is None else uv[1]})
    methods = [{"key": k, "label": lab, "note": note, **risk[k]} for k, lab, note in METHODS if k in risk]
    best = "fhs_full_vol" if vol_rel is not None else "hist_full"
    #Phase 40: what moves the bad days, by AAD, under the recommended method's scenarios
    tg = tail_greeks.tail_greeks(book, spots, 0.0, filtered if vol_rel is not None else R, confidence,
                                 vol_rel, 1)
    for k, (pos, row) in enumerate(zip(book, positions)):
        row["es_share"] = float(pos.quantity * tg.es_qty[k] / tg.es) if tg.es > 0 else 0.0
        row["es_per_vol_point"] = float(tg.es_vol[k] / 100.0) if pos.kind != "stock" else None
    tail = {"es": tg.es, "var": tg.var, "tail_days": tg.tail_days, "method": best,
            "es_per_1pct": [float(tg.es_spot[j] * spots[j] * 0.01) for j in range(len(tickers))],
            "var_per_1pct": [float(tg.var_spot[j] * spots[j] * 0.01) for j in range(len(tickers))]}
    return {
        "value": g["value"], "spots": dict(zip(tickers, map(float, spots))),
        "greeks": {"tickers": tickers, "delta_shares": g["delta"].tolist(), "dollar_delta": g["dollar_delta"].tolist(),
                   "dollar_gamma_1pct": (g["dollar_gamma"] * 0.5e-4).tolist(), "vega_point": g["vega"].tolist(),
                   "vega_total": g["vega_total"], "theta_day": g["theta_day"]},
        "positions": positions, "methods": methods, "recommended": best, "confidence": confidence, "tail": tail,
        # the options alone: next to the shares' straight line their shape would not show
        "payoff": {"moves": MOVES, "vol_shifts": VOL_SHIFTS, "scope": "options",
                   "pnl": op.payoff_grid([x for x in book if x.kind != "stock"], spots, 0.0, MOVES, VOL_SHIFTS).tolist()},
        "vol_factor": "VIX" if vol_rel is not None else None, "notes": notes, "smiles": smiles,
        "stock_value": float(sum(pos.quantity * spots[pos.underlying] for pos in book if pos.kind == "stock")),
    }
