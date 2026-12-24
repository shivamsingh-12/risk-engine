"""Phase 34: the app's factors, built from stored ETF prices so they update every evening with the prices.

Each factor is a daily return (a long-short spread where it says "minus"):
    market      the stock market                    SPY
    small       small companies over large ones     IWM minus SPY
    rates       interest rates (7-10 year Treasuries; up when rates fall)    IEF
    credit      company credit over Treasuries      HYG minus IEF
    abroad      other rich countries over the US    EFA minus SPY
    gold        gold                                GLD
    tech        technology over the market          XLK minus SPY
    banks       financials over the market          XLF minus SPY
    energy      oil and gas over the market         XLE minus SPY
    defensive   staples, utilities and health care over the market   (XLP + XLU + XLV) / 3 minus SPY
The academic Fama-French five factors and momentum (Experiment 39) explain about as much but arrive months late,
so the app uses these.
"""
import numpy as np

from qre.web import data

FACTORS = [
    ("market", "the stock market", {"SPY": 1.0}),
    ("small", "small companies", {"IWM": 1.0, "SPY": -1.0}),
    ("rates", "interest rates", {"IEF": 1.0}),
    ("credit", "company credit", {"HYG": 1.0, "IEF": -1.0}),
    ("abroad", "markets abroad", {"EFA": 1.0, "SPY": -1.0}),
    ("gold", "gold", {"GLD": 1.0}),
    ("tech", "tech stocks", {"XLK": 1.0, "SPY": -1.0}),
    ("banks", "banks", {"XLF": 1.0, "SPY": -1.0}),
    ("energy", "oil and gas", {"XLE": 1.0, "SPY": -1.0}),
    ("defensive", "defensive stocks", {"XLP": 1 / 3, "XLU": 1 / 3, "XLV": 1 / 3, "SPY": -1.0}),
]
NAMES = {k: label for k, label, _ in FACTORS}
ETFS = sorted({t for _, _, legs in FACTORS for t in legs})


_CACHE = {}


def factor_returns(fetch=None, start="1900-01-01", end="9999-12-31"):
    """(dates, names, T x K returns) from the stored prices; the first date of each return is dropped. The full
    series from the stored file is built once per file version and sliced."""
    if fetch is None:
        import os
        key = os.path.getmtime(data.LONG_HISTORY)
        if _CACHE.get("key") != key:
            _CACHE.update(key=key, full=factor_returns(data.long_history_fetcher))
        d, n, v = _CACHE["full"]
        keep = [i for i, x in enumerate(d) if start <= x <= end]
        return [d[i] for i in keep], n, v[keep]
    d, t, p = fetch(ETFS, start, end)
    p = np.asarray(p, dtype=float)
    col = {x: i for i, x in enumerate(t)}
    r = p[1:] / p[:-1] - 1.0
    out = np.column_stack([sum(w * r[:, col[x]] for x, w in legs.items()) for _, _, legs in FACTORS])
    keep = np.all(np.isfinite(out), axis=1)
    return [x for x, k in zip(d[1:], keep) if k], [k for k, _, _ in FACTORS], out[keep]


def write_csv(path, dates, names, values):
    with open(path, "w") as fh:
        fh.write("date," + ",".join(names) + "\n")
        for dd, row in zip(dates, values):
            fh.write(dd + "," + ",".join("%.10g" % x for x in row) + "\n")
