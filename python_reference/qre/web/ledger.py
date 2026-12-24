"""Phase 33: the live track record. Each trading evening, before the next day's prices exist, the demo's forecast for
each sample portfolio is written down; the following evening, what happened is written next to it. Nothing is ever
rewritten: the file only grows.

    PYTHONPATH=python_reference python -m qre.web.ledger update   [--prices FILE] [--ledger FILE] [--as-of DATE]
    PYTHONPATH=python_reference python -m qre.web.ledger verify   [--ledger FILE]
    PYTHONPATH=python_reference python -m qre.web.ledger score    [--ledger FILE]

data/ledger/forecasts.csv, one row per event:
    seq, kind, made_at, data_to, portfolio, confidence, var, es, day, loss, breach, prev, hash
    kind "forecast": made at made_at (UTC) from prices up to data_to, for the next trading day. var, es filled.
                     Written only when data_to is the latest trading day at made_at (fresh()): a forecast for a day
                     whose close already exists somewhere is never recorded.
    kind "outcome":  the forecast made on data_to was for `day`; loss is the portfolio's loss that day, breach 1 if
                     loss > var. Written once that day's close is stored.
    hash = SHA-256 of prev and every other field, so editing, removing, reordering or inserting any earlier row breaks
    every hash after it (verify). Together with the file's git history (each evening's rows arrive in that evening's
    commit, after the forecast's own commit) this is the evidence that forecasts were not adjusted after the fact.

The forecast is the one the app shows: the eight models' next-day VaR and ES at 95, 97.5 and 99%, averaged with equal
weights (the "equal" combination), on the same three years of stored prices (qre.web.server.App.analyze, the demo's
defaults). It is computed with the Python reference engine, which CI keeps equal to the C++ engine (Phase 14).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np

from qre.risk import backtest as bt
from qre.web import data

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LEDGER = os.path.join(ROOT, "data", "ledger", "forecasts.csv")
REPLAY = os.path.join(ROOT, "data", "ledger", "replay.json")
FIELDS = ["seq", "kind", "made_at", "data_to", "portfolio", "confidence", "var", "es", "day", "loss", "breach", "prev",
          "hash"]
GENESIS = "0" * 64
LEVELS = (0.99, 0.975, 0.95)
MODELS = ("historical", "parametric", "ewma", "fhs", "garch", "fhs_garch", "garch_t", "garch_evt")
YEARS = 3


def _num(x):
    return "" if x is None else "%.15g" % x


def _hash(prev, row):
    body = "|".join([prev] + [str(row.get(k, "")) for k in FIELDS if k not in ("prev", "hash")])
    return hashlib.sha256(body.encode()).hexdigest()


def read(path=LEDGER):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def verify(rows):
    """(True, n) if every row's hash follows from the one before it; else (False, the first bad seq and why)."""
    prev = GENESIS
    for i, r in enumerate(rows):
        if r.get("seq") != str(i):
            return False, f"row {i}: sequence number is {r.get('seq')!r}"
        if r.get("prev") != prev:
            return False, f"row {i}: does not follow the row before it"
        if _hash(prev, r) != r.get("hash"):
            return False, f"row {i}: its contents do not match its hash"
        prev = r["hash"]
    return True, len(rows)


def _append(path, rows, new):
    prev = rows[-1]["hash"] if rows else GENESIS
    out = []
    for r in new:
        r = {k: r.get(k, "") for k in FIELDS}
        r["seq"] = str(len(rows) + len(out))
        r["prev"] = prev
        r["hash"] = prev = _hash(prev, r)
        out.append(r)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fresh = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if fresh:
            w.writeheader()
        w.writerows(out)
    return out


def fresh(last, now=None):
    """True if `last` is the latest trading day whose close can exist at `now`, so a forecast made now is made before
    the next day's prices exist. After 16:30 New York time on a weekday that is today; otherwise the weekday before.
    On a market holiday no day qualifies and nothing is forecast that evening; the next trading evening catches up."""
    from zoneinfo import ZoneInfo
    now = now or dt.datetime.now(dt.timezone.utc)
    ny = now.astimezone(ZoneInfo("America/New_York"))
    day = ny.date() if ny.time() >= dt.time(16, 30) else ny.date() - dt.timedelta(days=1)
    while day.weekday() >= 5:                                         # a weekend: back to Friday
        day -= dt.timedelta(days=1)
    return dt.date.fromisoformat(last) >= day


def portfolios():
    from qre.web.demo import EXAMPLES
    return [(e["name"], [t for t, _ in e["holdings"]], np.array([float(x) for _, x in e["holdings"]])) for e in EXAMPLES]


def history(prices, tickers, last):
    """The analysis window the app uses: three years to `last` (a date), cleaned the same way."""
    start, end = data.date_range(YEARS, last)
    d, _, p = prices(tickers, start, end)
    d, p, _ = data.prepare(d, tickers, p, min_rows=250 + 100 + 30)
    return d, np.asarray(p, dtype=float)


def forecast(prices, weights, levels=LEVELS, models=MODELS):
    """The app's combined next-day forecast: the models' VaR and ES averaged with equal weights."""
    out = {}
    for c in levels:
        ve = np.array([bt.forecast_var_es(prices, weights, prices.shape[0], 250, c, m) for m in models])
        out[c] = (float(ve[:, 0].mean()), float(ve[:, 1].mean()))
    return out


def update(prices, path=LEDGER, as_of=None, now=None):
    """Settle every open forecast whose next trading day is now stored, then forecast from the latest prices if they
    are fresh. prices: a fetcher (tickers, start, end) -> dates, tickers, prices. as_of replays the past (tests and
    Experiment 38): prices after it are ignored and the freshness check is skipped. Returns the rows written."""
    stamp = (now or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = read(path)
    ok, why = verify(rows)
    if not ok:
        raise RuntimeError(f"the ledger's hash chain is broken ({why}); not writing to it")
    settled = {(r["data_to"], r["portfolio"], r["confidence"]) for r in rows if r["kind"] == "outcome"}
    open_ = [r for r in rows if r["kind"] == "forecast" and (r["data_to"], r["portfolio"], r["confidence"]) not in settled]
    new = []
    books = {name: (t, w / w.sum()) for name, t, w in portfolios()}
    for r in open_:
        tickers, w = books[r["portfolio"]]
        d, _, p = prices(tickers, r["data_to"], "9999-12-31")
        p = np.asarray(p, dtype=float)
        if as_of:
            keep = [i for i, x in enumerate(d) if x <= as_of]
            d, p = [d[i] for i in keep], p[keep]
        later = [i for i, x in enumerate(d) if x > r["data_to"] and np.all(np.isfinite(p[i]))]
        if not d or d[0] != r["data_to"] or not later:
            continue                                     # the next day's close is not stored yet
        i = later[0]
        loss = -float(w @ (p[i] / p[0] - 1.0))
        new.append({"kind": "outcome", "made_at": stamp, "data_to": r["data_to"], "portfolio": r["portfolio"], "confidence": r["confidence"],
                    "day": d[i], "loss": _num(loss), "breach": "1" if loss > float(r["var"]) else "0"})
    made = {(r["data_to"], r["portfolio"]) for r in rows if r["kind"] == "forecast"}
    for name, (tickers, w) in books.items():
        d_all, _, _ = prices(tickers, "1900-01-01", "9999-12-31")
        last = as_of or d_all[-1]
        last = max(x for x in d_all if x <= last)
        if (last, name) in made or (as_of is None and not fresh(last, now)):
            continue
        d, p = history(prices, tickers, dt.date.fromisoformat(last))
        if d[-1] != last:
            continue
        for c, (v, e) in forecast(p, w).items():
            new.append({"kind": "forecast", "made_at": as_of and f"replay {as_of}" or stamp, "data_to": last, "portfolio": name, "confidence": _num(c), "var": _num(v),
                        "es": _num(e)})
    return _append(path, rows, new)


def score(rows):
    """The live record per portfolio and confidence, and pooled over the portfolios, with the usual tests."""
    var = {(r["data_to"], r["portfolio"], r["confidence"]): r for r in rows if r["kind"] == "forecast"}
    groups = {}
    for r in rows:
        if r["kind"] == "outcome":
            f = var.get((r["data_to"], r["portfolio"], r["confidence"]))
            if f is not None:
                groups.setdefault((r["portfolio"], r["confidence"]), []).append((r["day"], r["breach"] == "1"))
    out = []
    for (name, c), days in sorted(groups.items()):
        days.sort()
        b = [x for _, x in days]
        out.append(_tests(name, float(c), b, days[0][0], days[-1][0]))
    for c in sorted({c for _, c in groups}, key=float):
        b = [x for (name, cc), days in groups.items() if cc == c for _, x in days]
        out.append(_tests("all samples", float(c), b, None, None))
    return out


def _tests(name, c, b, first, last):
    n, k = len(b), int(sum(b))
    alpha = 1.0 - c
    res = {"portfolio": name, "confidence": c, "days": n, "breaches": k, "expected": n * alpha, "first": first, "last": last}
    if n:
        res["kupiec_p"] = bt.kupiec_pof(n, k, alpha)[1]
        res["christoffersen_p"] = bt.christoffersen_independence(np.array(b))[1] if n > 2 else None
        res["traffic_light"] = bt.traffic_light(k, n, alpha)
    return res


def summary(path=None, replay_path=None):
    """What /api/scoreboard serves: the chain check, the live record, and the 20-year replay (Experiment 38)."""
    path, replay_path = path or LEDGER, replay_path or REPLAY
    rows = read(path)
    ok, info = verify(rows)
    fc = [r for r in rows if r["kind"] == "forecast"]
    latest = max((r["data_to"] for r in fc), default=None)
    pending = [{"portfolio": r["portfolio"], "confidence": float(r["confidence"]), "var": float(r["var"]), "es": float(r["es"])}
               for r in fc if r["data_to"] == latest]
    replay = None
    if os.path.exists(replay_path):
        with open(replay_path) as fh:
            replay = json.load(fh)
    return {"chain": {"ok": ok, "rows": info if ok else len(rows), "problem": None if ok else info,
                      "last_hash": rows[-1]["hash"] if rows else None},
            "started": min((r["data_to"] for r in fc), default=None), "latest_forecast": latest, "pending": pending,
            "live": score(rows) if ok else [], "replay": replay}


def main(argv=None):
    p = argparse.ArgumentParser(prog="qre.web.ledger")
    p.add_argument("command", choices=["update", "verify", "score"])
    p.add_argument("--ledger", default=LEDGER)
    p.add_argument("--prices", default=data.LONG_HISTORY)
    p.add_argument("--as-of", default=None, help="act as if the stored prices ended on this date (for tests)")
    a = p.parse_args(argv)
    rows = read(a.ledger)
    if a.command == "verify":
        ok, info = verify(rows)
        print(f"{'intact' if ok else 'BROKEN'}: {info if not ok else f'{info} rows'}")
        return 0 if ok else 1
    if a.command == "score":
        for s in score(rows):
            print(json.dumps(s))
        return 0
    from qre.web.demo import StoredPrices
    written = update(StoredPrices(a.prices), a.ledger, a.as_of)
    kinds = [r["kind"] for r in written]
    print(f"ledger: {kinds.count('outcome')} outcomes settled, {kinds.count('forecast')} forecasts written "
          f"({len(rows) + len(written)} rows)" + ("" if kinds.count("forecast") else
                                                 "; no new forecast (none due, or the stored prices are not the latest)"))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"ledger_rows={len(written)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
